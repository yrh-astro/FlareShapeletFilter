import os
import pickle
import numpy as np
import torch
import torch.nn as nn

from config import CFG, OUT_DIR
from simulate_lightcurves import build_dataset
from model import ShapeFormerConv, init_conv_shapelets, init_multi_scale_shapelets


def _load_monitor(device):

    mon = {}
    for key, path in [("flare", CFG.MONITOR_FLARE_PKL), ("random", CFG.MONITOR_RANDOM_PKL)]:
        if not os.path.exists(path):
            print(f"[real] 监控数据缺失(跳过 {key}): {path}")
            mon[key] = None
            continue
        d = pickle.load(open(path, "rb"))
        mon[key] = (torch.tensor(d["X"], dtype=torch.float32),
                    torch.tensor(d["yc"], dtype=torch.long) if "yc" in d else None)
    return mon


_REAL_CACHE = None
EVAL_TAG = ""
INIT_PATH = ""
LR_OVERRIDE = None
REAL_EVAL_CACHE = ""


def _load_real_eval():
    global _REAL_CACHE
    p = REAL_EVAL_CACHE
    if not p or not os.path.exists(p):
        return None
    if _REAL_CACHE is None:
        d = np.load(p, allow_pickle=True)
        _REAL_CACHE = (torch.tensor(d["X"], dtype=torch.float32), d["groups"], d["names"])
    return _REAL_CACHE


def _eval_real_sets(model, device, ep):

    cache = _load_real_eval()
    if cache is None:
        return
    X, groups, _ = cache
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            lg, _ = model(X[i:i + 512].to(device))
            probs.append(torch.softmax(lg, 1).cpu().numpy())
    pr = np.concatenate(probs)
    pf = pr[:, 1] + pr[:, 2]
    sel = pf >= 0.7
    parts, row = [], {"epoch": ep}
    for g in ("ML_Gauss", "ML_TDE", "DIC_Gauss", "DIC_TDE", "ORD"):
        m = groups == g
        n = int(m.sum())
        k = int(sel[m].sum()) if n else 0
        row[g] = (k / n) if n else float("nan")
        parts.append(f"{g} {k}/{n} ({100*row[g]:.1f}%)" if n else f"{g} n/a")
    print(f"[real-eval] E{ep:3d} | " + " | ".join(parts) +
          f" | ORD目标<2.5% {'OK' if row['ORD']*100 < 2.5 else 'HIGH'}", flush=True)
    _suffix = f"_{EVAL_TAG}" if EVAL_TAG else ""
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", f"real_eval{_suffix}.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    header = not os.path.exists(csv_path)
    with open(csv_path, "a", encoding="utf-8") as f:
        if header:
            f.write("epoch,ML_Gauss,ML_TDE,DIC_Gauss,DIC_TDE,ORD\n")
        f.write(f"{ep},{row['ML_Gauss']:.4f},{row['ML_TDE']:.4f},"
                f"{row['DIC_Gauss']:.4f},{row['DIC_TDE']:.4f},{row['ORD']:.4f}\n")


def train():
    cfg = CFG
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device = {device}")

    data = build_dataset(cfg)
    Xtr, ytr_c, ytr_p = data["Xtr"], data["ytr_c"], data["ytr_p"]
    Xva, yva_c, yva_p = data["Xva"], data["yva_c"], data["yva_p"]
    seq_len = data["seq_len"]

    if getattr(cfg, "NO_MASK", False):
        for _k in ("Xtr", "Xva", "Xte"):
            if _k in data:
                data[_k][:, 2, :] = 1.0
        print("[train] NO_MASK: mask channel set to all ones", flush=True)


    model = ShapeFormerConv(
        input_channels=cfg.INPUT_CHANNELS, num_shapelets=cfg.NUM_SHAPELETS,
        shapelet_length=cfg.SHAPELET_LENGTH, d_gen=cfg.D_GEN,
        num_classes=cfg.NUM_CLASSES, n_heads=cfg.N_HEADS,
        num_layers=cfg.N_LAYERS, max_seq_len=seq_len, k_top=cfg.K_TOP,
        groups=getattr(cfg, "SHAPELET_GROUPS", None))
    groups_cfg = getattr(cfg, "SHAPELET_GROUPS", None)
    if groups_cfg:
        init_map = init_multi_scale_shapelets(data["Xtr"], groups_cfg, seed=123)
        for i, g in enumerate(model.shapelet_filter.groups):
            g.shapelets.data.copy_(init_map[i])
    else:
        init_k = init_conv_shapelets(data["Xtr"], cfg.SHAPELET_LENGTH,
                                     cfg.NUM_SHAPELETS, seed=123)
        model.shapelet_filter.shapelets.data.copy_(init_k)
    if INIT_PATH:
        sd = torch.load(INIT_PATH, map_location=device)
        model.load_state_dict(sd)
        print(f"[train] 初始化权重: {INIT_PATH}", flush=True)
    model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=(LR_OVERRIDE or cfg.LR))
    crit_cls = nn.CrossEntropyLoss()
    crit_reg = nn.MSELoss(reduction="none")


    Xtr = torch.from_numpy(Xtr).float()
    ytr_c = torch.from_numpy(ytr_c).long()
    ytr_p = torch.from_numpy(ytr_p).float()
    Xva = torch.from_numpy(Xva).float()
    yva_c = torch.from_numpy(yva_c).long()
    yva_p = torch.from_numpy(yva_p).float()
    Xtr, ytr_c, ytr_p = Xtr.to(device), ytr_c.to(device), ytr_p.to(device)
    Xva, yva_c, yva_p = Xva.to(device), yva_c.to(device), yva_p.to(device)


    mon = _load_monitor(device)
    mon_flare_X, mon_flare_yc = mon["flare"] if mon["flare"] is not None else (None, None)
    mon_rand_X = mon["random"][0] if mon["random"] is not None else None

    best_vl, no_imp, best_state = float("inf"), 0, None
    for ep in range(1, cfg.EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        tl = 0.0
        for i in range(0, len(Xtr), cfg.BATCH_SIZE):
            idx = perm[i:i + cfg.BATCH_SIZE]
            xb, ybc, ybp = Xtr[idx], ytr_c[idx], ytr_p[idx]
            opt.zero_grad()
            logits, peak = model(xb)
            loss_c = crit_cls(logits, ybc)
            loss_r_raw = crit_reg(peak, ybp)
            m = (ybc != 0).float()
            loss_r = (loss_r_raw * m).sum() / m.sum().clamp(min=1.0)
            loss = loss_c + cfg.LAMBDA_PEAK * loss_r
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * xb.size(0)
        tr_loss = tl / len(Xtr)


        model.eval()
        with torch.no_grad():
            vl, correct = 0.0, 0
            for i in range(0, len(Xva), cfg.BATCH_SIZE):
                xb, ybc, ybp = Xva[i:i + cfg.BATCH_SIZE], yva_c[i:i + cfg.BATCH_SIZE], yva_p[i:i + cfg.BATCH_SIZE]
                logits, peak = model(xb)
                loss_c = crit_cls(logits, ybc)
                loss_r_raw = crit_reg(peak, ybp)
                m = (ybc != 0).float()
                loss_r = (loss_r_raw * m).sum() / m.sum().clamp(min=1.0)
                vl += (loss_c + cfg.LAMBDA_PEAK * loss_r).item() * xb.size(0)
                correct += (logits.argmax(1) == ybc).sum().item()
            vl_loss = vl / len(Xva)
            val_acc = correct / len(Xva)
        print(f"Epoch {ep:3d} | train {tr_loss:.4f} | val {vl_loss:.4f} | val_acc {val_acc:.4f}", flush=True)


        if ep % 5 == 0:
            os.makedirs(OUT_DIR, exist_ok=True)
            _cp = os.path.join(OUT_DIR, f"hst_checkpoint_ep{ep}.pth")
            torch.save({"state": model.state_dict(), "epoch": ep,
                        "val_acc": val_acc}, _cp)
            print(f"[train] checkpoint 已保存: {_cp}", flush=True)


        if mon_flare_X is not None:
            with torch.no_grad():
                probs = []
                for i in range(0, len(mon_flare_X), 512):
                    lg, _ = model(mon_flare_X[i:i + 512].to(device))
                    probs.append(torch.softmax(lg, 1).cpu())
                pr = torch.cat(probs)
                pfl = pr[:, 1] + pr[:, 2]
                cand = int((pfl >= 0.5).sum())

                if mon_flare_yc is not None:
                    known = mon_flare_yc != -1
                    if known.any():
                        hit = (pr[known].argmax(1) == mon_flare_yc[known])
                        hit_s = (f"flare候选 {cand}/{len(mon_flare_X)} = "
                                 f"{cand/len(mon_flare_X)*100:.1f}% | "
                                 f"已知标签命中 {int(hit.sum())}/{int(known.sum())}")
                    else:
                        hit_s = (f"flare候选 {cand}/{len(mon_flare_X)} = "
                                 f"{cand/len(mon_flare_X)*100:.1f}% | 无标签")
                else:
                    hit_s = (f"flare候选 {cand}/{len(mon_flare_X)} = "
                             f"{cand/len(mon_flare_X)*100:.1f}%")
                if mon_rand_X is not None:
                    prt = []
                    for i in range(0, len(mon_rand_X), 512):
                        lg, _ = model(mon_rand_X[i:i + 512].to(device))
                        prt.append(torch.softmax(lg, 1).cpu())
                    pt = torch.cat(prt)
                    pfl = pt[:, 1] + pt[:, 2]
                    cand = int((pfl >= 0.5).sum())
                    rand_s = f"普通源候选 {cand}/{len(mon_rand_X)} = {cand/len(mon_rand_X)*100:.2f}%"
                else:
                    rand_s = "普通源候选 n/a"
            print(f"[real] Epoch {ep:3d} | {hit_s} | {rand_s}", flush=True)

        _eval_real_sets(model, device, ep)

        if vl_loss < best_vl:
            best_vl, no_imp, best_state = vl_loss, 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= cfg.PATIENCE:
                print(f"[train] 早停于 epoch {ep}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "hst_3ch.pth")
    torch.save(model.state_dict(), path)
    print(f"[train] 最佳模型已保存: {path}")
    return model


if __name__ == "__main__":

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--cache", required=True, help="user-supplied .pkl training cache")
    ap.add_argument("--real-eval-cache", default="", help="optional real-eval .npz" )
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--init", default="")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    if a.seed is not None:
        CFG.SEED = int(a.seed)
    CFG.DATA_CACHE = a.cache
    if a.real_eval_cache:
        globals()["REAL_EVAL_CACHE"] = a.real_eval_cache
    if a.out_dir:
        globals()["OUT_DIR"] = a.out_dir
        import config as _cfg
        _cfg.OUT_DIR = a.out_dir
    if a.tag:
        globals()["EVAL_TAG"] = a.tag
    if a.init:
        globals()["INIT_PATH"] = a.init
    if a.lr is not None:
        globals()["LR_OVERRIDE"] = a.lr
    if a.epochs is not None:
        CFG.EPOCHS = int(a.epochs)
    train()
