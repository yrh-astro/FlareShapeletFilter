import argparse
import json
import os
import pickle
import random
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from model import ShapeFormerConv, init_multi_scale_shapelets

@dataclass
class C:
    num_shapelets: int = 60
    groups: tuple = ((20, 20), (90, 20), (267, 20))
    shapelet_length: int = 267
    d_gen: int = 512
    num_classes: int = 3
    n_heads: int = 4
    num_layers: int = 1
    k_top: int = 5
    lambda_peak: float = 5.0
    batch_size: int = 512

def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

def metrics(logits, y):
    pred = logits.argmax(1).cpu().numpy()
    y = y.cpu().numpy()
    cm = np.zeros((3, 3), int)
    for (a, b) in zip(y, pred):
        cm[a, b] += 1
    acc = float(np.trace(cm) / cm.sum())
    rec = np.diag(cm) / np.clip(cm.sum(1), 1, None)
    prec = np.diag(cm) / np.clip(cm.sum(0), 1, None)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return dict(accuracy=acc, macro_f1=float(np.mean(f1)), recall=rec.tolist(), precision=prec.tolist(), f1=f1.tolist(), counts=cm.tolist())

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=os.path.join(here, 'data', 'ratio_A_all_sim_amp25.pkl'))
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--seed', type=int, default=202)
    ap.add_argument('--K', type=int, default=None)
    ap.add_argument('--groups', default='')
    ap.add_argument('--d-gen', type=int, default=None)
    ap.add_argument('--lambda-peak', type=float, default=None)
    ap.add_argument('--init', default='')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    seed_all(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = pickle.load(open(a.cache, 'rb'))
    (Xtr, ytr_c, ytr_p) = (d['Xtr'], d['ytr_c'], d['ytr_p'])
    (Xva, yva_c, yva_p) = (d['Xva'], d['yva_c'], d['yva_p'])
    print(f'[data] {os.path.abspath(a.cache)}', flush=True)
    print(f'[data] train {Xtr.shape} val {Xva.shape}', flush=True)
    cfg = C()
    if a.groups:
        g = a.groups.strip()
        if g in ('2', '3', '4'):
            n = int(g)
            cfg.groups = {2: ((20, 30), (267, 30)), 3: ((20, 20), (90, 20), (267, 20)), 4: ((20, 15), (90, 15), (267, 15), (500, 15))}[n]
        else:
            pairs = []
            for part in g.split(','):
                (k, v) = part.split(':')
                pairs.append((int(k), int(v)))
            cfg.groups = tuple(pairs)
    elif a.K is not None:
        lengths = [20, 90, 267]
        counts = [a.K // 3] * 3
        for i in range(a.K - sum(counts)):
            counts[i] += 1
        cfg.groups = tuple(((l, c) for (l, c) in zip(lengths, counts)))
    cfg.num_shapelets = sum((c for (_, c) in cfg.groups))
    cfg.shapelet_length = max((l for (l, _) in cfg.groups))
    if a.d_gen is not None:
        cfg.d_gen = int(a.d_gen)
    if a.lambda_peak is not None:
        cfg.lambda_peak = float(a.lambda_peak)
    print(f'[cfg] K={cfg.num_shapelets} groups={cfg.groups} d_gen={cfg.d_gen} lambda={cfg.lambda_peak}', flush=True)
    model = ShapeFormerConv(input_channels=3, num_shapelets=cfg.num_shapelets, shapelet_length=cfg.shapelet_length, d_gen=cfg.d_gen, num_classes=cfg.num_classes, n_heads=cfg.n_heads, num_layers=cfg.num_layers, max_seq_len=d['seq_len'], k_top=cfg.k_top, groups=[list(g) for g in cfg.groups])
    if a.init:
        sd = torch.load(a.init, map_location='cpu', weights_only=False)
        sd = sd.get('state', sd) if isinstance(sd, dict) else sd
        model.load_state_dict(sd)
        print(f'[init] loaded checkpoint {a.init}', flush=True)
    else:
        init_map = init_multi_scale_shapelets(Xtr, list(cfg.groups), seed=123)
        with torch.no_grad():
            for (i, g) in enumerate(model.shapelet_filter.groups):
                g.shapelets.data.copy_(torch.as_tensor(init_map[i], dtype=torch.float32))
        print('[init] data-driven shapelets; no checkpoint loaded', flush=True)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss(reduction='none')
    Xtr = torch.from_numpy(Xtr).float().to(dev)
    ytr_c = torch.from_numpy(ytr_c).long().to(dev)
    ytr_p = torch.from_numpy(ytr_p).float().to(dev)
    Xva = torch.from_numpy(Xva).float().to(dev)
    yva_c = torch.from_numpy(yva_c).long().to(dev)
    yva_p = torch.from_numpy(yva_p).float().to(dev)
    (best_loss, bad) = (float('inf'), 0)
    (best_acc, best_ep, best_state) = (-1.0, None, None)
    hist = []
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        tl = 0.0
        for i in range(0, len(Xtr), a.batch_size):
            idx = perm[i:i + a.batch_size]
            (xb, ybc, ybp) = (Xtr[idx], ytr_c[idx], ytr_p[idx])
            opt.zero_grad()
            (lg, pk) = model(xb)
            loss_c = ce(lg, ybc)
            m = (ybc != 0).float()
            loss_r = (mse(pk, ybp) * m).sum() / m.sum().clamp(min=1.0)
            loss = loss_c + cfg.lambda_peak * loss_r
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * xb.size(0)
        model.eval()
        (vl, logits) = (0.0, [])
        with torch.no_grad():
            for i in range(0, len(Xva), a.batch_size):
                xb = Xva[i:i + a.batch_size]
                ybc = yva_c[i:i + a.batch_size]
                ybp = yva_p[i:i + a.batch_size]
                (lg, pk) = model(xb)
                loss_c = ce(lg, ybc)
                m = (ybc != 0).float()
                loss_r = (mse(pk, ybp) * m).sum() / m.sum().clamp(min=1.0)
                vl += (loss_c + cfg.lambda_peak * loss_r).item() * xb.size(0)
                logits.append(lg)
        vl /= len(Xva)
        vm = metrics(torch.cat(logits, 0), yva_c)
        tr_loss = tl / len(Xtr)
        print(f"Epoch {ep:3d} | train {tr_loss:.4f} | val {vl:.4f} | acc {vm['accuracy']:.4f} | macroF1 {vm['macro_f1']:.4f}", flush=True)
        hist.append(dict(epoch=ep, train_loss=tr_loss, val_loss=vl, accuracy=vm['accuracy'], macro_f1=vm['macro_f1']))
        if vm['accuracy'] > best_acc:
            (best_acc, best_ep) = (vm['accuracy'], ep)
            best_state = {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}
        if vl < best_loss:
            (best_loss, bad) = (vl, 0)
        else:
            bad += 1
            if bad >= a.patience:
                print(f'[early-stop] epoch {ep}', flush=True)
                break
    if best_state is None:
        raise SystemExit('no checkpoint saved')
    torch.save({'state': best_state, 'epoch': best_ep, 'val_acc': best_acc}, os.path.join(a.out_dir, 'best_val_acc.pth'))
    pd.DataFrame(hist).to_csv(os.path.join(a.out_dir, 'history.csv'), index=False)
    meta = dict(init=os.path.abspath(a.init) if a.init else '', cache=os.path.abspath(a.cache), lr=a.lr, seed=a.seed, epochs=a.epochs, patience=a.patience, batch_size=a.batch_size, best_val_acc=best_acc, best_val_acc_epoch=best_ep, num_shapelets=cfg.num_shapelets, groups=[list(g) for g in cfg.groups], d_gen=cfg.d_gen, num_layers=cfg.num_layers, lambda_peak=cfg.lambda_peak)
    json.dump(meta, open(os.path.join(a.out_dir, 'run_metadata.json'), 'w'), indent=2)
    print('[done] ' + json.dumps(meta), flush=True)
if __name__ == '__main__':
    main()
