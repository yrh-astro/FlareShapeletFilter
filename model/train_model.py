import sys, json, pickle, time, os, argparse
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from preflight import require_user_config
require_user_config()
BASE = Path(__file__).resolve().parent
REF = BASE
sys.path.insert(0, str(REF))
from model import ShapeFormerConv, init_multi_scale_shapelets
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int)
ap.add_argument('--data')
ap.add_argument('--out')
a = ap.parse_args()
seed = a.seed
DATA = Path(a.data)
OUT = Path(a.out) if a.out else BASE / 'runs' / f'model_s{seed}'
OUT.mkdir(parents=True, exist_ok=True)
D = pickle.load(open(DATA, 'rb'))
(Xtr, ytr, ytrp) = (D['Xtr'], D['ytr_c'], D['ytr_p'])
(Xva, yva, yvap) = (D['Xva'], D['yva_c'], D['yva_p'])
(Xte, yte, ytep) = (D['Xte'], D['yte_c'], D['yte_p'])
print('shapes', Xtr.shape, Xva.shape, Xte.shape, 'counts', np.bincount(ytr, minlength=3).tolist(), np.bincount(yva, minlength=3).tolist(), np.bincount(yte, minlength=3).tolist(), flush=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(seed)
np.random.seed(seed)
groups = None
model = ShapeFormerConv(input_channels=None, num_shapelets=None, shapelet_length=None, d_gen=None, num_classes=None, n_heads=None, num_layers=None, max_seq_len=None, k_top=None, dropout=None, groups=None)
init = init_multi_scale_shapelets(Xtr, groups, seed=seed)
for (i, g) in enumerate(model.shapelet_filter.groups):
    g.shapelets.data.copy_(init[i])
model.to(device)
opt = torch.optim.Adam(model.parameters(), lr=0.001)
crit = nn.CrossEntropyLoss()
reg = nn.MSELoss(reduction='none')
Xt = torch.tensor(Xtr).to(device)
yt = torch.tensor(ytr).to(device)
pt = torch.tensor(ytrp).to(device)
Xv = torch.tensor(Xva).to(device)
yv = torch.tensor(yva).to(device)
pv = torch.tensor(yvap).to(device)
best = float('inf')
best_state = None
patience = 0
t0 = time.time()
for ep in range(1, 61):
    model.train()
    perm = torch.randperm(len(Xt), device=device)
    tl = 0.0
    for i in range(0, len(Xt), 512):
        idx = perm[i:i + 512]
        (xb, yb, pb) = (Xt[idx], yt[idx], pt[idx])
        opt.zero_grad()
        (lg, pred) = model(xb)
        lc = crit(lg, yb)
        m = (yb != 0).float()
        lr = (reg(pred, pb) * m).sum() / m.sum().clamp(min=1.0)
        loss = lc + 5.0 * lr
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tl += loss.item() * len(xb)
    model.eval()
    vl = 0.0
    correct = 0
    with torch.no_grad():
        for i in range(0, len(Xv), 512):
            (lg, pred) = model(Xv[i:i + 512])
            yb = yv[i:i + 512]
            pb = pv[i:i + 512]
            lc = crit(lg, yb)
            m = (yb != 0).float()
            lr = (reg(pred, pb) * m).sum() / m.sum().clamp(min=1.0)
            vl += (lc + 5.0 * lr).item() * len(yb)
            correct += (lg.argmax(1) == yb).sum().item()
    vl /= len(yv)
    acc = correct / len(yv)
    print(f'Epoch {ep:3d} | train {tl / len(Xt):.4f} | val {vl:.4f} | val_acc {acc:.4f}', flush=True)
    if vl < best:
        best = vl
        best_state = {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}
        patience = 0
    else:
        patience += 1
        if patience >= 8:
            print(f'Early stop at {ep}', flush=True)
            break
model.load_state_dict(best_state)
model.to(device)
model.eval()
probs = []
preds = []
with torch.no_grad():
    Xte_t = torch.tensor(Xte).to(device)
    for i in range(0, len(Xte_t), 512):
        (lg, _) = model(Xte_t[i:i + 512])
        preds.append(lg.argmax(1).cpu().numpy())
pred = np.concatenate(preds)
(p, r, f1, s) = precision_recall_fscore_support(yte, pred, labels=[0, 1, 2], zero_division=0)
res = {'test_true': np.bincount(yte, minlength=3).tolist(), 'test_pred': np.bincount(pred, minlength=3).tolist(), 'accuracy': float(accuracy_score(yte, pred)), 'balanced_accuracy': float(balanced_accuracy_score(yte, pred)), 'macro_f1': float(f1_score(yte, pred, average='macro', zero_division=0)), 'per_class': {n: {'precision': float(p[i]), 'recall': float(r[i]), 'f1': float(f1[i]), 'support': int(s[i])} for (i, n) in enumerate(['DRW', 'Gauss', 'TDE'])}, 'confusion_matrix': confusion_matrix(yte, pred, labels=[0, 1, 2]).tolist(), 'best_val_loss': float(best), 'elapsed_sec': float(time.time() - t0)}
print('FINAL_TEST ' + json.dumps(res), flush=True)
torch.save(model.state_dict(), OUT / 'model.pth')
(OUT / 'metrics.json').write_text(json.dumps(res, indent=2) + '\n')
print('saved', OUT / 'model.pth', flush=True)
