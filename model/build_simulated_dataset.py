import sys, os, json, pickle, time, argparse
from pathlib import Path
import numpy as np
from preflight import require_user_config
require_user_config()
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from config import CFG
CFG.T_TOTAL = None
CFG.CADENCE = None
CFG.FIXED_DAYS_REAL = None
CFG.MIN_REAL_POINTS = None
CFG.MIN_SPAN_SLOTS = None
CFG.PEAK_MARGIN = None
CFG.EDGE_PEAK_FRAC = None
CFG.EDGE_PEAK_WINDOW = None
CFG.SHAPELET_GROUPS = None
CFG.SHAPELET_LENGTH = None
from simulate_lightcurves import LightCurveSimulator

def stratify(X, y, p, b, pars):
    (xs, ys, ps, bs, prs) = ([], [], [], [], [])
    for c in [0, 1, 2]:
        i = np.where(y == c)[0]
        xs.append(X[i])
        ys.append(np.full(len(i), c, np.int64))
        ps.append(p[i])
        bs.append(b[i])
        prs.extend([pars[j] for j in i])
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(ps), np.concatenate(bs), prs)
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int)
ap.add_argument('--workers', type=int)
ap.add_argument('--n-train', type=int)
ap.add_argument('--n-val', type=int)
ap.add_argument('--n-test', type=int)
ap.add_argument('--val-seed', type=int, required=True)
ap.add_argument('--test-seed', type=int, required=True)
ap.add_argument('--perm-seed', type=int, required=True)
a = ap.parse_args()
t0 = time.time()
sim = LightCurveSimulator(CFG)
(X, y, p, b, ptr) = sim.generate_parallel(a.n_train, seed=a.seed, workers=a.workers, return_params=True)
(Xv, yv, pv, bv, pva) = sim.generate_parallel(a.n_val, seed=a.val_seed, workers=a.workers, return_params=True)
(Xt, yt, pt, bt, pte) = sim.generate_parallel(a.n_test, seed=a.test_seed, workers=a.workers, return_params=True)
(Xv, yv, pv, bv, pva) = stratify(Xv, yv, pv, bv, pva)
(Xt, yt, pt, bt, pte) = stratify(Xt, yt, pt, bt, pte)
q = np.random.default_rng(a.perm_seed).permutation(len(X))
out = dict(Xtr=X[q], ytr_c=y[q], ytr_p=p[q], btr=b[q], ptr=[ptr[i] for i in q], Xva=Xv, yva_c=yv, yva_p=pv, bva=bv, pva=pva, Xte=Xt, yte_c=yt, yte_p=pt, bte=bt, pte=pte, seq_len=X.shape[-1])
os.makedirs(os.path.dirname(a.out), exist_ok=True)
pickle.dump(out, open(a.out, 'wb'), protocol=4)
man = {'seed': a.seed, 'path': a.out, 'n_train': len(X), 'n_val': len(Xv), 'n_test': len(Xt), 'elapsed': time.time() - t0, 'keys': list(out)}
open(Path(a.out).with_suffix(''), 'w').write(json.dumps(man, indent=2) + '\n')
print(json.dumps(man, indent=2))
