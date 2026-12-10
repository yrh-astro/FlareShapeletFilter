import os
import sys
import json
import pickle
import numpy as np
ROOT = '/root/模型/新模型1107/paper_final_two_models_freeze/all_sim_amp05_10_experiment'
sys.path[:0] = [ROOT + '/code']
from config import CFG
from simulate_lightcurves import LightCurveSimulator
OUT = '/root/模型/新模型1107/paper_final_two_models_freeze/all_sim_amp05_10_experiment/data/lowamp_cache.pkl'
CFG.FLARE_AMP_MIN = 0.5
CFG.FLARE_AMP_MAX = 1.0
CFG.TDE_ALPHA_PRIOR = 'normal'
CFG.TDE_ALPHA_SIGMA = 0.5
sim = LightCurveSimulator(CFG)
print(f'[alphaN] prior=normal mean=-5/3 sigma={CFG.TDE_ALPHA_SIGMA}, amp={CFG.FLARE_AMP_MIN}-{CFG.FLARE_AMP_MAX}', flush=True)
(X, y, p, g) = sim.generate_parallel(30000, seed=20261110, workers=12)
(Xv, yv, pv, gv) = sim.generate_parallel(6000, seed=20261112, workers=12)
(Xt, yt, pt, gt) = sim.generate_parallel(6000, seed=20261113, workers=12)

def stratify(X, y, p, g):
    (xs, ys, ps, gs) = ([], [], [], [])
    for c in [0, 1, 2]:
        i = np.where(y == c)[0]
        xs.append(X[i])
        ys.append(np.full(len(i), c, np.int64))
        ps.append(p[i])
        gs.append(np.array([f'all_sim:{c}:{j}' for j in range(len(i))]))
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(ps), np.concatenate(gs))
(sel, yy, pp, gg) = ([], [], [], [])
for c in [0, 1, 2]:
    i = np.where(y == c)[0][:30000]
    sel.append(X[i])
    yy.append(np.full(len(i), c, np.int64))
    pp.append(p[i])
    gg.append(np.array([f'all_sim:{c}:{j}' for j in range(len(i))]))
X = np.concatenate(sel)
y = np.concatenate(yy)
p = np.concatenate(pp)
g = np.concatenate(gg)
rng = np.random.default_rng(20261111)
q = rng.permutation(len(X))
(Xv, yv, pv, gv) = stratify(Xv, yv, pv, gv)
(Xt, yt, pt, gt) = stratify(Xt, yt, pt, gt)
out = dict(Xtr=X[q], ytr_c=y[q], ytr_p=p[q], grp_tr=g[q], Xva=Xv, yva_c=yv, yva_p=pv, grp_va=gv, Xte=Xt, yte_c=yt, yte_p=pt, grp_te=gt, seq_len=X.shape[-1])
pickle.dump(out, open(OUT, 'wb'), protocol=4)
stats = {}
for (name, XX, YY) in [('train', X, y), ('val', Xv, yv), ('test', Xt, yt)]:
    m = XX[:, 2] > 0.5
    v = np.where(m, XX[:, 0], np.nan)
    amp = np.nanmax(v, 1) - np.nanmedian(v, 1)
    stats[name] = {'n': int(len(XX)), 'class_counts': np.bincount(YY, minlength=3).tolist(), 'median_peak_amp_flare': float(np.median(amp[YY != 0]))}
json.dump({'alpha_prior': 'normal', 'alpha_mean': -5 / 3, 'alpha_sigma': 0.5, 'amp_min': CFG.FLARE_AMP_MIN, 'amp_max': CFG.FLARE_AMP_MAX, 'path': OUT, 'stats': stats}, open('/root/模型/新模型1107/paper_final_two_models_freeze/all_sim_amp05_10_experiment/data/lowamp_manifest.json', 'w'), indent=2)
print('[alphaN] saved', out['Xtr'].shape, np.bincount(y, minlength=3).tolist(), flush=True)
print(json.dumps(stats, indent=2), flush=True)
