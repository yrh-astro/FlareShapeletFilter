import os, sys, pickle
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT + '/code']
from config import CFG
from simulate_lightcurves import LightCurveSimulator
CFG.FLARE_AMP_MIN = 0.5
CFG.FLARE_AMP_MAX = 1.0
CFG.TDE_ALPHA_PRIOR = 'normal'
CFG.TDE_ALPHA_SIGMA = 0.5
sim = LightCurveSimulator(CFG)
(X, y, p, bm) = sim.generate_parallel(6000, seed=20261113, workers=12)
d = pickle.load(open(os.path.join(ROOT, 'data/lowamp_cache.pkl'), 'rb'))
X0 = np.asarray(d['Xte'])
y0 = np.asarray(d['yte_c'])
print('raw', X.shape, 'cache', X0.shape, 'X equal', bool(np.array_equal(X, X0)), 'y equal', bool(np.array_equal(y, y0)), flush=True)
if not np.array_equal(X, X0):
    idx = []
    for c in [0, 1, 2]:
        idx.extend(np.where(y == c)[0].tolist())
    Xs = X[idx]
    ys = y[idx]
    bs = bm[idx]
    print('stratified equal', bool(np.array_equal(Xs, X0)), bool(np.array_equal(ys, y0)), flush=True)
    if not np.array_equal(Xs, X0):
        raise SystemExit('cannot align bmag to cache')
    bm = bs
    y = ys
pickle.dump({'bte': np.asarray(bm, dtype=float), 'yte_c': np.asarray(y), 'n': len(bm)}, open(os.path.join(ROOT, 'data/lowamp_test_bmag.pkl'), 'wb'), protocol=4)
print('bmag range', float(np.min(bm)), float(np.max(bm)), 'corr bmag/mederr', round(float(np.corrcoef(bm, np.median(X0[:, 1, :], axis=1))[0, 1]), 3), flush=True)
print('saved', flush=True)
