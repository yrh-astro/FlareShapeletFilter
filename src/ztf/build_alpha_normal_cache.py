import argparse
import json
import os
import pickle
import sys
import numpy as np

ROOT=os.environ.get("FLARESHAPELET_ROOT",os.path.abspath(os.path.join(os.path.dirname(__file__),"../..")))
sys.path.insert(0,os.path.dirname(__file__))
from config import CFG
from simulate_lightcurves import LightCurveSimulator

def stratify(X,y,p,g):
    xs,ys,ps,gs=[],[],[],[]
    for c in [0,1,2]:
        i=np.where(y==c)[0]
        xs.append(X[i]); ys.append(np.full(len(i),c,np.int64)); ps.append(p[i])
        gs.append(np.array([f"all_sim:{c}:{j}" for j in range(len(i))]))
    return np.concatenate(xs),np.concatenate(ys),np.concatenate(ps),np.concatenate(gs)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,help='output all-simulation cache')
    ap.add_argument('--n-train',type=int,default=30000)
    ap.add_argument('--n-val',type=int,default=6000)
    ap.add_argument('--n-test',type=int,default=6000)
    ap.add_argument('--amp-min',type=float,default=1.0)
    ap.add_argument('--amp-max',type=float,default=2.5)
    ap.add_argument('--fwhm-min',type=float,default=100)
    ap.add_argument('--fwhm-max',type=float,default=1000)
    ap.add_argument('--alpha-prior',choices=['normal','uniform'],default='normal')
    ap.add_argument('--alpha-mean',type=float,default=-5.0/3.0)
    ap.add_argument('--alpha-std',type=float,default=0.5)
    ap.add_argument('--alpha-min',type=float,default=-5.0/3.0)
    ap.add_argument('--alpha-max',type=float,default=0.0)
    ap.add_argument('--edge-peak-frac',type=float,default=0.0)
    ap.add_argument('--seed',type=int,default=20261110)
    ap.add_argument('--workers',type=int,default=12)
    a=ap.parse_args()

    CFG.FLARE_AMP_MIN=a.amp_min; CFG.FLARE_AMP_MAX=a.amp_max
    CFG.FLARE_FWHM_MIN=a.fwhm_min; CFG.FLARE_FWHM_MAX=a.fwhm_max
    CFG.TDE_ALPHA_PRIOR=a.alpha_prior
    CFG.TDE_ALPHA_MEAN=a.alpha_mean; CFG.TDE_ALPHA_STD=a.alpha_std
    CFG.TDE_ALPHA_MIN=a.alpha_min; CFG.TDE_ALPHA_MAX=a.alpha_max
    CFG.EDGE_PEAK_FRAC=a.edge_peak_frac

    sim=LightCurveSimulator(CFG)
    print(f"[sim] amp={a.amp_min}-{a.amp_max} fwhm={a.fwhm_min}-{a.fwhm_max} "
          f"alpha={a.alpha_prior}({a.alpha_mean},{a.alpha_std}) edge={a.edge_peak_frac}",flush=True)
    X,y,p,g=sim.generate_parallel(a.n_train,seed=a.seed,workers=a.workers)
    Xv,yv,pv,gv=sim.generate_parallel(a.n_val,seed=a.seed+2,workers=a.workers)
    Xt,yt,pt,gt=sim.generate_parallel(a.n_test,seed=a.seed+3,workers=a.workers)

    sel,yy,pp,gg=[],[],[],[]
    for c in [0,1,2]:
        i=np.where(y==c)[0][:a.n_train]
        sel.append(X[i]); yy.append(np.full(len(i),c,np.int64)); pp.append(p[i])
        gg.append(np.array([f"all_sim:{c}:{j}" for j in range(len(i))]))
    X=np.concatenate(sel); y=np.concatenate(yy); p=np.concatenate(pp); g=np.concatenate(gg)
    rng=np.random.default_rng(a.seed+1); q=rng.permutation(len(X))
    Xv,yv,pv,gv=stratify(Xv,yv,pv,gv)
    Xt,yt,pt,gt=stratify(Xt,yt,pt,gt)
    out=dict(Xtr=X[q],ytr_c=y[q],ytr_p=p[q],grp_tr=g[q],
             Xva=Xv,yva_c=yv,yva_p=pv,grp_va=gv,
             Xte=Xt,yte_c=yt,yte_p=pt,grp_te=gt,seq_len=X.shape[-1])
    os.makedirs(os.path.dirname(a.out) or '.',exist_ok=True)
    pickle.dump(out,open(a.out,'wb'),protocol=4)
    stats={}
    for name,XX,YY in [('train',X,y),('val',Xv,yv),('test',Xt,yt)]:
        m=XX[:,2]>.5; v=np.where(m,XX[:,0],np.nan)
        amp=np.nanmax(v,1)-np.nanmedian(v,1)
        stats[name]={'n':int(len(XX)),'class_counts':np.bincount(YY,minlength=3).tolist(),
                     'median_peak_amp_flare':float(np.median(amp[YY!=0]))}
    manifest={'alpha_prior':a.alpha_prior,'alpha_mean':a.alpha_mean,'alpha_std':a.alpha_std,
              'amp_min':a.amp_min,'amp_max':a.amp_max,'path':a.out,'stats':stats}
    with open(os.path.join(os.path.dirname(a.out) or '.','alphaN_manifest.json'),'w') as f:
        json.dump(manifest,f,indent=2)
    print('[sim] saved',out['Xtr'].shape,np.bincount(y,minlength=3).tolist())
if __name__=='__main__': main()
