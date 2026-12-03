import argparse, glob, os, pickle, re
import numpy as np
import pandas as pd

try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None
from trend_pipeline import load_real_csv_to_input

def is_sim(g):
    return str(g).startswith('sim')


def read_coord_table(path):
    d=pd.read_csv(path)
    low={c.lower():c for c in d.columns}
    nc=low.get('name'); rac=low.get('ra'); decc=low.get('dec')
    if not all([nc,rac,decc]): raise SystemExit(f'{path}: need Name,RA,DEC')
    out=d[[nc,rac,decc]].copy(); out.columns=['Name','RA','DEC']
    out['RA']=pd.to_numeric(out['RA'],errors='coerce'); out['DEC']=pd.to_numeric(out['DEC'],errors='coerce')
    return out.dropna(subset=['RA','DEC'])

def index_real_csv(root):
    files=glob.glob(os.path.join(root,'**','*.csv'),recursive=True)
    by_stem={os.path.splitext(os.path.basename(p))[0]:p for p in files}
    return files,by_stem

def first_coord(path):
    try:
        d=pd.read_csv(path,nrows=5)
        low={c.lower():c for c in d.columns}
        for a,b in [('ra_1','dec_1'),('ra','dec')]:
            if a in low and b in low:
                ra=pd.to_numeric(d[low[a]],errors='coerce').dropna()
                dec=pd.to_numeric(d[low[b]],errors='coerce').dropna()
                if len(ra) and len(dec): return float(ra.iloc[0]),float(dec.iloc[0])
    except Exception: pass
    return None

def build_real_arrays(real_lc_dir, real_agn, tns_agn, tns_tde, t_grid, band='zg', match_arcsec=3.0):
    files,by_stem=index_real_csv(real_lc_dir)

    coord_paths=[]; coord_vals=[]
    for p in files:
        c=first_coord(p)
        if c: coord_paths.append(p); coord_vals.append(c)
    tree=None
    if coord_vals and cKDTree is not None:
        arr=np.radians(np.asarray(coord_vals,float)); tree=cKDTree(np.c_[np.cos(arr[:,1])*np.cos(arr[:,0]),np.cos(arr[:,1])*np.sin(arr[:,0]),np.sin(arr[:,1])])
    def find(row):
        name=str(row['Name']); stem=os.path.splitext(os.path.basename(name))[0]
        if stem in by_stem: return by_stem[stem]
        if tree is None: return None
        q=np.radians([row['RA'],row['DEC']]); u=np.array([np.cos(q[1])*np.cos(q[0]),np.cos(q[1])*np.sin(q[0]),np.sin(q[1])])
        dist,idx=tree.query(u,k=1); sep=np.degrees(np.arccos(np.clip(np.dot(u,tree.data[idx]),-1,1)))*3600
        return coord_paths[idx] if sep<=match_arcsec else None
    rows=[]
    for cls,tab in [(0,real_agn),(1,tns_agn),(2,tns_tde)]:
        for _,r in tab.iterrows():
            p=find(r)
            if not p: continue
            try: X=load_real_csv_to_input(p,t_grid,band=band)
            except Exception: continue
            rows.append((X,cls,str(r['Name']),p))
    if not rows: raise SystemExit('no real light curves matched; check --real-lc-dir / coordinate tables')
    X=np.stack([r[0] for r in rows]).astype(np.float32)
    y=np.array([r[1] for r in rows],np.int64); g=np.array(['real:'+r[2] for r in rows])
    p=np.zeros(len(rows),np.float32)
    print('real matched',len(rows),'classes',np.bincount(y,minlength=3).tolist())
    return X,y,p,g

def main():
    ap=argparse.ArgumentParser(description="Build a ZTF sim/real training cache from one interface.")
    ap.add_argument('--normal-cache',required=True,help='all-simulation cache used for val/test and optional filling')
    ap.add_argument('--out',required=True,help='output cache')
    ap.add_argument('--use-real',action='store_true',help='add real ZTF AGN and TNS events')
    ap.add_argument('--real-lc-dir',default='',help='directory containing real ZTF CSV files')
    ap.add_argument('--real-agn',default='',help='4,649 real AGN coordinate CSV')
    ap.add_argument('--tns-agn',default='',help='155 AGN TNS coordinate CSV')
    ap.add_argument('--tns-tde',default='',help='155 TDE TNS coordinate CSV')
    ap.add_argument('--match-arcsec',type=float,default=3.0)
    ap.add_argument('--seq-len',type=int,default=807)
    ap.add_argument('--seed',type=int,default=202)
    a=ap.parse_args()
    norm=pickle.load(open(a.normal_cache,'rb'))
    out=dict(Xtr=norm['Xtr'],ytr_c=norm['ytr_c'],ytr_p=norm['ytr_p'],grp_tr=norm.get('grp_tr',np.array([f'sim:{i}' for i in range(len(norm['ytr_c']))])),
             Xva=norm['Xva'],yva_c=norm['yva_c'],yva_p=norm['yva_p'],grp_va=norm.get('grp_va',np.array([f'sim:{i}' for i in range(len(norm['yva_c']))])),
             Xte=norm['Xte'],yte_c=norm['yte_c'],yte_p=norm['yte_p'],grp_te=norm.get('grp_te',np.array([f'sim:{i}' for i in range(len(norm['yte_c']))])),
             seq_len=int(norm.get('seq_len',a.seq_len)))
    if a.use_real:
        if not (a.real_lc_dir and a.real_agn and a.tns_agn and a.tns_tde):
            raise SystemExit('--use-real requires --real-lc-dir --real-agn --tns-agn --tns-tde')
        t_grid=np.arange(0,2416+3,3,dtype=float)
        Xr,yr,pr,gr=build_real_arrays(a.real_lc_dir,read_coord_table(a.real_agn),read_coord_table(a.tns_agn),read_coord_table(a.tns_tde),t_grid,match_arcsec=a.match_arcsec)
        out['Xtr']=np.concatenate([norm['Xtr'],Xr],0)
        out['ytr_c']=np.concatenate([norm['ytr_c'],yr])
        out['ytr_p']=np.concatenate([norm['ytr_p'],pr])
        out['grp_tr']=np.concatenate([out['grp_tr'],gr])
        print('real added',len(Xr),'classes',np.bincount(yr,minlength=3).tolist())
    else:
        print('real light curves disabled; writing normal cache only')
    pickle.dump(out,open(a.out,'wb'),protocol=4)
    print('saved',a.out,'train',out['Xtr'].shape,'class',np.bincount(out['ytr_c'],minlength=3).tolist())
if __name__=='__main__': main()
