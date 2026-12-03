import argparse, pickle, re, sys
import numpy as np, torch
sys.path.insert(0,'.')
from config import CFG
from model import ShapeFormerConv


def jkey(s):
    q=re.findall(r'J\d{6}\.\d{2}[_+-]\d{6}\.\d{1,2}',str(s))
    return q[-1] if q else str(s)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--in-cache',required=True,help='base training cache (v5-style)')
    ap.add_argument('--real-eval-cache',required=True,help='real_eval .npz containing ORD groups')
    ap.add_argument('--init-model',required=True,help='model used to score hard negatives')
    ap.add_argument('--out-cache',required=True,help='output v7-style cache')
    ap.add_argument('--hard-negatives',type=int,default=1200)
    ap.add_argument('--seed',type=int,default=2026)
    a=ap.parse_args()
    D=pickle.load(open(a.in_cache,'rb'))
    N=np.load(a.real_eval_cache,allow_pickle=True); Xr,G,NM=N['X'],N['groups'],N['names']
    oi=np.where(G=='ORD')[0]; keys=np.array([jkey(n) for n in NM])[oi]
    uk=sorted(set(keys)); np.random.default_rng(a.seed).shuffle(uk); cal=set(uk[:len(uk)//2])
    cal_mask=np.array([k in cal for k in keys])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m=ShapeFormerConv(input_channels=3,num_shapelets=CFG.NUM_SHAPELETS,shapelet_length=CFG.SHAPELET_LENGTH,d_gen=CFG.D_GEN,num_classes=3,n_heads=CFG.N_HEADS,num_layers=CFG.N_LAYERS,max_seq_len=CFG.seq_len(),k_top=CFG.K_TOP,groups=CFG.SHAPELET_GROUPS).to(device)
    sd=torch.load(a.init_model,map_location=device); sd=sd.get('state',sd) if isinstance(sd,dict) else sd
    m.load_state_dict(sd); m.eval()
    with torch.no_grad():
        p=[]
        for i in range(0,len(Xr),16):
            lg,_=m(torch.tensor(Xr[i:i+16],dtype=torch.float32).to(device)); pr=torch.softmax(lg,1); p.append((pr[:,1]+pr[:,2]).cpu().numpy())
    p=np.concatenate(p); po=p[oi]
    cand=np.where(cal_mask)[0]; order=cand[np.argsort(po[cand])[::-1]][:a.hard_negatives]
    hn_idx=oi[order]; print('hard negatives',len(hn_idx),'p range',po[order].min(),po[order].max())
    rng=np.random.default_rng(a.seed+5)

    def aug(X):
        Y=X.copy(); sh=int(rng.integers(-30,31)); Y=np.roll(Y,sh,axis=1); o=Y[2]>0.5
        sig=rng.uniform(.01,.03,o.sum()); Y[0][o]=np.clip(Y[0][o]+rng.normal(0,sig),0,None)
        drop=rng.random(o.sum())<.05; Y[2][np.where(o)[0][drop]]=0
        return Y
    Xs=[];ys=[];ps=[];gs=[];ss=[]
    for i in hn_idx:
        for _ in range(4):
            Xs.append(aug(Xr[i])); ys.append(0); ps.append(0.0); gs.append(NM[i]); ss.append(1)
    Xa=np.stack(Xs).astype(np.float32); ya=np.array(ys,np.int64); pa=np.array(ps,np.float32); ga=np.array(gs); sa=np.array(ss,np.int8)
    if 'grp_tr' not in D:
        D['grp_tr']=np.array([f'sim:{i}' for i in range(len(D['ytr_c']))])
    if 'src_tr' not in D:
        D['src_tr']=np.zeros(len(D['ytr_c']),dtype=np.int8)
    D['Xtr']=np.concatenate([D['Xtr'],Xa],0); D['ytr_c']=np.concatenate([D['ytr_c'],ya]); D['ytr_p']=np.concatenate([D['ytr_p'],pa]); D['grp_tr']=np.concatenate([D['grp_tr'],ga]); D['src_tr']=np.concatenate([D['src_tr'],sa])
    pickle.dump(D,open(a.out_cache,'wb'),protocol=4)
    print('saved',a.out_cache,'train',len(D['Xtr']),'class',np.bincount(D['ytr_c']))
if __name__=='__main__': main()
