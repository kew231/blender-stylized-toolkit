"""Anchored, length-weighted displacement regularization (NumPy only)."""
import numpy as np

def refine(base,result,edges,influence,iterations=4,strength=.45,protect=None):
    base=np.asarray(base,dtype=float); delta=np.asarray(result,dtype=float)-base
    e=np.asarray(edges,dtype=int).reshape(-1,2)
    w=np.clip(np.asarray(influence,dtype=float),0,1)
    p=np.zeros(len(base)) if protect is None else np.clip(np.asarray(protect,dtype=float),0,1)
    if not len(e) or iterations<=0 or strength<=0: return base+delta
    lengths=np.linalg.norm(base[e[:,1]]-base[e[:,0]],axis=1)
    positive=lengths[lengths>1e-12]
    if not len(positive): return base+delta
    med=np.median(positive)
    ew=1/np.clip(lengths,med*.2,med*5)
    den=np.bincount(e.ravel(),weights=np.repeat(ew,2),minlength=len(base))
    # Peak, protected and outside vertices are exact anchors. Transition only.
    freedom=np.clip(4*w*(1-w),0,1)*(1-p)
    freedom[(w<=1e-8)|(w>=.95)|(p>=1-1e-8)]=0
    alpha=np.clip(strength,0,1)*freedom*(den>0)
    original=delta.copy()
    for _ in range(int(iterations)):
        sums=np.zeros_like(delta)
        np.add.at(sums,e[:,0],delta[e[:,1]]*ew[:,None]); np.add.at(sums,e[:,1],delta[e[:,0]]*ew[:,None])
        avg=sums/np.maximum(den,1e-30)[:,None]
        delta=original+(avg-original)*alpha[:,None]
    return base+delta


def active_influence(base,controls,currents,weights):
    """Exclude inactive handles; compare small matrices in one vectorized pass."""
    out=np.zeros(len(base))
    ids=[cid for cid,info in controls.items() if info.get('enabled',True) and cid in weights]
    if not ids:return out
    rest=np.asarray([controls[cid]['rest'] for cid in ids],dtype=float).reshape(-1,4,4)
    current=np.asarray([currents.get(cid,rest[i]) for i,cid in enumerate(ids)],dtype=float).reshape(-1,4,4)
    active=np.flatnonzero(~np.isclose(current,rest,rtol=0,atol=1e-9).all(axis=(1,2)))
    for i in active:
        np.maximum(out,np.clip(weights[ids[i]],0,1),out=out)
    return out
