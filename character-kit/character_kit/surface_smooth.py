"""Local displacement diffusion. Original detail and topology remain untouched."""
import numpy as np

def prepare(base, edges):
    a=np.asarray(base,float); e=np.asarray(edges,int).reshape(-1,2)
    i,j=e.T
    length=np.linalg.norm(a[i]-a[j],axis=1)
    valid=length>1e-12
    i,j,length=i[valid],j[valid],length[valid]
    med=float(np.median(length)) if len(length) else 1.
    weight=1/np.clip(length,med*.25,med*4)
    src=np.r_[i,j]; dst=np.r_[j,i]; w=np.r_[weight,weight]
    den=np.bincount(src,weights=w,minlength=len(a))
    return src,dst,w,den

def average(delta, prepared):
    src,dst,w,den=prepared
    result=np.column_stack([np.bincount(src,weights=w*delta[dst,k],minlength=len(delta)) for k in range(3)])
    return np.divide(result,den[:,None],out=delta.copy(),where=den[:,None]>0)

def roughness(base, result, influence, prepared):
    delta=np.asarray(result,float)-np.asarray(base,float)
    active=(np.asarray(influence)>1e-8)&(prepared[3]>0)
    if not np.any(active):return 0.
    residual=delta-average(delta,prepared)
    return float(np.sqrt(np.mean(np.sum(residual[active]**2,axis=1))))

def smooth_local(base,result,influence,prepared,iterations=6,strength=.65,protect=None):
    a=np.asarray(base,float); raw=np.asarray(result,float); w=np.clip(np.asarray(influence,float),0,1)
    p=np.zeros(len(a)) if protect is None else np.clip(np.asarray(protect,float),0,1)
    if a.shape!=raw.shape or w.shape!=(len(a),) or p.shape!=w.shape or not all(np.isfinite(x).all() for x in (a,raw,w,p)):raise ValueError('invalid smoothing input')
    if not len(a) or iterations<=0 or strength<=0:return raw.copy()
    # Full influence, protected vertices and zero influence remain exact.
    freedom=np.clip(4*w*(1-w),0,1)*(1-p)
    freedom[(w<=1e-8)|(w>=.95)|(p>=1-1e-8)]=0
    alpha=np.clip(strength,0,1)*.65*freedom
    original=raw-a; delta=original.copy()
    # Only active receiver vertices contribute to the roughness score or
    # update. Include all their neighbors (including unchanged anchors).
    active=np.flatnonzero((w>1e-8)&(prepared[3]>0))
    if not len(active):return raw.copy()
    if len(active)<len(a)*.65:
        src,dst,ew,den=prepared
        remap=np.full(len(a),-1,dtype=np.intp);remap[active]=np.arange(len(active))
        take=remap[src]>=0
        si=remap[src[take]];di=dst[take];sw=ew[take];sd=den[active]
        def local_avg(v):
            return np.column_stack([np.bincount(si,weights=sw*v[di,k],minlength=len(active)) for k in range(3)])/sd[:,None]
        def score(v):
            residual=v[active]-local_avg(v)
            return float(np.sqrt(np.mean(np.sum(residual**2,axis=1))))
        best=delta[active].copy();best_score=score(original)
        # Only active vertices change. Cache the coordinate round trip
        # for every other vertex; preserve the old score exactly.
        rounded=(a+delta)-a
        local_base=a[active];local_original=original[active];local_alpha=alpha[active,None]
        for _ in range(min(int(iterations),24)):
            target=.85*local_avg(delta)+.15*local_original
            delta[active]+=(target-delta[active])*local_alpha
            rounded[active]=(local_base+delta[active])-local_base
            value=score(rounded)
            if value<best_score:best=delta[active].copy();best_score=value
        out=raw.copy();out[active]=a[active]+best
        out[alpha==0]=raw[alpha==0]
        return out
    best=delta.copy(); best_score=roughness(a,raw,w,prepared)
    for _ in range(min(int(iterations),24)):
        # Mild tether to the original displacement avoids excessive redistribution.
        target=.85*average(delta,prepared)+.15*original
        delta+=(target-delta)*alpha[:,None]
        score=roughness(a,a+delta,w,prepared)
        if score<best_score:best=delta.copy();best_score=score
    out=a+best
    out[alpha==0]=raw[alpha==0]
    return out
