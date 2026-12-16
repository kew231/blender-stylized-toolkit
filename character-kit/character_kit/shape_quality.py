"""Bounded facial boundary polish. No weights, topology, or core landmark edits."""
import numpy as np
from . import surface_smooth, final_solver, adaptive_engine
FACE={'CHIN','JAW','CHEEK','FOREHEAD','ORBIT','EYE_IN','EYE_OUT','EYE_UP','EYE_LOW','BROW','NOSE_ROOT','NOSE_BRIDGE','NOSE','NOSE_WING','PHILTRUM','MOUTH_CENTER','MOUTH','LIP_UP','LIP_LOW','EAR'}
def influence(controls,currents,weights,base):
    w=np.zeros(len(base));locked=np.zeros(len(base),bool);any_face=False
    for k,v in controls.items():
        if k not in weights:continue
        a=np.asarray(weights[k]);manual=v.get('weight_source')!='AUTO'
        if manual:locked|=a>1e-8
        if not v.get('enabled',True) or v.get('strength',1.)<=0 or np.allclose(currents[k],v['rest'],rtol=0,atol=1e-8):continue
        if manual or v.get('region') not in FACE or v.get('parent'):return None
        np.maximum(w,a,out=w);any_face=True
    if not any_face:return None
    return w,locked
def metrics(base,x,ref,graph,mask):
    e,l,t,ar=ref
    ee=np.abs(np.log(np.maximum(np.linalg.norm(x[e[:,1]]-x[e[:,0]],axis=1)/l,1e-12)))
    p=x[t];aa=np.abs(np.log(np.maximum(np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)/ar,1e-12)))
    def score(a):return (float(np.percentile(a,95)),float(a.max())) if len(a) else (0.,0.)
    return (surface_smooth.roughness(base,x,mask,graph),*score(ee),*score(aa))
def polish(base,raw,ref,graph,weights,locked,protect,seams,valid=lambda x:True):
    a=np.asarray(base,float);r=np.asarray(raw,float);w=np.asarray(weights,float);p=np.asarray(protect,float)
    freedom=(w>1e-8)&(w<.9)&~locked&(p<=1e-8)&np.any(r!=a,axis=1)
    if not freedom.any():return r,False,0.,0.
    ref=adaptive_engine.active_reference(ref,w>1e-8)
    initial=metrics(a,r,ref,graph,w);best=r;best_m=initial
    if initial[0]<=1e-15:return r,False,initial[0],initial[0]
    maxmove=float(np.linalg.norm(r-a,axis=1).max());limit=maxmove*.15
    orig=r-a;cur=orig.copy();alpha=.65*np.clip(4*w*(1-w),0,1)
    for i in range(10):
        avg=surface_smooth.average(cur,graph)
        cur[freedom]+=(.85*avg[freedom]+.15*orig[freedom]-cur[freedom])*alpha[freedom,None]
        if i not in (1,3,5,9):continue
        correction=cur-orig;n=np.linalg.norm(correction,axis=1)
        correction*=np.minimum(1.,limit/np.maximum(n,1e-30))[:,None]
        # Line-search the correction rather than accepting only a full step.
        # Tiny safe steps can improve a transition without shifting the core.
        for f in (1.,.5,.25,.125,.0625):
            cand=final_solver.share_correction(r,r+correction*f,freedom,seams)
            m=metrics(a,cand,ref,graph,w)
            if m[0]<best_m[0]-1e-15 and all(y<=x+max(.003,.03*x) for x,y in zip(initial[1:],m[1:])) and not any(adaptive_engine.distortion_counts(cand,ref)) and valid(cand):
                best=cand;best_m=m
                break
    return best,best is not r,initial[0],best_m[0]
