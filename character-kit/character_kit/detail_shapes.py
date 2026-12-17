"""Explicit eye-rim angular morphs and body cross-section detail.
No automatic anatomy recognition, topology edits or persistent weight changes.
"""
import numpy as np
from . import structure,eye,final_solver,surface_smooth

def eye_field(base,points,ids,surface,graph,locked,seams,side,width,upper,lower,tilt):
    a=np.asarray(base,float);ids,gap=eye.rim_reference(a,points,ids,surface)
    vals=np.array([width,upper,lower,tilt],float)
    if not np.isfinite(vals).all() or np.any(np.abs(vals[:3])>.3) or abs(tilt)>15 or side not in (-1,1):raise ValueError('invalid eye detail range')
    center,radius,_=eye.sphere_proxy(points)
    q=a[ids]-center;v=q.copy()
    mid=float(np.median(q[:,2]));xmid=float(np.median(q[:,0]))
    v[:,0]=xmid+(q[:,0]-xmid)*(1+width)
    dz=q[:,2]-mid
    v[:,2]=mid+dz*(1+np.where(dz>=0,upper,lower))
    angle=np.deg2rad(tilt)*side
    x=v[:,0]-xmid;z=v[:,2]-mid
    v[:,0]=xmid+np.cos(angle)*x-np.sin(angle)*z
    v[:,2]=mid+np.sin(angle)*x+np.cos(angle)*z
    direction=v/np.linalg.norm(v,axis=1)[:,None]
    r=radius if surface is None else surface(direction)
    target=center+direction*(r+gap*radius)[:,None]
    fixed=np.asarray(locked,bool);free=ids[~fixed[ids]]
    if len(free)<6:raise ValueError('at least six unprotected rim points required')
    corr=np.zeros_like(a);corr[free]=(target-a[ids])[~fixed[ids]]
    seeds=np.zeros(len(a),bool);seeds[free]=True
    # Limit diffusion to connected rings close to the actual globe.
    near=(np.linalg.norm(a-center,axis=1)<radius*1.85)&~fixed
    freedom=final_solver.grow(seeds,graph,4)&near
    anchor=corr.copy()
    for _ in range(8):
        avg=surface_smooth.average(corr,graph)
        sel=freedom&~seeds
        corr[sel]=.78*avg[sel]
        corr[seeds]=anchor[seeds];corr[~freedom]=0
    out=final_solver.share_correction(a,a+corr,freedom,seams)
    return out,free,target[~fixed[ids]],freedom

def anchor(controls,region,plane,side=0):
    candidates=[]
    for k,v in controls.items():
        if v.get('region')!=region or v.get('detail_key') or v.get('parent') or not v.get('enabled',True):continue
        p=np.asarray(v['rest'],float)[:3,3]
        if side and side*(p[0]-plane)<=0:continue
        candidates.append((k,p))
    if len(candidates)!=1:raise ValueError('confirm '+region+' landmark')
    return candidates[0]

def segment(base,start,end,mask,amount):
    a=np.asarray(base,float);p=np.asarray(start,float);q=np.asarray(end,float)
    v=q-p;length=float(np.linalg.norm(v))
    if length<=1e-8 or not np.isfinite(amount) or abs(amount)>.3:raise ValueError('invalid segment')
    axis=v/length;t=(a-p)@axis/length
    radial=a-(p+t[:,None]*v)
    w=structure.smooth(t/.30)*(1-structure.smooth((t-.70)/.30))*np.clip(mask,0,1)
    return radial*(amount*w)[:,None],w

def torso(base,controls,plane,arm,widths,depths):
    a=np.asarray(base,float);h=float(np.ptp(a[:,2]));z=a[:,2]
    _,hip=anchor(controls,'PELVIS_VOLUME',plane);_,waist=anchor(controls,'WAIST',plane);_,neck=anchor(controls,'NECK',plane)
    sh=np.mean([anchor(controls,'SHOULDER',plane,s)[1] for s in (-1,1)],axis=0)
    chest=waist.copy();chest[2]=waist[2]+.67*(sh[2]-waist[2])
    k=np.array([hip[2]-.085*h,hip[2],waist[2],chest[2],neck[2]])
    if np.min(np.diff(k))<.018*h:raise ValueError('invalid torso landmark order')
    def profile(values):
        v=np.r_[0.,values,0.];out=np.zeros(len(a))
        for i in range(4):
            ids=(z>=k[i])&(z<=k[i+1]);out[ids]=v[i]+(v[i+1]-v[i])*structure.smooth((z[ids]-k[i])/(k[i+1]-k[i]))
        return out
    widths=np.asarray(widths,float);depths=np.asarray(depths,float)
    if not np.isfinite([widths,depths]).all() or np.max(np.abs([widths,depths]))>.3:raise ValueError('invalid torso detail range')
    cy=[]
    for p in (hip,waist,chest):
        ids=(np.abs(z-p[2])<h*.018)&(np.abs(a[:,0]-plane)<h*.135)&(arm<.5)
        if ids.sum()<8:raise ValueError('insufficient torso cross section')
        cy.append(.5*(np.percentile(a[ids,1],5)+np.percentile(a[ids,1],95)))
    center=np.interp(z,k[1:4],cy)
    gate=(1-np.clip(arm,0,1))*(1-structure.smooth((np.abs(a[:,0]-plane)-h*.13)/(h*.06)))
    d=np.zeros_like(a);d[:,0]=(a[:,0]-plane)*profile(widths)*gate;d[:,1]=(a[:,1]-center)*profile(depths)*gate
    return d

def safe_key(base,make,protect,reference,query,counts,minimum=.5):
    """Try bounded explicit strengths. Never silently return a neutral key."""
    a=np.asarray(base,float);fixed=np.asarray(protect)>1e-8
    for factor in (1.,.85,.70,.50,.35,.25):
        if factor<minimum:break
        x,metrics=make(factor);x=np.asarray(x,np.float32).astype(float)
        if not np.isfinite(x).all() or not np.array_equal(a[fixed],x[fixed]):continue
        if np.max(np.linalg.norm(x-a,axis=1))<=1e-7:continue
        if not any(counts(x,reference)) and not query(x):
            return x,dict(metrics,factor=factor,max_mm=float(np.max(np.linalg.norm(x-a,axis=1))*1000))
    raise ValueError('안전한 변형을 찾지 못했습니다. 입력을 줄이거나 기준점/웨이트를 확인하세요.')
