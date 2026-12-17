"""Explicit eye-rim angular morphs and body cross-section detail.
No automatic anatomy recognition, topology edits or persistent weight changes.
"""
import numpy as np
import heapq
from . import structure,eye,final_solver,surface_smooth

def geodesic_support(base,graph,seeds,allowed,limit):
    a=np.asarray(base,float);src,dst=graph[:2]
    take=allowed[src]&allowed[dst];u=src[take];v=dst[take]
    lengths=np.linalg.norm(a[u]-a[v],axis=1);adj={}
    for i,j,l in zip(u,v,lengths):adj.setdefault(int(i),[]).append((int(j),float(l)))
    dist=np.full(len(a),np.inf);owner=np.full(len(a),-1,int);heap=[]
    for i in np.flatnonzero(seeds&allowed):
        dist[i]=0.;owner[i]=i;heapq.heappush(heap,(0.,int(i)))
    while heap:
        value,i=heapq.heappop(heap)
        if value!=dist[i]:continue
        for j,length in adj.get(i,()):
            nd=value+length
            if nd<=limit and nd<dist[j]:
                dist[j]=nd;owner[j]=owner[i];heapq.heappush(heap,(nd,j))
    return dist,owner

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
    # Physical geodesic distance rather than a fixed number of edge rings:
    # the same anatomical support remains usable on subdivided meshes.
    near=(np.linalg.norm(a-center,axis=1)<radius*1.85)&~fixed
    limit=radius*.72
    dist,owner=geodesic_support(a,graph,seeds,near,limit)
    freedom=(owner>=0)&near;anchor=corr.copy()
    fade=structure.smooth(1-np.minimum(dist,limit)/limit)
    corr[freedom]=anchor[owner[freedom]]*fade[freedom,None]
    for _ in range(10):
        avg=surface_smooth.average(corr,graph)
        sel=freedom&~seeds
        corr[sel]=.80*avg[sel]*np.sqrt(fade[sel])[:,None]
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
    a=np.asarray(base,float);fixed=np.asarray(protect)>1e-8;rejected=[]
    for factor in (1.,.85,.70,.50,.35,.25):
        if factor<minimum:break
        try:x,metrics=make(factor)
        except ValueError as exc:rejected.append((factor,str(exc)));continue
        x=np.asarray(x,np.float32).astype(float)
        if not np.isfinite(x).all() or not np.array_equal(a[fixed],x[fixed]):rejected.append((factor,'fixed/nonfinite'));continue
        if np.max(np.linalg.norm(x-a,axis=1))<=1e-7:rejected.append((factor,'neutral'));continue
        strain=counts(x,reference);pairs=query(x) if not any(strain) else set()
        if not any(strain) and not pairs:
            return x,dict(metrics,factor=factor,max_mm=float(np.max(np.linalg.norm(x-a,axis=1))*1000),rejected=rejected)
        rejected.append((factor,'strain '+str(strain) if any(strain) else 'contacts '+str(len(pairs))))
    print('CK_DETAIL_REJECTED',rejected,flush=True)
    raise ValueError('안전한 변형을 찾지 못했습니다. 입력을 줄이거나 기준점/웨이트를 확인하세요. '+str(rejected[-1] if rejected else ''))


def repair_eye_transition(base,raw,reference,graph,fixed,rim,active,seams):
    """Preserve requested rim positions and correct only the nearby transition."""
    from . import adaptive_engine
    a=np.asarray(base,float);r=np.asarray(raw,float)
    pin=np.asarray(fixed,bool)|~np.asarray(active,bool)
    pin=pin.copy();pin[np.asarray(rim,int)]=True
    if not any(adaptive_engine.distortion_counts(r,reference)):return r,0.
    x,_,_=final_solver.constrained_strain(a,r,reference,graph,pin.astype(float),seams,adaptive_engine.distortion_counts,(a.copy(),0.,False))
    if not np.array_equal(x[pin],r[pin]) or any(adaptive_engine.distortion_counts(x,reference)):return r,0.
    err=float(np.sqrt(np.mean(np.sum((x-r)**2,axis=1))))
    desired=float(np.sqrt(np.mean(np.sum((r-a)**2,axis=1))))
    return (x,err*1000) if err<=desired*.20 else (r,0.)
