"""Opt-in two-stage morph engine: primary structure then surface residuals.
No persistent weight edits. Residual inputs use body-local axes and transported pivots.
"""
import numpy as np
from . import core, detail_link

def residual_eligible(v):
    # Editing a generated handle's transform kind must not disable the residual layer.
    # Do not broaden detail_link.eligible: pruning/manual editing policies stay conservative.
    return bool(v.get('detail_key') and v.get('detail_anchors') and not v.get('parent')
                and v.get('kind') in {'SURFACE','FREE','SCALE','ROTATION','VOLUME','JOINT'})

def transport_current(rest,current,offset):
    """Conjugate the residual transform by translation to the deformed pivot.
    Keep input axes body-local, matching the displayed gizmo. A pure translation
    is exactly unchanged; rotation/scale center follows the primary surface.
    """
    r=np.asarray(rest,float);m=np.asarray(current,float);off=np.asarray(offset,float)
    if np.array_equal(r[:3,:3],m[:3,:3]) or not np.any(off):return m
    linear=m[:3,:3]@np.linalg.inv(r[:3,:3])
    out=m.copy();out[:3,3]+=(np.eye(3)-linear)@off
    return out

def split_controls(controls):
    parents={v.get('parent') for v in controls.values()}
    secondary={k for k,v in controls.items() if residual_eligible(v)
               and k not in parents and any(i in controls and not controls[i].get('detail_key')
                                            for i in v['detail_anchors'])}
    return {k:v for k,v in controls.items() if k not in secondary}, {k:v for k,v in controls.items() if k in secondary}

def protected_weights(controls,weights,secondary,base,plane):
    """Only auto contour details get soft eye/lip guards; manual masks untouched."""
    guard_regions={'EYE_IN','EYE_OUT','EYE_UP','EYE_LOW','ORBIT','MOUTH_CENTER','MOUTH','LIP_UP','LIP_LOW'}
    guard=np.zeros(len(base),float)
    for k,v in controls.items():
        if v.get('region') in guard_regions and v.get('enabled',True):
            np.maximum(guard,weights[k],out=guard)
    out={}
    for k,v in secondary.items():
        w=weights[k]
        if v.get('detail_group')=='FACE' and v.get('weight_source')=='AUTO':
            # Smooth attenuation, never introduce new support or affect other side.
            out[k]=np.asarray(w*(1-.80*guard*guard*(3-2*guard)),dtype=w.dtype)
        else:out[k]=w
    return out

def bind(base,triangles,point,weights,incident=None):
    """Select a nearby supported triangle and store its affine coordinates.
    Offset perpendicular to the rest triangle is preserved along its normal.
    """
    a=np.asarray(base,float);p=np.asarray(point,float)
    seed=detail_link.sample_index(a,p,weights)
    if seed is None:return None
    t=np.asarray(triangles,int).reshape(-1,3)
    ids=np.flatnonzero(np.any(t==seed,axis=1)) if incident is None else incident[seed]
    best=None
    for i in ids:
        ix=t[i];q=a[ix];u=q[1]-q[0];v=q[2]-q[0];n=np.cross(u,v);area=np.linalg.norm(n)
        if area<=1e-14:continue
        n/=area
        basis=np.column_stack((u,v,n))
        try:coef=np.linalg.solve(basis,p-q[0])
        except np.linalg.LinAlgError:continue
        bary=np.array([1-coef[0]-coef[1],coef[0],coef[1]])
        # Avoid unstable extrapolation on thin triangles.
        if np.max(np.abs(bary))>2.:continue
        score=np.sum(np.maximum(-bary,0)**2)+.01*np.linalg.norm(coef[:2])**2
        if best is None or score<best[0]:best=(score,ix.copy(),coef)
    return (seed,None,None,p.copy()) if best is None else (seed,best[1],best[2],p.copy())

def follow(base,primary,binding):
    seed,ix,coef,p=binding
    if ix is None:return primary[seed]-base[seed]
    q=primary[ix];u=q[1]-q[0];v=q[2]-q[0];n=np.cross(u,v);length=np.linalg.norm(n)
    if length<=1e-14:return primary[seed]-base[seed]
    return q[0]+u*coef[0]+v*coef[1]+n/length*coef[2]-p

def prepare(base,triangles,controls,weights,protect,plane):
    primary,secondary=split_controls(controls)
    if not secondary:return None
    sw=protected_weights(controls,weights,secondary,base,plane)
    tri=np.asarray(triangles,int).reshape(-1,3)
    incident=[[] for _ in base]
    for i,row in enumerate(tri):
        for j in row:incident[j].append(i)
    bindings={}
    for k,v in secondary.items():
        b=bind(base,tri,np.asarray(v['rest'])[:3,3],sw[k],incident)
        if b is not None:bindings[k]=b
    return {'primary':primary,'secondary':secondary,'weights':sw,
            'main':core.prepare_deform(base,primary,weights,protect),
            'residual':core.prepare_deform(base,secondary,sw,protect),
            'bindings':bindings}

def preset_controls(saved,controls):
    """Older presets may omit only generated, unedited surface details."""
    missing=set(controls)-set(saved)
    if any(not detail_link.eligible(controls[k]) or controls[k].get('weight_source')!='AUTO' for k in missing):
        raise ValueError('프리셋과 기본/수동 조작점 구성이 다릅니다.')
    return {k:saved[k] if k in saved else v['rest'] for k,v in controls.items()}

def area_guard(primary,raw,refined,triangles,influence):
    """Conservative surface-area proxy (not an enclosed-volume solver).
    Never accept a regularization that worsens either P95 or maximum
    local log-area distortion compared with the unregularized residual.
    """
    t=np.asarray(triangles,int).reshape(-1,3)
    t=t[np.any(np.asarray(influence)[t]>1e-8,axis=1)]
    if not len(t) or np.array_equal(raw,refined):return refined
    def area(a):
        q=a[t];return np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
    ref=area(primary);valid=ref>1e-16
    if not np.any(valid):return refined
    def metric(a):
        q=np.abs(np.log(np.maximum(area(a)[valid]/ref[valid],1e-12)))
        return float(np.percentile(q,95)),float(q.max())
    a=metric(raw);b=metric(refined)
    return refined if b[0]<=a[0]+1e-10 and b[1]<=a[1]+1e-10 else raw

def curvature_scores(base,graph):
    """Dimensionless local bending proxy. Used only to rank existing valid
    anatomical proposals; never discovers an anatomical landmark."""
    a=np.asarray(base,float);out=np.zeros(len(a))
    for i,row in enumerate(graph):
        ns=[(j,l) for j,l in row if l>1e-12]
        if len(ns)<3:continue
        ids=np.array([j for j,_ in ns],int);delta=a[ids]-a[i]
        length=np.linalg.norm(delta,axis=1);good=length>1e-12
        if np.count_nonzero(good)<3:continue
        # Plane-fit normal variation; insensitive to tangent edge imbalance.
        q=delta[good]/length[good,None]
        eig=np.linalg.eigvalsh(q.T@q/len(q))
        out[i]=float(np.clip(eig[0]*3,0,1))
    return out

def distortion_reference(base,edges,triangles):
    a=np.asarray(base,float);e=np.asarray(edges,int).reshape(-1,2);t=np.asarray(triangles,int).reshape(-1,3)
    diag=max(float(np.linalg.norm(np.ptp(a,axis=0))),1e-12)
    lens=np.linalg.norm(a[e[:,1]]-a[e[:,0]],axis=1)
    q=a[t];areas=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
    good=lens>diag*1e-6;goodt=areas>diag*diag*1e-10
    return e[good],lens[good],t[goodt],areas[goodt]

def distortion_counts(result,reference):
    e,l,t,ar=reference;a=np.asarray(result,float)
    ratio=np.linalg.norm(a[e[:,1]]-a[e[:,0]],axis=1)/l
    q=a[t];area=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)/ar
    return int(np.count_nonzero((ratio<.35)|(ratio>2.))),int(np.count_nonzero((area<.25)|(area>4.)))

def limit_distortion(base,result,reference):
    """Bound severe local strain with a global displacement line search.
    Conservative: can reduce intended movement; does not detect intersections.
    Identical input and already-safe deformations are returned unchanged."""
    if not np.isfinite(result).all():raise ValueError('nonfinite deformation')
    if not any(distortion_counts(result,reference)):return result,1.
    delta=result-base
    # Find a safe sampled point, then refine within the verified interval.
    hi=1.;lo=0.;best=np.asarray(base).copy()
    for _ in range(8):
        trial=hi*.5;candidate=base+trial*delta
        if not any(distortion_counts(candidate,reference)):
            lo=trial;best=candidate;break
        hi=trial
    for _ in range(8):
        mid=(lo+hi)*.5;candidate=base+mid*delta
        if any(distortion_counts(candidate,reference)):hi=mid
        else:lo=mid;best=candidate
    return best,float(lo)

def active_reference(reference,active):
    e,l,t,ar=reference
    use=np.any(active[e],axis=1);ut=np.any(active[t],axis=1)
    return e[use],l[use],t[ut],ar[ut]

def repair_distortion(base,result,reference,smooth_graph,protect,seam_batches,tolerance):
    """Try localized displacement regularization before a global safe limit.
    Only originally moving, unprotected vertices may change. Never accept a
    candidate worse than the legacy global limit in squared target error.
    The edge/area checks are necessary, not sufficient for collision safety.
    Returns (coords, global multiplier, local correction flag).
    """
    from . import surface_smooth
    a=np.asarray(base,float);raw=np.asarray(result,float)
    if not np.isfinite(raw).all():raise ValueError('nonfinite deformation')
    delta=raw-a;active=np.any(delta!=0.,axis=1)
    ref=active_reference(reference,active)
    if not any(distortion_counts(raw,ref)):return raw,1.,False
    fallback,factor=limit_distortion(a,raw,ref)
    best=fallback;best_factor=factor;local=False
    best_error=float(np.sum((fallback-raw)**2))
    e,l,t,ar=ref
    ratio=np.linalg.norm(raw[e[:,1]]-raw[e[:,0]],axis=1)/l
    v=raw[t];area=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)/ar
    bad=np.zeros(len(a),bool)
    bad[e[(ratio<.35)|(ratio>2.)].ravel()]=True
    bad[t[(area<.25)|(area>4.)].ravel()]=True
    src,neighbor,_,_=smooth_graph
    # Include a small two-ring transition zone, not the whole face.
    zone=bad.copy()
    for _ in range(2):zone[src[zone[neighbor]]]=True
    # Do not change existing painted protection, stationary vertices or
    # mismatched seam pairs. For coherent seams the correction is shared.
    freedom=zone&active&(np.asarray(protect)<=1e-8)
    if not freedom.any():return best,best_factor,local
    cur=delta.copy()
    for step in range(6):
        avg=surface_smooth.average(cur,smooth_graph)
        cur[freedom]+=.48*(.90*avg[freedom]+.10*delta[freedom]-cur[freedom])
        if step%2==0:continue
        candidate=a+cur
        # Share only the correction, preserving the original seam displacement
        # difference. If a group is partially protected/stationary, freeze it.
        correction=candidate-raw
        correction[~freedom]=0
        for ids in seam_batches:
            permitted=np.all(freedom[ids],axis=1)
            correction[ids[~permitted]]=0.
            selected=ids[permitted]
            if len(selected):correction[selected]=correction[selected].mean(axis=1)[:,None,:]
        candidate=raw+correction
        limited,f=limit_distortion(a,candidate,ref)
        err=float(np.sum((limited-raw)**2))
        if err<best_error-1e-18 and not any(distortion_counts(limited,ref)):
            best=limited;best_factor=f;best_error=err;local=True
            if f==1.:break
    return best,best_factor,local
