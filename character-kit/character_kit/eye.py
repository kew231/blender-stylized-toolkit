"""Generic multi-anchor socket fitting and eye clearance checks (NumPy only)."""
import numpy as np


def fit_socket(rest, current, mode='RIGID', weights=None, scale_limits=(.5,2.)):
    """Fit a proper similarity transform, relative to rest. EYE preserves gaze;
    EYE_SCALE uses fitted uniform scale without rotating the globe. No shear.
    Translation is fitted at the anchor centroid, not an arbitrary triangle.
    """
    a=np.asarray(rest,dtype=float); b=np.asarray(current,dtype=float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or len(a)<3 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('invalid socket anchors')
    w=np.ones(len(a)) if weights is None else np.asarray(weights,dtype=float)
    if w.shape!=(len(a),) or not np.isfinite(w).all() or np.any(w<0) or w.sum()<=0: raise ValueError('invalid socket weights')
    w=w/w.sum(); ca=w @ a; cb=w @ b; x=a-ca; y=b-cb
    var=np.sum(w*np.sum(x*x,axis=1)); cov=(x*w[:,None]).T @ y
    u,s,vt=np.linalg.svd(cov)
    if var<=1e-24 or s[0]<=1e-24 or s[1]<=s[0]*1e-6: raise ValueError('socket anchors collapsed or collinear')
    sign=np.ones(3); sign[-1]=np.sign(np.linalg.det(vt.T @ u.T)); r=vt.T @ np.diag(sign) @ u.T
    scale=float(np.clip(np.dot(s,sign)/var,*scale_limits)) if mode in ('SCALE','EYE_SCALE') else 1.
    if mode in ('EYE','EYE_SCALE'): r=np.eye(3)
    m=np.eye(4); m[:3,:3]=r*scale; m[:3,3]=cb-m[:3,:3] @ ca
    return m


def sphere_proxy(points):
    """Least squares spherical proxy. Residual is reported, not hidden."""
    p=np.asarray(points,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<4 or not np.isfinite(p).all(): raise ValueError('invalid eye vertices')
    mean=p.mean(axis=0); q=p-mean
    a=np.column_stack((2*q,np.ones(len(q))))
    sol,_,rank,_=np.linalg.lstsq(a,np.sum(q*q,axis=1),rcond=None)
    if rank<4: raise ValueError('eye is not a 3D sphere-like mesh')
    center=sol[:3]+mean; distances=np.linalg.norm(p-center,axis=1); radius=float(np.median(distances))
    if radius<=1e-12: raise ValueError('invalid eye radius')
    return center,radius,float(np.sqrt(np.mean((distances-radius)**2))/radius)


def clearance(lid,eye_vertices,tolerance=.03):
    """Relative spherical proxy clearance; negative means inside proxy, not
    necessarily true mesh collision. Use designated eyelid rim vertices only."""
    center,radius,residual=sphere_proxy(eye_vertices); p=np.asarray(lid,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)==0 or not np.isfinite(p).all(): raise ValueError('invalid lid samples')
    gap=np.linalg.norm(p-center,axis=1)/radius-1
    return {'radius':radius,'sphere_residual':residual,'min_gap':float(gap.min()),'max_gap':float(gap.max()),'inside':int(np.sum(gap<-tolerance)),'outside':int(np.sum(gap>tolerance)),'count':len(p)}

def transform_points(points,matrix):
    p=np.asarray(points,float);m=np.asarray(matrix,float)
    return p @ m[:3,:3].T+m[:3,3]

def rim_reference(base,eye_points,indices,surface=None):
    a=np.asarray(base,float);ids=np.asarray(indices,np.intp)
    if ids.ndim!=1 or not 6<=len(ids)<=256 or len(np.unique(ids))!=len(ids) or np.min(ids)<0 or np.max(ids)>=len(a):raise ValueError('select 6–256 unique eyelid rim vertices')
    center,radius,res=sphere_proxy(eye_points)
    if res>.12:raise ValueError('eye sphere proxy residual exceeds 12%')
    d=a[ids]-center;length=np.linalg.norm(d,axis=1)
    if np.any(length<radius*.15):raise ValueError('rim too close to center')
    target=radius if surface is None else surface(d/length[:,None])
    gap=(length-target)/radius
    if np.max(np.abs(gap))>.30:raise ValueError('selected rim too far from the eye proxy (30% radius)')
    return ids,gap

def correct_rim(base,raw,rest_eye,current_eye,indices,graph,protect,locked,seams,valid=lambda x:True,rest_surface=None,current_surface=None):
    """Bounded radial gap preservation for explicitly confirmed rim vertices.
    Not an eyelid anatomical detector or a true surface collision solver.
    Existing gap is preserved, including intentional overlap. Socket anchors
    and manually protected vertices never move. Neighbors only receive a
    tapered correction; the global result is verified by the caller.
    """
    from . import surface_smooth,final_solver
    a=np.asarray(base,float);r=np.asarray(raw,float)
    ids,gap=rim_reference(a,rest_eye,indices,rest_surface)
    center,radius,res=sphere_proxy(current_eye)
    if res>.12:raise ValueError('deformed eye is not sufficiently sphere-like')
    fixed=(np.asarray(protect)>1e-8)|np.asarray(locked,bool)
    d=r[ids]-center;length=np.linalg.norm(d,axis=1)
    if np.any(length<radius*.15):raise ValueError('eyelid collapsed toward eye center')
    def desired_for(d,length):
        return radius*(1+gap) if current_surface is None else current_surface(d/length[:,None])+gap*radius
    desired=desired_for(d,length)
    def error(x):
        dx=x[ids]-center;ln=np.linalg.norm(dx,axis=1)
        if np.any(ln<radius*.15):return float('inf')
        return float(np.sqrt(np.mean((ln-desired_for(dx,ln))**2)))
    before=error(r)
    if before<radius*1e-6:return r,False,before,before
    correction=np.zeros_like(r);free_ids=ids[~fixed[ids]]
    if not len(free_ids):return r,False,before,before
    delta=np.clip(desired-length,-radius*.18,radius*.18)
    correction[ids]=d/length[:,None]*delta[:,None]
    correction[fixed]=0
    rim=np.zeros(len(r),bool);rim[ids]=True
    active=np.zeros(len(r),bool);active[free_ids]=True
    region=final_solver.grow(active,graph,2)
    near=np.linalg.norm(r-center,axis=1)<=radius*1.65
    freedom=region&near&~fixed
    anchor=correction.copy()
    for _ in range(3):
        avg=surface_smooth.average(correction,graph)
        change=freedom&~rim
        correction[change]=.55*avg[change]
        correction[rim]=anchor[rim];correction[~freedom]=0
    best=r;best_err=before
    for factor in (1.,.5,.25,.125):
        x=final_solver.share_correction(r,r+factor*correction,freedom,seams)
        err=error(x)
        if err<best_err-radius*1e-7 and valid(x):best=x;best_err=err;break
    return best,best is not r,before,best_err
