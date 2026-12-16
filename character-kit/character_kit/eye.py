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
