"""Optional stand-alone pose key. Not a skinning modifier or an armature fix.
Transport each section along an integrated tangent rather than rotating each
vertex around the very same pivot (which reverses the inside of thick bends).
"""
import numpy as np
from . import final_solver, adaptive_engine


def transport(a, x, plan, angle, front, fixed, seams, region='BOTH', width=.74, gain=0.):
    if not (0 < angle <= 120 and front in (-1, 1) and region in ('BOTH', 'KNEE', 'ELBOW')):
        raise ValueError('invalid hinge parameters')
    out=x.copy(); rot=np.zeros_like(x); theta=np.deg2rad(angle)
    for group, label in [('legs','KNEE'),('arms','ELBOW')]:
        if region not in ('BOTH',label):continue
        for start,j,end,mask in plan[group]:
            d=end-j; length=np.linalg.norm(d)
            up=np.linalg.norm(j-start)
            if not np.isfinite(up+length) or min(up,length)<1e-7 or (j-start)@d<.82*up*length:
                raise ValueError('직립 T/A자 관절 방향을 확인하세요.')
            d=d/length
            axis=np.cross(d,[0,front if label=='ELBOW' else -front,0])
            if np.linalg.norm(axis)<1e-7:raise ValueError('관절과 전방 축이 평행합니다.')
            axis/=np.linalg.norm(axis)
            normal=np.cross(axis,d)
            t=(a-j)@d; support=mask>.75
            near=support & (np.abs(t)<.07*length)
            if near.sum()<8:raise ValueError('관절 단면 정점 부족')
            pivot=j+(x[near]-a[near]).mean(0)
            # Estimate actual local segment lengths after a body morph.
            offset=(x-pivot)@d
            scales=[]
            for sign,size in [(-1,up),(1,length)]:
                ids=support & (t*sign>.36*size) & (t*sign<.76*size)
                if ids.sum()<6:raise ValueError('관절 길이 측정 실패')
                scales.append(size*np.median(offset[ids]/t[ids]))
            half=width*min(scales)
            if not np.isfinite(half) or half<=1e-7:raise ValueError('invalid bend width')
            radius=2*half/theta
            ids=np.flatnonzero((mask>0)&(offset>-half))
            u=offset[ids]; phi=theta*np.clip((u+half)/(2*half),0,1)
            c=np.cos(phi);s=np.sin(phi);tail=np.maximum(0.,u-half)
            along=-half+radius*s+tail*c
            across=radius*(1-c)+tail*s
            # Integrate a smooth extra speed concentrated near the inside
            # of the bend. It vanishes at both boundaries; the final
            # tangent (requested angle) and rigid tail are unchanged.
            if gain:
                k=2*np.pi/theta
                plus,minus=(1+k)*phi,(1-k)*phi
                along+=gain*radius*(s+.5*(np.sin(plus)/(1+k)+np.sin(minus)/(1-k)))
                across+=gain*radius*(1-c+.5*((1-np.cos(plus))/(1+k)+(1-np.cos(minus))/(1-k)))
            radial=(x[ids]-pivot)@normal
            motion=(along-u-radial*s)[:,None]*d+(across+radial*(c-1))[:,None]*normal
            out[ids]+=mask[ids,None]*motion
            rot[ids]+=axis*(mask[ids]*phi)[:,None]
    return final_solver.share_correction(x,out,~np.asarray(fixed,bool),seams),rot


def validate(a,x,y,rot,fixed,ref,full,corrective=None):
    """Check actual stored float32 key, from Basis and from the chosen shape."""
    if not np.isfinite(y).all() or not np.array_equal(y[fixed],a[fixed]):return 'protected'
    if np.array_equal(x,y):return 'empty'
    t=ref[2]; r=rot[t].mean(axis=1); theta=np.linalg.norm(r,axis=1)[:,None]
    axis=r/np.maximum(theta,1e-15)
    def normals(z):
        p=z[t];return np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    n=normals(x);c=np.cos(theta)
    expected=c*n+np.sin(theta)*np.cross(axis,n)+(1-c)*axis*np.sum(axis*n,axis=1)[:,None]
    if np.any((normals(y)*expected).sum(1)<=0):return 'fold'
    shaped=adaptive_engine.distortion_reference(x,ref[0],t)
    if any(adaptive_engine.distortion_counts(y,shaped)):return 'pose strain'
    samples=(1.,.5,.25,.75,.125,.375,.625,.875)
    if corrective is not None:
        if not np.isfinite(corrective).all() or not np.array_equal(corrective[fixed],a[fixed]):
            return 'protected corrective'
        samples+=tuple(i/16 for i in range(1,16,2))
        base_n=normals(a)
    for u in samples:
        z=(a+(y-a)*u).astype(np.float32).astype(float)
        if corrective is not None:
            z=(a+(y-a)*u+(corrective-a)*(4*u*(1-u))).astype(np.float32).astype(float)
            if not np.isfinite(z).all() or not np.array_equal(z[fixed],a[fixed]):return 'protected path'
            m=(1-u)*base_n+u*n
            c=np.cos(theta*u)
            target=c*m+np.sin(theta*u)*np.cross(axis,m)+(1-c)*axis*np.sum(axis*m,axis=1)[:,None]
            if np.any((normals(z)*target).sum(1)<=0):return 'path fold '+str(u)
        if any(adaptive_engine.distortion_counts(z,ref)):return 'basis strain '+str(u)
        if full(z):return 'BVH '+str(u)
    return None


class BendRejected(ValueError):
    """All admissible widths failed geometric validation."""


def solve(a,x,plan,angle,front,protect,seams,reference,full,region='BOTH'):
    fixed=np.asarray(protect)>1e-8
    # Start with a localized anatomical bend. Wider supports are only
    # fallbacks for an unusually thick or longitudinally compressed limb.
    # Keep the exact requested distal rotation in every candidate.
    reasons=[]
    for width in (.40,.52,.64,.74,.82):
        y,rot=transport(a,x,plan,angle,front,fixed,seams,region,width)
        y=y.astype(np.float32).astype(float)
        why=validate(a,x,y,rot,fixed,reference,full)
        if not why:return y,rot
        reasons.append(why)
    raise BendRejected('굽힘 검증 실패: '+', '.join(dict.fromkeys(reasons)))


def solve_path(a,x,plan,angle,front,protect,seams,reference,full,region='BOTH',allow_corrective=False):
    """Return standalone key, rotation vectors and an optional driven delta key.
    Never replace a successful single-key solution or relax its limits.
    """
    try:
        y,rot=solve(a,x,plan,angle,front,protect,seams,reference,full,region)
        return y,rot,None
    except BendRejected:
        if not allow_corrective or angle<=90:
            raise
    fixed=np.asarray(protect)>1e-8
    reasons=[]
    for width,gain in ((.74,0.),(.82,0.),(.82,.06),(.82,.10),(.82,.12)):
        y,rot=transport(a,x,plan,angle,front,fixed,seams,region,width,gain)
        y=y.astype(np.float32).astype(float)
        mid,_=transport(a,(a+x)*.5,plan,angle*.5,front,fixed,seams,region,width,gain*.5)
        # Blender's relative keys both reference Basis. The second key stores
        # only the residual from linear interpolation, with weight 4v(1-v).
        aux=(a+(mid-(a+y)*.5)).astype(np.float32).astype(float)
        why=validate(a,x,y,rot,fixed,reference,full,aux)
        if why is None:return y,rot,aux
        reasons.append(why)
    raise BendRejected('보정 경로 검증 실패: '+', '.join(dict.fromkeys(reasons)))
