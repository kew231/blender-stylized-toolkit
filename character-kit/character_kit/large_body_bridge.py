"""Rest-coordinate transition fields across pelvis/thigh and shoulder/arm.
Fit outer material envelopes, without flattening the crotch or changing the
source connectivity. All output is a candidate for independent auditing.
"""
import numpy as np
from . import large_body_field as field, final_solver

def zones(a,plan):
    h=plan['h'];plane=plan['plane'];z=a[:,2]
    for i,(p,j,q,mask) in enumerate(plan['legs']):
        sign=1. if p[0]>plane else -1.
        t=(z-p[2])/h
        # Outer half of pelvis and upper thigh, away from the crotch seam.
        side=field.quintic((sign*(a[:,0]-plane)-.018*h)/(.045*h))
        support=side*(1-np.clip(plan['arm'],0.,1.))
        u=np.array([sign,0.,0.]);v=np.array([0.,1.,0.])
        yield 'hip_'+str(i),p,t,support,u,v,np.array([0.,0.,1.]),(-.13,.105)
    for i,(p,j,q,mask) in enumerate(plan['arms']):
        axis=j-p;length=np.linalg.norm(axis)
        if length<1e-8:continue
        axis/=length;t=(a-p)@axis/h
        v=np.array([0.,1.,0.]);v-=axis*np.dot(v,axis)
        if np.linalg.norm(v)<1e-8:continue
        v/=np.linalg.norm(v);u=np.cross(axis,v)
        # Exclude the neck and far side of the torso. Root influence fades
        # continuously into the local deltoid and then to zero mid-upper arm.
        sign=1. if p[0]>plane else -1.
        side=field.quintic((sign*(a[:,0]-plane)-.045*h)/(.05*h))
        radial=a-p-(t*h)[:,None]*axis
        close=1-field.quintic((np.linalg.norm(radial,axis=1)-.065*h)/(.055*h))
        support=side*close
        yield 'shoulder_'+str(i),p,t,support,u,v,axis,(-.05,min(.115,.70*length/h))

def prepare(a,plan,edges):
    a=np.asarray(a,float);e=np.asarray(edges,int);out={}
    for name,p,t,w,u,v,axis,bounds in zones(a,plan):
        lo,hi=bounds
        if hi-lo<.07:continue
        # One-sided absolute supports describe the OUTER profile across a
        # branching region, rather than recentering each half-section.
        angles=np.linspace(-np.pi/2,np.pi/2,9) if name.startswith('hip') else np.arange(16)*2*np.pi/16
        axes=np.cos(angles)[:,None]*u+np.sin(angles)[:,None]*v
        eligible=np.min(w[e],axis=1)>.62;ee=e[eligible]
        if not len(ee):continue
        ts=t[ee];cuts=[]
        for c in np.linspace(lo+.012,hi-.012,15):
            cross=(ts.min(axis=1)<=c)&(ts.max(axis=1)>c)
            ids=ee[cross];tt=ts[cross]
            if len(ids)<8:cuts.append(None);continue
            r=(c-tt[:,0])/(tt[:,1]-tt[:,0])
            pts=a[ids[:,0]]*(1-r[:,None])+a[ids[:,1]]*r[:,None]
            vals=np.percentile((pts-p) @ axes.T,98,axis=0)
            cuts.append((ids,r,vals))
        if sum(c is not None for c in cuts)>=9:out[name]=(p,axes,cuts)
    return out

def support(x,b,cut,p,axes):
    ids,t,_=cut
    pts=x[ids[:,0]]*(1-t[:,None])+x[ids[:,1]]*t[:,None]
    proj=(pts-p) @ axes.T;order=np.argsort(proj,axis=0)
    pos=.98*(len(ids)-1);lo=int(pos);hi=min(lo+1,len(ids)-1);f=pos-lo
    d=np.arange(len(axes));l=order[lo,d];r=order[hi,d]
    val=(1-f)*proj[l,d]+f*proj[r,d]
    if b is None:return val,None
    jac=b[ids[:,0]]*(1-t[:,None,None])+b[ids[:,1]]*t[:,None,None]
    return val,np.einsum('di,dip->dp',axes,(1-f)*jac[l]+f*jac[r])

def residuals(x,spec,h,b=None):
    p,axes,cuts=spec;vals=[];rest=[];jac=[]
    for c in cuts:
        if c is None:
            vals.append(np.full(len(axes),np.nan));rest.append(np.full(len(axes),np.nan))
            if b is not None:jac.append(np.zeros((len(axes),b.shape[2])))
            continue
        val,j=support(x,b,c,p,axes);vals.append(val);rest.append(c[2])
        if b is not None:jac.append(j)
    vals=np.asarray(vals);rest=np.asarray(rest);good=np.isfinite(vals).all(axis=1)
    # Preserve half of the original curvature. A natural shoulder or buttock
    # should retain a broad anatomical contour rather than become a cylinder.
    scale=.08*h
    r=[];rows=[]
    for i in range(2,len(cuts)-2):
        if not (good[i-2] and good[i] and good[i+2]):continue
        cur=vals[i]-.5*(vals[i-2]+vals[i+2])
        original=rest[i]-.5*(rest[i-2]+rest[i+2])
        r.extend((cur-.5*original)/scale)
        if b is not None:rows.extend((jac[i]-.5*(jac[i-2]+jac[i+2]))/scale)
    return np.asarray(r),np.asarray(rows),vals[good],np.asarray(jac)[good] if b is not None else None

def metrics(x,specs,h):
    out={}
    for name,s in specs.items():
        r,_,_,_=residuals(x,s,h)
        if len(r):out[name]=dict(p95=float(np.percentile(np.abs(r),95)),worst=float(np.percentile(np.abs(r),99)))
    return out

def basis(a,plan,protect,seams,prefix):
    h=plan['h'];out=None
    for name,p,t,s,u,v,axis,(lo,hi) in zones(a,plan):
        if not name.startswith(prefix):continue
        gate=field.quintic((t-lo)/(.035))*field.quintic((hi-t)/(.035))*s
        centers=np.linspace(lo+.022,hi-.022,5)
        w=np.exp(-.5*((t[:,None]-centers)/.036)**2)
        w/=np.maximum(w.sum(axis=1),1e-15)[:,None];w*=gate[:,None]
        radial=a-p-(t*h)[:,None]*axis
        # Low dimensional longitudinal and angular coefficients, each with
        # compact support. No vertex-specific unconstrained displacement.
        angle=np.arctan2(radial@v,radial@u)
        modes=(np.ones(len(a)),np.cos(angle),np.sin(angle))
        fields=[radial*(w[:,i]*m)[:,None] for m in modes for i in range(5)]
        fields.extend(axis[None,:]*(h*.04*w[:,i])[:,None] for i in range(5))
        block=np.stack(fields,axis=2);out=block if out is None else out+block
    if out is None:return np.empty((len(a),3,0))
    for i in range(out.shape[2]):
        out[:,:,i]=final_solver.share_correction(np.zeros_like(a),out[:,:,i],np.asarray(protect)<=1e-8,seams)
    return out

def lateral_transition(a, seed, plan, hip, leg, protect, seams):
    """Extend a positive hip/leg scale mismatch across the greater trochanter.
    Use a rest-space outer envelope, never diffuse across the inner thighs.
    The old field attains the center shift before attaining radial scale.
    """
    h = plan['h']
    z = (a[:, 2] - plan['levels'][0]) / h
    x = a[:, 0] - plan['plane']
    outside = field.quintic((np.abs(x) / h - .018) / .060)
    # Bell centered below the pelvic crest, compact tails at waist and thigh.
    rise = np.exp(-.5*((z+.052)/.042)**2) * field.quintic((z+.164)/.045)
    fall = 1 - field.quintic((z-.023)/.047)
    active = (np.asarray(protect) <= 1e-8) & (plan['arm'] < .01)
    extra = seed.copy()
    for p, _, _, _ in plan['legs']:
        sign = np.sign(p[0] - plan['plane'])
        arm = .18 * np.maximum(sign * x, 0.)
        extra[:, 0] += sign * arm * max(0., hip - leg) * outside * rise * fall
    return final_solver.share_correction(seed, extra, active, seams)

def optimize(a,seed,plan,protect,seams,specs,prefix):
    selected={k:v for k,v in specs.items() if k.startswith(prefix)}
    if not selected:return seed.copy(),[]
    b=basis(a,plan,protect,seams,prefix);n=b.shape[2]
    if not n:return seed.copy(),[]
    coef=np.zeros(n);h=plan['h']
    means={k:residuals(seed,s,h)[2].mean(axis=0) for k,s in selected.items() if len(residuals(seed,s,h)[0])}
    if not means:return seed.copy(),[]
    for _ in range(4):
        x=seed+np.einsum('ijk,k->ij',b,coef)
        rows=[];rhs=[]
        for k,s in selected.items():
            if k not in means:continue
            r,j,vals,jac=residuals(x,s,h,b)
            if not len(r):continue
            weight=np.sqrt(1+2*np.minimum(np.abs(r)/max(np.median(np.abs(r)),.025),3))/np.sqrt(len(r))
            rows.append(j*weight[:,None]);rhs.append(-r*weight)
            # Keep mean absolute support and prevent a hidden narrowing.
            mw=3/(.08*h*np.sqrt(vals.shape[1]))
            rows.append(jac.mean(axis=0)*mw);rhs.append(-(vals.mean(axis=0)-means[k])*mw)
        if not rows:break
        reg=.05;rows.append(reg*np.eye(n));rhs.append(-reg*coef)
        delta=np.linalg.lstsq(np.concatenate(rows),np.concatenate(rhs),rcond=1e-6)[0]
        coef=np.clip(coef+.7*delta,-.13,.13)
    correction=np.einsum('ijk,k->ij',b,coef)
    # Cap local changes coherently (global coefficient scale, not point clip).
    mx=float(np.max(np.linalg.norm(correction,axis=1)))
    if mx>.012*h:
        scale=.012*h/mx;coef*=scale;correction*=scale
    return final_solver.share_correction(a,seed+correction,np.asarray(protect)<=1e-8,seams),coef.tolist()
