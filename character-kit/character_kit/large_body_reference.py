# Compatibility reference: exact second-iteration field from 8cd359f; optional bounded contact search.
"""Coordinated large upright humanoid body morph, independent of skeletal rig.
All fields evaluated in the original reference coordinates, never cumulatively.
"""
import numpy as np
from . import structure, proportion, detail_shapes, final_solver, adaptive_engine

# Fractional changes (not percentages).
LIMITS=np.array([.50,.50,.50,.50,.50,.50,.50,.40,.40,.40,.40,.40,.40])
NAMES=('shoulder','chest','waist','hip','depth','arm_radius','leg_radius','upper_arm','forearm','thigh','calf','torso','neck')
def profile(z,knots,values):
    z=np.asarray(z,float);k=np.asarray(knots,float);v=np.asarray(values,float)
    if len(k)!=len(v) or np.any(np.diff(k)<=0):raise ValueError('invalid section order')
    out=np.full(z.shape,v[0],float);out[z>=k[-1]]=v[-1]
    for i in range(len(k)-1):
        sel=(z>=k[i])&(z<k[i+1]);out[sel]=v[i]+(v[i+1]-v[i])*structure.smooth((z[sel]-k[i])/(k[i+1]-k[i]))
    return out

def axial(z,knots,scales):
    """Monotone continuous axial warp at scales >= .6.
    Positive Hermite slopes preserve exact joint heights and ease strain.
    """
    k=np.asarray(knots,float);s=np.asarray(scales,float)
    if np.any(np.diff(k)<=0) or np.any((s<.6-1e-9)|(s>1.4+1e-9)):raise ValueError('invalid length')
    z=np.asarray(z,float)
    # Shape-preserving cubic interpolation of the absolute coordinate,
    # with a shared positive slope at each anatomical joint.
    dst=k[0]+np.r_[0.,np.cumsum(np.diff(k)*s)]
    slope=np.r_[1.,2*s[:-1]*s[1:]/(s[:-1]+s[1:]),1.]
    out=np.zeros_like(z);out[z>=k[-1]]=dst[-1]-k[-1]
    for i in range(len(s)):
        mask=(z>=k[i])&(z<k[i+1]);h=k[i+1]-k[i];t=(z[mask]-k[i])/h
        y=(2*t**3-3*t*t+1)*dst[i]+(t**3-2*t*t+t)*h*slope[i]+(-2*t**3+3*t*t)*dst[i+1]+(t**3-t*t)*h*slope[i+1]
        out[mask]=y-z[mask]
    return out

def prepare(base,controls,plane,weights,graph):
    from . import body_chain
    a=np.asarray(base,float);h=float(np.ptp(a[:,2]))
    k,sh=proportion.landmarks(a,controls,plane)
    _,waist=detail_shapes.anchor(controls,'WAIST',plane)
    chest=waist[2]+.62*(sh-waist[2])
    if not k[2]<waist[2]<chest<sh<k[3]:raise ValueError('confirm torso section order')
    arm=np.zeros(len(a));arms=[];legs=[]
    for side in (-1,1):
        si,s=detail_shapes.anchor(controls,'SHOULDER',plane,side)
        ei,e=detail_shapes.anchor(controls,'ELBOW',plane,side)
        wi,w=detail_shapes.anchor(controls,'WRIST',plane,side)
        if any(controls[i].get('weight_method')!='ARM_CHAIN' for i in (si,ei,wi)):raise ValueError('confirm ARM_CHAIN')
        mask=np.clip(weights[si],0,1)*(side*(a[:,0]-plane)>0)
        _,kn=detail_shapes.anchor(controls,'KNEE',plane,side)
        _,an=detail_shapes.anchor(controls,'ANKLE',plane,side)
        leg=body_chain.leg_component(a,graph,body_chain.detect(a,plane),side)
        if leg is None:raise ValueError('confirm separated leg chain')
        # Exclusive anatomical ownership for compound body fields. This is
        # a local working mask, not a modification to stored artist weights.
        exclusion,_=body_chain.arm_exclusion(a,graph,body_chain.detect(a,plane),side,s,[e,w],leg)
        mask=np.minimum(mask,exclusion)
        np.maximum(arm,mask,out=arm);arms.append((s,e,w,mask))
        z=k[2]-.045*h;band=leg&(np.abs(a[:,2]-z)<.025*h)
        if band.sum()<8:raise ValueError('insufficient thigh section')
        hip=np.median(a[band],axis=0);hip[2]=z
        legs.append((hip,kn,an,leg.astype(float)))
    # Robust depth midpoints from torso only.
    levels=np.array([k[2],waist[2],chest,sh,k[3]])
    cy=[]
    for z in levels:
        ids=(np.abs(a[:,2]-z)<h*.025)&(np.abs(a[:,0]-plane)<h*.14)&(arm<.35)
        if ids.sum()<6:raise ValueError('torso sampling insufficient')
        cy.append(.5*(np.percentile(a[ids,1],5)+np.percentile(a[ids,1],95)))
    # Narrowing hips should not translate both entire legs into each other.
    # Measure a conservative inner clearance below the crotch. Use the lower
    # percentile of positive inner distances, not a single stray vertex.
    margins=[]
    for p,q,r,mask in legs:
        side=np.sign(p[0]-plane);inner=side*(a[:,0]-plane)
        ids=(mask>0)&(a[:,2]<p[2]-.035*h)&(a[:,2]>r[2]+.035*h)&(inner>0)
        margins.append(float(np.percentile(inner[ids],3)) if ids.sum()>8 else 0.)
    return dict(k=k,sh=sh,levels=levels,cy=np.array(cy),arms=arms,legs=legs,arm=arm,h=h,plane=plane,margins=margins)

def arm_delta(a,s,e,w,upper,fore,radius):
    # Distributed segment extension; distal hand translates rigidly.
    u=e-s;v=w-e;l=np.linalg.norm(u);m=np.linalg.norm(v)
    if min(l,m)<1e-8:raise ValueError('invalid arm segments')
    ua=u/l;va=v/m
    t=(a-s)@ua/l;q=(a-e)@va/m
    first=structure.smooth(t);second=structure.smooth(q)
    # prevent the other segment's extended projection from affecting the root
    second*=structure.smooth(t/.8)
    d=upper*first[:,None]*u+fore*second[:,None]*v
    r1=a-(s+t[:,None]*u);r2=a-(e+q[:,None]*v)
    f1=structure.smooth(t/.25)*(1-structure.smooth((t-.75)/.25))
    f2=structure.smooth(q/.25)*(1-structure.smooth((q-.75)/.25))
    blend=np.minimum(f1+f2,1.)
    radial=(r1*f1[:,None]+r2*f2[:,None])/np.maximum((f1+f2)[:,None],1.)
    return d+radius*radial

def deform(base,plan,values,protect,seams):
    a=np.asarray(base,float);v=np.asarray(values,float)
    if v.shape!=LIMITS.shape or not np.isfinite(v).all() or np.any(np.abs(v)>LIMITS+1e-9):raise ValueError('invalid large body values')
    shoulder,chest,waist,hip,depth,ar,lr,upper,fore,thigh,calf,torso,neck=v
    k=plan['k'];sh=plan['sh'];h=plan['h'];plane=plan['plane'];levels=plan['levels'];z=a[:,2]
    arm=plan['arm'];out=a.copy()
    # Neck/head transition separate from torso. Head above neck translates.
    nk=k[-1]+.045*h
    zz=np.r_[k,nk];sc=np.array([1+calf,1+thigh,1+torso,1+neck])
    dz=axial(z,zz,sc)
    widths=profile(z,np.r_[k[2]-.08*h,levels,nk],[0,hip,waist,chest,shoulder,0,0])
    depths=profile(z,np.r_[k[2]-.08*h,levels,nk],[0,depth,depth,depth,depth*.6,0,0])
    center=np.interp(z,levels,plan['cy'])
    body=np.column_stack(((a[:,0]-plane)*widths,(a[:,1]-center)*depths,dz))
    # Lower leg centers move together with pelvis instead of squeezing the
    # entire leg surface toward the center plane. Feet remain rigid.
    for leg_index,(p,q,r,mask) in enumerate(plan['legs']):
        gate=(1-structure.smooth((z-p[2])/(k[2]-p[2])))*mask*(1-arm)
        shift=(p[0]-plane)*hip
        if hip<0:shift=np.sign(shift)*min(abs(shift),max(0.,plan['margins'][leg_index]*.55))
        dd=np.zeros_like(a);dd[:,0]=shift
        for start,end in ((p,q),(q,r)):
            radial,_=detail_shapes.segment(a,start,end,np.ones(len(a)),float(np.clip(lr,-.3,.3)))
            # Segment helper has a 30% UI cap; this coordinated field safely
            # supports a larger radius using its normalized radial response.
            if abs(lr)>.3:radial*=abs(lr)/.3
            dd+=radial
        dd[:,2]+=dz
        body=body*(1-gate[:,None])+dd*gate[:,None]
    # Shoulder carries its whole arm; arm displacement blends into torso.
    d=body*(1-arm[:,None])
    for s,e,w,mask in plan['arms']:
        sy=float(np.interp(s[2],levels,plan['cy']))
        shift=np.array([(s[0]-plane)*shoulder,(s[1]-sy)*depth*.6,axial(np.array([s[2]]),zz,sc)[0]])
        d+=(shift+arm_delta(a,s,e,w,upper,fore,ar))*mask[:,None]
    return final_solver.share_correction(a,a+d,np.asarray(protect)<=1e-8,seams)

def solve(base,plan,values,protect,seams,reference,graph,query,triangles,max_repair_queries=None):
    a=np.asarray(base,float);fixed=np.asarray(protect)>1e-8
    values=np.asarray(values,float)
    raw=deform(a,plan,values,protect,seams);desired=float(np.sqrt(np.mean(np.sum((raw-a)**2,axis=1))))
    if desired<1e-8:raise ValueError('neutral request')
    rejected=[]
    active=np.abs(values)>1e-8
    def valid(x):
        return np.isfinite(x).all() and np.array_equal(x[fixed],a[fixed]) and not any(adaptive_engine.distortion_counts(x,reference))
    def repair(y):
        z=y
        strain=adaptive_engine.distortion_counts(z,reference)
        if any(strain):
            z,_,_=final_solver.constrained_strain(a,z,reference,graph,protect,seams,adaptive_engine.distortion_counts,(a.copy(),0.,False))
        if not valid(z):return None
        pairs=query(z)
        if pairs and len(pairs)<=12:
            z,left=final_solver.coherent_contact_repair(a,z,triangles,pairs,query,graph,protect,seams,valid,limit=plan['h']*.008,max_queries=max_repair_queries)
        return z if valid(z) and not query(z) else None
    def attempt(factors):
        r=deform(a,plan,values*factors,protect,seams);x=r.copy()
        request=float(np.sqrt(np.mean(np.sum((r-a)**2,axis=1))))
        if request<1e-8:return None
        samples=(.25,.5,.75,1.)
        # Fit an endpoint correction against sampled interpolation failures.
        # Each correction is itself bounded and checked against all samples.
        for _ in range(3):
            x=x.astype(np.float32).astype(float)
            bad=[]
            for u in samples:
                y=a+(x-a)*u
                st=adaptive_engine.distortion_counts(y,reference);pairs=query(y)
                if any(st) or pairs:bad.append((u,st,len(pairs)))
            if not bad:
                error=float(np.sqrt(np.mean(np.sum((x-r)**2,axis=1))))
                if error<=request*.12 and valid(x):
                    return x,dict(factor=float(np.min(factors[active])),mean_factor=float(np.mean(factors[active])),channel_factors={k:float(f) for k,f in zip(NAMES,factors)},target_error_mm=error*1000,requested_rms_mm=desired*1000,max_mm=float(np.max(np.linalg.norm(x-a,axis=1))*1000),height_mm=float(np.ptp(x[:,2])*1000))
                break
            u,_,_=bad[-1];y=a+(x-a)*u
            z=repair(y)
            if z is None:break
            candidate=x+(z-y)/u
            err=float(np.sqrt(np.mean(np.sum((candidate-r)**2,axis=1))))
            if err>request*.12 or np.array_equal(candidate,x):break
            x=candidate
        rejected.append({'min':float(np.min(factors[active])),'mean':float(np.mean(factors[active])),'bad':bad})
        return None
    best=None
    full=np.ones(len(values));result=attempt(full)
    if result:return result[0],dict(result[1],rejected=rejected)
    # Instead of cutting the whole shape, retain non-problematic dimensions.
    # Test independent families, then keep the highest verified mean request.
    groups=[np.array([0,1,2,3,4]),np.array([5,6]),np.array([7,8]),np.array([9,10,11,12])]
    for f in (.75,.5,.35):
        for group in groups:
            trial=full.copy();trial[group]=f
            result=attempt(trial)
            if result and (best is None or result[1]['mean_factor']>best[1]['mean_factor']):best=result
        if best is not None:break
    if best is None:
        for f in (.9,.8,.7,.6,.5,.35,.25):
            result=attempt(np.full(len(values),f))
            if result:
                best=result;break
    if best is None:raise ValueError('large morph safety limits: '+str(rejected[-1] if rejected else ''))
    # Restore one family at a time; retain only verified improvements.
    factors=np.array([best[1]['channel_factors'][k] for k in NAMES])
    for group in groups:
        if not np.any(active[group]):continue
        for step in (1.,.5):
            trial=factors.copy();trial[group]+=step*(1-trial[group])
            if np.allclose(trial,factors):continue
            result=attempt(trial)
            if result and result[1]['mean_factor']>best[1]['mean_factor']+1e-8:
                best=result;factors=trial;break
    return best[0],dict(best[1],rejected=rejected)
