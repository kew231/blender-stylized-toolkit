"""Coordinated large upright humanoid body morph, independent of skeletal rig.
All fields evaluated in the original reference coordinates, never cumulatively.
"""
import numpy as np
from . import structure, proportion, detail_shapes, final_solver, adaptive_engine, surface_smooth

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
    # Soften only the topological boundary of the proximal leg support.
    edges=[(i,j) for i,neighbors in enumerate(graph) for j,_ in neighbors if i<j]
    sg=surface_smooth.prepare(a,edges)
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
        # A shared centerline can have tiny signed x noise after a float32
        # round trip. Never let it seed a unilateral hip shift or diffuse
        # one side's leg mask into the opposite side of the crotch.
        on_side=side*(a[:,0]-plane)>h*1.e-6
        leg=leg&on_side
        # Exclusive anatomical ownership for compound body fields. This is
        # a local working mask, not a modification to stored artist weights.
        exclusion,_=body_chain.arm_exclusion(a,graph,body_chain.detect(a,plane),side,s,[e,w],leg)
        mask=np.minimum(mask,exclusion)
        np.maximum(arm,mask,out=arm);arms.append((s,e,w,mask))
        z=k[2]-.045*h;band=leg&(np.abs(a[:,2]-z)<.025*h)
        if band.sum()<8:raise ValueError('insufficient thigh section')
        hip=np.median(a[band],axis=0);hip[2]=z
        mask=leg.astype(float)
        near=(a[:,2]>hip[2]-.065*h)&(a[:,2]<k[2]+.02*h)&on_side
        for _ in range(7):
            avg=surface_smooth.average(np.repeat(mask[:,None],3,axis=1),sg)[:,0]
            mask[near]=.35*mask[near]+.65*avg[near]
        legs.append((hip,kn,an,np.clip(mask,0,1)))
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
    # No zero-width notch at elbow. Blend the two radial frames across it,
    # retain the original elbow contour and fade only at shoulder/wrist.
    blend=structure.smooth((q+.18)/.36)
    radial=(1-blend[:,None])*r1+blend[:,None]*r2
    gate=structure.smooth(t/.30)*(1-structure.smooth((q-.72)/.28))
    return d+radius*radial*gate[:,None]

def arm_delta_axial(a,s,e,w,upper,fore,radius):
    """Continuous piecewise-Hermite arm length warp, with shared elbow slope.
    Retains exact landmark translations and avoids zero strain derivative
    imposed by a separate smoothstep on each segment.
    """
    a=np.asarray(a,float)
    u=e-s;v=w-e;l=np.linalg.norm(u);m=np.linalg.norm(v)
    if min(l,m)<1e-8:raise ValueError('invalid arm segments')
    ua=u/l;va=v/m
    axis=ua+va;n=np.linalg.norm(axis)
    if n<1e-8:return arm_delta(a,s,e,w,upper,fore,radius)
    axis/=n
    t=(a-s)@ua;q=(a-e)@va
    band=.16*min(l,m)
    b=structure.smooth(((a-e)@axis+band)/(2*band))
    path=(1-b)*t+b*(l+q)
    length_delta=axial(path,[0.,l,l+m],[1+upper,1+fore])
    elbow_delta=upper*l
    # The scalar warp is continuous. The local vector axis changes over a
    # finite elbow band rather than jumping at the shared landmark.
    extra=length_delta-elbow_delta
    d=(elbow_delta+(1-b)*extra)[:,None]*ua+(b*extra)[:,None]*va
    r1=a-s-t[:,None]*ua;r2=a-e-q[:,None]*va
    radial=(1-b[:,None])*r1+b[:,None]*r2
    gate=structure.smooth(path/(l*.30))*(1-structure.smooth((path-(l+.72*m))/(m*.28)))
    return d+radius*radial*gate[:,None]

def leg_radial(a,p,q,r,amount):
    z=a[:,2];knots=[r[2],q[2],p[2]]
    if np.min(np.diff(knots))<=1e-8:raise ValueError('invalid leg segment order')
    center=np.column_stack([np.interp(z,knots,[r[i],q[i],p[i]]) for i in (0,1)])
    # A single continuous radius profile across knee rather than two isolated
    # bulges; keep foot/ankle fixed and preserve the original knee surface.
    fade=structure.smooth((z-r[2])/max((q[2]-r[2])*.30,1e-8))
    rad=np.zeros_like(a);rad[:,:2]=(a[:,:2]-center)*(amount*fade)[:,None]
    return rad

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
        dd+=leg_radial(a,p,q,r,lr)
        dd[:,2]+=dz
        body=body*(1-gate[:,None])+dd*gate[:,None]
    # Shoulder carries its whole arm; arm displacement blends into torso.
    d=body*(1-arm[:,None])
    for s,e,w,mask in plan['arms']:
        sy=float(np.interp(s[2],levels,plan['cy']))
        shift=np.array([(s[0]-plane)*shoulder,(s[1]-sy)*depth*.6,axial(np.array([s[2]]),zz,sc)[0]])
        d+=(shift+arm_delta(a,s,e,w,upper,fore,ar))*mask[:,None]
    return final_solver.share_correction(a,a+d,np.asarray(protect)<=1e-8,seams)

def polish_field(base,raw,plan,graph,protect,seams):
    """Smooth displacement gradients, not mesh coordinates or anatomy.
    Keep head/feet, protected and initially stationary vertices fixed.
    """
    a=np.asarray(base,float);r=np.asarray(raw,float);delta=r-a;z=a[:,2];h=plan['h']
    active=np.any(delta!=0,axis=1)
    freedom=active&(np.asarray(protect)<=1e-8)&(z>plan['k'][0])&(z<plan['k'][-1]+.045*h)
    # Preserve the rigid hand (distal to wrist) and foot.
    for sh,el,wr,mask in plan['arms']:
        axis=wr-el;dist=(a-wr)@axis/max(np.linalg.norm(axis),1e-12)
        freedom&=~((mask>.95)&(dist>=0))
    if not freedom.any():return r,0.,0.
    def rough(x):
        residual=x-surface_smooth.average(x,graph)
        return float(np.sqrt(np.mean(np.sum(residual[freedom]**2,axis=1))))
    initial=rough(delta);current=delta.copy()
    for _ in range(12):
        avg=surface_smooth.average(current,graph)
        current[freedom]+=.6*(.88*avg[freedom]+.12*delta[freedom]-current[freedom])
    correction=current-delta;length=np.linalg.norm(correction,axis=1)
    limit=h*.009
    correction*=np.minimum(1.,limit/np.maximum(length,1e-30))[:,None]
    candidate=final_solver.share_correction(r,r+correction,freedom,seams)
    before=initial;after=rough(candidate-a)
    err=float(np.sqrt(np.mean(np.sum((candidate-r)**2,axis=1))))
    desired=float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
    if after>=before or err>desired*.065:return r,before,before
    return candidate,before,after

def solve(base,plan,values,protect,seams,reference,graph,query,triangles):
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
            z,left=final_solver.coherent_contact_repair(a,z,triangles,pairs,query,graph,protect,seams,valid,limit=plan['h']*.008)
        return z if valid(z) and not query(z) else None
    def attempt(factors):
        r=deform(a,plan,values*factors,protect,seams);x,before,after=polish_field(a,r,plan,graph,protect,seams)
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
                    return x,dict(factor=float(np.min(factors[active])),mean_factor=float(np.mean(factors[active])),channel_factors={k:float(f) for k,f in zip(NAMES,factors)},roughness_before_mm=before*1000,roughness_after_mm=after*1000,target_error_mm=error*1000,requested_rms_mm=desired*1000,max_mm=float(np.max(np.linalg.norm(x-a,axis=1))*1000),height_mm=float(np.ptp(x[:,2])*1000))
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


def limit_medial_motion(x,dx,plane):
    """Smoothly saturate only inward displacement near the center plane.
    Leaves outer surface free; never forces the opposite leg across midline.
    """
    side=np.sign(x-plane);distance=np.abs(x-plane)
    inward=np.maximum(-side*dx,0.)
    start=.32*distance;room=.48*distance
    excess=np.maximum(inward-start,0.)
    limited=start+room*(-np.expm1(-excess/np.maximum(room,1e-12)))
    inward=np.where(inward>start,limited,inward)
    return np.where(side*dx<0,-side*inward,dx)

def deform_clearance(base,plan,values,protect,seams,arm_field=None,leg_field=None):
    """Continuous lower-body field with smooth medial clearance and broad
    pelvis-to-leg blending. No hard support cutoff at the upper thigh.
    """
    a=np.asarray(base,float);v=np.asarray(values,float)
    if v.shape!=LIMITS.shape or not np.isfinite(v).all() or np.any(np.abs(v)>LIMITS+1e-9):raise ValueError('invalid large body values')
    shoulder,chest,waist,hip,depth,ar,lr,upper,fore,thigh,calf,torso,neck=v
    k=plan['k'];h=plan['h'];plane=plan['plane'];levels=plan['levels'];z=a[:,2];arm=plan['arm']
    nk=k[-1]+.045*h;zz=np.r_[k,nk];sc=np.array([1+calf,1+thigh,1+torso,1+neck])
    dz=axial(z,zz,sc)
    # Torso-to-leg cross sections overlap over a broad anatomical band.
    # Lower-body width stops being a global x scale; individual leg axes
    # preserve the cross-section and local muscle detail.
    widths=profile(z,np.r_[k[2]-.15*h,levels,nk],[0,hip,waist,chest,shoulder,0,0])
    depths=profile(z,np.r_[k[2]-.15*h,levels,nk],[0,depth,depth,depth,depth*.6,0,0])
    center=np.interp(z,levels,plan['cy'])
    body=np.column_stack(((a[:,0]-plane)*widths,(a[:,1]-center)*depths,dz))
    lower=np.zeros_like(a);lower[:,2]=dz
    sidegate=structure.smooth(np.abs(a[:,0]-plane)/max(h*.027,1e-8))
    for p,kn,an,mask in plan['legs']:
        side=np.sign(p[0]-plane);sel=side*(a[:,0]-plane)>0
        if not sel.any():continue
        # A broad taper toward the waist removes the sharp proximal notch.
        w=1-structure.smooth((z-(p[2]-.07*h))/(levels[1]-(p[2]-.07*h)))
        shift=(p[0]-plane)*hip
        rad=leg_radial(a,p,kn,an,lr) if leg_field is None else leg_field(a,p,kn,an,lr,mask)
        # Near the crotch preserve the medial skin bridge; lateral silhouette
        # gets the intended hip/radius change without a sidewise step.
        dx=(shift+rad[:,0])*sidegate
        dx=limit_medial_motion(a[:,0],dx,plane)
        dy=rad[:,1]
        lower[sel,0]=dx[sel];lower[sel,1]=dy[sel]
        body[sel]=(1-w[sel,None])*body[sel]+w[sel,None]*lower[sel]
    # Enforce positive medial clearance on the blended lower-body field.
    medial=1-structure.smooth((z-k[2])/(max(levels[1]-k[2],1e-8)))
    safe=limit_medial_motion(a[:,0],body[:,0],plane)
    body[:,0]+=(safe-body[:,0])*medial
    d=body*(1-arm[:,None])
    arm_field=arm_delta if arm_field is None else arm_field
    for sh,el,wr,mask in plan['arms']:
        sy=float(np.interp(sh[2],levels,plan['cy']))
        shift=np.array([(sh[0]-plane)*shoulder,(sh[1]-sy)*depth*.6,axial(np.array([sh[2]]),zz,sc)[0]])
        d+=(shift+arm_field(a,sh,el,wr,upper,fore,ar))*mask[:,None]
    return final_solver.share_correction(a,a+d,np.asarray(protect)<=1e-8,seams)
