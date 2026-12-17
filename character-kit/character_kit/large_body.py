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
    Quintic blend has peak derivative 1.875; .6 remains positive.
    """
    k=np.asarray(knots,float);s=np.asarray(scales,float)
    if np.any(np.diff(k)<=0) or np.any((s<.6-1e-9)|(s>1.4+1e-9)):raise ValueError('invalid length')
    out=np.zeros_like(np.asarray(z,float))
    for i in range(len(s)):out+=(k[i+1]-k[i])*(s[i]-1)*structure.smooth((z-k[i])/(k[i+1]-k[i]))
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
        np.maximum(arm,mask,out=arm);arms.append((s,e,w,mask))
        _,kn=detail_shapes.anchor(controls,'KNEE',plane,side)
        _,an=detail_shapes.anchor(controls,'ANKLE',plane,side)
        leg=body_chain.leg_component(a,graph,body_chain.detect(a,plane),side)
        if leg is None:raise ValueError('confirm separated leg chain')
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
    return dict(k=k,sh=sh,levels=levels,cy=np.array(cy),arms=arms,legs=legs,arm=arm,h=h,plane=plane)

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
    for p,q,r,mask in plan['legs']:
        gate=(1-structure.smooth((z-p[2])/(k[2]-p[2])))*mask*(1-arm)
        shift=(p[0]-plane)*hip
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

def solve(base,plan,values,protect,seams,reference,graph,query,triangles):
    a=np.asarray(base,float);fixed=np.asarray(protect)>1e-8
    raw=deform(a,plan,values,protect,seams);desired=float(np.sqrt(np.mean(np.sum((raw-a)**2,axis=1))))
    if desired<1e-8:raise ValueError('neutral request')
    rejected=[]
    def valid(x):
        return np.isfinite(x).all() and np.array_equal(x[fixed],a[fixed]) and not any(adaptive_engine.distortion_counts(x,reference))
    for f in (1.,.9,.8,.7,.6,.5,.35,.25):
        r=deform(a,plan,values*f,protect,seams);x=r
        strain=adaptive_engine.distortion_counts(r,reference)
        if any(strain):
            x,_,_=final_solver.constrained_strain(a,r,reference,graph,protect,seams,adaptive_engine.distortion_counts,(a.copy(),0.,False))
        if not valid(x):rejected.append((f,'strain',strain));continue
        pairs=query(x)
        if pairs and len(pairs)<=12:
            x,left=final_solver.coherent_contact_repair(a,x,triangles,pairs,query,graph,protect,seams,valid,limit=plan['h']*.008)
        error=float(np.sqrt(np.mean(np.sum((x-r)**2,axis=1))))
        request=float(np.sqrt(np.mean(np.sum((r-a)**2,axis=1))))
        if error>request*.12 or not valid(x):rejected.append((f,'target error',error));continue
        x=x.astype(np.float32).astype(float)
        # Key interpolation is checked at sampled values, not a continuous certificate.
        checks=[a+(x-a)*t for t in (.25,.5,.75,1.)]
        bad=[(t,adaptive_engine.distortion_counts(y,reference),len(query(y))) for t,y in zip((.25,.5,.75,1.),checks)]
        if any(any(s) or p for t,s,p in bad):rejected.append((f,'sampled path',bad));continue
        return x,dict(factor=f,target_error_mm=error*1000,requested_rms_mm=desired*1000,max_mm=float(np.max(np.linalg.norm(x-a,axis=1))*1000),height_mm=float(np.ptp(x[:,2])*1000),rejected=rejected)
    raise ValueError('large morph safety limits: '+str(rejected[-1] if rejected else ''))
