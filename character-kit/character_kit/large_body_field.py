"""Continuous anatomical body field, evaluated once from rest coordinates.
No mesh smoothing, per-segment bulge sums, remeshing or post-shape patching.
The existing solver remains the safety/compatibility comparator.
"""
import numpy as np
from . import large_body as core, final_solver, large_body_profiles

def quintic(t):
    t=np.clip(np.asarray(t,float),0.,1.)
    return t*t*t*(10.+t*(-15.+6.*t))

def profile(x,knots,values):
    """C2 bounded interpolation, exact at section landmarks."""
    x=np.asarray(x,float);k=np.asarray(knots,float);v=np.asarray(values,float)
    if len(k)!=len(v) or np.any(np.diff(k)<=0):raise ValueError('invalid anatomical profile')
    i=np.clip(np.searchsorted(k,x,side='right')-1,0,len(k)-2)
    t=quintic((x-k[i])/(k[i+1]-k[i]))
    return v[i]+(v[i+1]-v[i])*t

def centerline(x,knots,values):
    """Natural cubic centerline; linear continuation outside the end knots.
    Unlike a piecewise linear center, the knee has one tangent and curvature.
    """
    x=np.asarray(x,float);k=np.asarray(knots,float);v=np.asarray(values,float)
    if len(k)!=len(v) or len(k)<2 or np.any(np.diff(k)<=0):raise ValueError('invalid centerline')
    h=np.diff(k);slopes=np.diff(v)/h
    mat=np.eye(len(k));rhs=np.zeros(len(k))
    for i in range(1,len(k)-1):
        mat[i,i-1]=h[i-1];mat[i,i]=2*(h[i-1]+h[i]);mat[i,i+1]=h[i]
        rhs[i]=6*(slopes[i]-slopes[i-1])
    m=np.linalg.solve(mat,rhs)
    j=np.clip(np.searchsorted(k,x,side='right')-1,0,len(k)-2)
    t=np.clip((x-k[j])/h[j],0.,1.);u=1-t
    y=u*v[j]+t*v[j+1]+((u**3-u)*m[j]+(t**3-t)*m[j+1])*h[j]**2/6
    left=slopes[0]-h[0]*(2*m[0]+m[1])/6
    right=slopes[-1]+h[-1]*(m[-2]+2*m[-1])/6
    return np.where(x<k[0],v[0]+(x-k[0])*left,np.where(x>k[-1],v[-1]+(x-k[-1])*right,y))

def axial_c2(x,knots,scales):
    """C2 quintic axial warp with exact lengths and shared positive slopes.
    Endpoint accelerations are zero, avoiding a strain-derivative jump.
    """
    x=np.asarray(x,float);k=np.asarray(knots,float);s=np.asarray(scales,float)
    if len(k)!=len(s)+1 or np.any(np.diff(k)<=0) or np.any((s<.6-1e-9)|(s>1.4+1e-9)):
        raise ValueError('invalid axial profile')
    h=np.diff(k);dst=k[0]+np.r_[0.,np.cumsum(h*s)]
    slope=np.r_[1.,2*s[:-1]*s[1:]/(s[:-1]+s[1:]),1.]
    i=np.clip(np.searchsorted(k,x,side='right')-1,0,len(s)-1)
    t=np.clip((x-k[i])/h[i],0.,1.);m0=slope[i];m1=slope[i+1];si=s[i]
    a=10*si-6*m0-4*m1;b=-15*si+8*m0+7*m1;c=6*si-3*m0-3*m1
    y=dst[i]+h[i]*(m0*t+t**3*(a+t*(b+t*c)))
    return np.where(x<=k[0],0.,np.where(x>=k[-1],dst[-1]-k[-1],y-x))

def axial_plateau(x,knots,scales,transition=.20):
    """Integrated C2 scale transitions around landmarks, with constant strain
    on the segment interiors. Unlike a full-length quintic, a short thigh
    does not acquire an additional compression peak at its midsection.
    """
    x=np.asarray(x,float);k=np.asarray(knots,float);s=np.asarray(scales,float)
    if len(k)!=len(s)+1 or np.any(np.diff(k)<=0) or np.any((s<.6-1e-9)|(s>1.4+1e-9)) or not .05<=transition<=.35:
        raise ValueError('invalid plateau axial profile')
    h=np.diff(k);dst=k[0]+np.r_[0.,np.cumsum(h*s)]
    slope=np.r_[1.,2*s[:-1]*s[1:]/(s[:-1]+s[1:]),1.]
    i=np.clip(np.searchsorted(k,x,side='right')-1,0,len(s)-1)
    t=np.clip((x-k[i])/h[i],0.,1.);f=transition
    left=slope[i];right=slope[i+1]
    mid=(s[i]-.5*f*(left+right))/(1-f)
    def integral(v):
        v=np.clip(v,0.,1.)
        return v**4*(2.5+v*(-3.+v))
    u=np.minimum(t,f);w=np.clip(t-(1-f),0.,f)
    y=left*u+(mid-left)*f*integral(u/f)
    y+=mid*np.clip(t-f,0.,1-2*f)
    y+=mid*w+(right-mid)*f*integral(w/f)
    return np.where(x<=k[0],0.,np.where(x>=k[-1],dst[-1]-k[-1],dst[i]+h[i]*y-x))

def measured_leg_center(a,p,k,an,mask):
    """Fit a low-order cross-section center correction from the source mesh.
    Quantile centers are robust to unequal vertex density. The fit is
    regularized and fades out outside the measured leg, retaining landmarks.
    """
    z=a[:,2];lo=an[2];hi=p[2];length=hi-lo
    knots=[lo,k[2],hi]
    prior=np.column_stack([centerline(z,knots,[an[j],k[j],p[j]]) for j in (0,1)])
    t=(z-lo)/length
    samples=[];offset=[]
    for c in np.linspace(.12,.88,11):
        ids=(mask>.85)&(np.abs(t-c)<.055)
        if ids.sum()<12:continue
        actual=np.mean(np.percentile(a[ids,:2],[5,95],axis=0),axis=0)
        target=np.array([centerline(np.array([lo+c*length]),knots,[an[j],k[j],p[j]])[0] for j in (0,1)])
        samples.append(c);offset.append(actual-target)
    if len(samples)<5:return prior
    def basis(u):
        u=np.asarray(u);g=u*(1-u)
        return np.column_stack((g,g*(2*u-1),g*(2*u-1)**2))
    M=basis(samples);coeff=np.linalg.solve(M.T @ M+.025*np.eye(3),M.T @ np.asarray(offset))
    correction=basis(np.clip(t,0.,1.))@coeff
    correction=np.clip(correction,-.055*length,.055*length)
    return prior+correction

def section_clearance(z,x,dx,mask,sign,plane,lo,hi):
    """Distribute required clearance as section translation, not pointwise
    compression. Smooth broad positive lobes retain the transverse profile.
    Only the separated leg is used to estimate the required clearance.
    """
    t=(z-lo)/max(hi-lo,1e-8);original=sign*(x-plane)
    predicted=original+sign*dx
    need=np.maximum(.15*original-predicted,0.)
    centers=np.linspace(0.,1.,19);requests=np.zeros(len(centers))
    eligible=(mask>.8)&(original>0)&(t>=0)&(t<=1)
    for i,c in enumerate(centers):
        ids=eligible&(np.abs(t-c)<.055)
        if ids.any():requests[i]=np.max(need[ids])
    # Smooth upper envelope with wide, overlapping compact C2 supports.
    # It may move the whole section slightly more than the minimum but
    # never squeezes its medial vertices independently.
    # A positive p-norm smoothly upper-bounds the largest local request.
    # Every section shares the same shift independent of its vertex angle.
    peak=float(np.max(requests))
    if peak<=1e-15:return np.zeros_like(t)
    power=np.zeros_like(t);t=np.clip(t,0.,1.)
    for c,r in zip(centers,requests):
        if r<=0:continue
        power+=((r/peak)*(1-quintic((np.abs(t-c)-.055)/.16)))**8
    return sign*peak*power**.125

def arm_field(a,s,e,w,upper,fore,radius,depth,axial_map=axial_c2,radial_gain=1.,depth_gain=None):
    """One arm coordinate, joint-continuous axial mapping and anisotropic radius."""
    u=e-s;v=w-e;l=np.linalg.norm(u);m=np.linalg.norm(v)
    if min(l,m)<1e-8:raise ValueError('invalid arm chain')
    ua=u/l;va=v/m;axis=ua+va;n=np.linalg.norm(axis)
    if n<1e-8:return core.arm_delta_axial(a,s,e,w,upper,fore,radius)
    axis/=n
    t=(a-s)@ua;q=(a-e)@va
    band=.22*min(l,m)
    b=quintic(((a-e)@axis+band)/(2*band))
    path=(1-b)*t+b*(l+q)
    delta=axial_map(path,[0.,l,l+m],[1+upper,1+fore])
    el=upper*l;extra=delta-el
    displacement=(el+(1-b)*extra)[:,None]*ua+(b*extra)[:,None]*va
    r1=a-s-t[:,None]*ua;r2=a-e-q[:,None]*va
    radial=(1-b[:,None])*r1+b[:,None]*r2
    # Orthogonal depth axis, preserving the source cross-section asymmetry.
    tangent=(1-b[:,None])*ua+b[:,None]*va
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1),1e-12)[:,None]
    front=np.array([0.,1.,0.]);normal=front-(tangent@front)[:,None]*tangent
    normal/=np.maximum(np.linalg.norm(normal,axis=1),1e-12)[:,None]
    radial_depth=np.sum(radial*normal,axis=1)[:,None]*normal
    gate=quintic(path/(.48*l))*quintic((l+m-path)/(.48*m))
    if depth_gain is not None:
        return displacement+(gate*np.asarray(radial_gain))[:,None]*radius*(radial-radial_depth)+(gate*np.asarray(depth_gain))[:,None]*radius*(1+.15*depth)*radial_depth
    return displacement+(gate*np.asarray(radial_gain))[:,None]*(radius*radial+(.15*depth*radius)*radial_depth)

def arm_chord(a,s,e,w,upper,fore,radius,depth,radial_gain=1.,depth_gain=None):
    """Single cross-section coordinate for the entire arm.
    Both the source and target centerline interpolate exact landmarks.
    Avoid mixing two different radial projections inside the elbow.
    """
    chord=w-s;length=np.linalg.norm(chord)
    if length<1e-8:raise ValueError('invalid arm chord')
    axis=chord/length;j=float((e-s)@axis)
    if not .15*length<j<.85*length:
        return arm_field(a,s,e,w,upper,fore,radius,depth,axial_plateau,radial_gain,depth_gain)
    path=(a-s)@axis
    tc=np.clip(path,0.,length)
    knots=[0.,j,length];dest=[0.,j*(1+upper),j*(1+upper)+(length-j)*(1+fore)]
    source=np.array([s,e,w])
    target=np.array([s,s+(e-s)*(1+upper),s+(e-s)*(1+upper)+(w-e)*(1+fore)])
    mapped=tc+axial_plateau(tc,knots,[1+upper,1+fore])
    rest=np.column_stack([centerline(tc,knots,source[:,i]) for i in range(3)])
    deformed=np.column_stack([centerline(mapped,dest,target[:,i]) for i in range(3)])
    displacement=deformed-rest
    radial=a-rest-(np.maximum(path-length,0.)+np.minimum(path,0.))[:,None]*axis
    front=np.array([0.,1.,0.]);front-=axis*np.dot(front,axis)
    front/=max(np.linalg.norm(front),1e-12)
    radial_depth=(radial@front)[:,None]*front
    gate=quintic(path/(.46*j))*quintic((length-path)/(.46*(length-j)))
    if depth_gain is not None:
        return displacement+(gate*np.asarray(radial_gain))[:,None]*radius*(radial-radial_depth)+(gate*np.asarray(depth_gain))[:,None]*radius*(1+.15*depth)*radial_depth
    return displacement+(gate*np.asarray(radial_gain))[:,None]*(radius*radial+(.15*depth*radius)*radial_depth)

def deform(base,plan,values,protect,seams,measured=False,mass=False,chord=False,balanced=False,directional=False):
    """Single partition-of-unity torso/leg/arm field from anatomical sections.
    Scale existing radial offsets rather than generating new muscle peaks.
    """
    a=np.asarray(base,float);v=np.asarray(values,float)
    if directional:balanced=True
    if balanced:mass=True
    if mass or chord:measured=True
    if v.shape!=core.LIMITS.shape or not np.isfinite(v).all() or np.any(np.abs(v)>core.LIMITS+1e-9):raise ValueError('invalid large body values')
    shoulder,chest,waist,hip,depth,ar,lr,upper,fore,thigh,calf,torso,neck=v
    k=plan['k'];h=plan['h'];plane=plan['plane'];levels=plan['levels'];z=a[:,2]
    nk=k[-1]+.045*h;zz=np.r_[k,nk];sc=[1+calf,1+thigh,1+torso,1+neck]
    axial_map=axial_plateau if measured else axial_c2
    dz=axial_map(z,zz,sc)
    center=centerline(np.clip(z,levels[0],levels[-1]),levels,plan['cy'])
    wk=np.r_[levels[0]-.16*h,levels,nk]
    width=profile(z,wk,[0.,hip,waist,chest,shoulder,0.,0.])
    thick=profile(z,wk,[0.,depth,depth,depth,.6*depth,0.,0.])
    trunk=np.column_stack(((a[:,0]-plane)*width,(a[:,1]-center)*thick,dz))
    # The pelvic transition uses a single broad, C2 blend. The two sides are
    # softly partitioned across the crotch, never assigned by a hard x test.
    blend=1-quintic((z-(levels[0]-.095*h))/(levels[1]-(levels[0]-.095*h)))
    side=quintic((a[:,0]-plane+.026*h)/(.052*h))
    leg_total=np.zeros_like(a);leg_total[:,2]=dz
    for p,kn,an,mask in plan['legs']:
        knots=[an[2],kn[2],p[2]]
        cx=centerline(z,knots,[an[0],kn[0],p[0]])
        cy=centerline(z,knots,[an[1],kn[1],p[1]])
        if measured:cx,cy=measured_leg_center(a,p,kn,an,mask).T
        # No per-segment fades at the knee. A long taper reaches the ankle
        # and the pelvis blend handles the upper endpoint.
        fade=quintic((z-an[2])/max((kn[2]-an[2])*.52,1e-8))
        gain=large_body_profiles.mass_gain(a,(z-an[2])/(p[2]-an[2]),mask,(np.array([1.,0.,0.]),np.array([0.,1.,0.]))) if mass and lr>0 else 1.
        if balanced and lr>0:gain=large_body_profiles.balanced_gain(a,(z-an[2])/(p[2]-an[2]),mask,(np.array([1.,0.,0.]),np.array([0.,1.,0.])),lr)
        gx=gy=gain
        if directional and lr>0:
            tt=(z-an[2])/(p[2]-an[2])
            xx=np.array([1.,0.,0.]);yy=np.array([0.,1.,0.])
            gx=large_body_profiles.balanced_gain(a,tt,mask,(xx,xx),lr)
            gy=large_body_profiles.balanced_gain(a,tt,mask,(yy,yy),lr)
        dx=(p[0]-plane)*hip+(a[:,0]-cx)*lr*fade*gx
        dy=(p[1]-plan['cy'][0])*depth+(a[:,1]-cy)*lr*(1+.15*depth)*fade*gy
        if measured:dx+=section_clearance(z,a[:,0],dx,mask,np.sign(p[0]-plane),plane,an[2],p[2])
        # Feet translate rigidly, including in depth.
        weight=side if p[0]>plane else 1-side
        # Below the groin the two legs are disconnected: use the confirmed
        # component rather than blending opposite axes through the inner skin.
        isolated=1-quintic((z-(levels[0]-.10*h))/(.10*h))
        weight=(1-isolated)*weight+isolated*np.clip(mask,0.,1.)
        leg_total[:,0]+=weight*dx;leg_total[:,1]+=weight*dy
    # Smoothly attenuate only inward motion; no arbitrary notch at the knee.
    if not measured:leg_total[:,0]=core.limit_medial_motion(a[:,0],leg_total[:,0],plane)
    # Preserve each foot as a rigid translation, with conservative clearance
    # when a narrower pelvis moves it medially. Fade over the ankle above it.
    for p,kn,an,mask in plan['legs']:
        foot=(mask>.95)&(z<=an[2])
        if not foot.any():continue
        sign=np.sign(p[0]-plane)
        shift=(p[0]-plane)*hip
        clearance=max(float(np.min(sign*(a[foot,0]-plane))),0.)
        if sign*shift<0:shift=sign*max(-.75*clearance,sign*shift)
        w=(1-quintic((z-an[2])/max(.25*(kn[2]-an[2]),1e-8)))*np.clip(mask,0.,1.)
        leg_total[:,0]=(1-w)*leg_total[:,0]+w*shift
        leg_total[:,1]=(1-w)*leg_total[:,1]+w*(p[1]-plan['cy'][0])*depth
    body=(1-blend[:,None])*trunk+blend[:,None]*leg_total
    medial=1-quintic((z-levels[0])/max(levels[1]-levels[0],1e-8))
    safe=core.limit_medial_motion(a[:,0],body[:,0],plane)
    # The measured variant uses section translation below the groin; only
    # the shared pelvic bridge retains a local medial guard.
    local_guard=quintic((z-(levels[0]-.12*h))/(.12*h)) if measured else 1.
    body[:,0]+=(safe-body[:,0])*medial*quintic((z-k[0])/(.025*h))*local_guard
    # Normalize overlapping arm supports, leaving the rest to the trunk.
    arm_weights=[np.clip(mask,0.,1.) for _,_,_,mask in plan['arms']]
    total=np.sum(arm_weights,axis=0)
    norm=np.maximum(total,1.)
    d=body*(1-np.minimum(total,1.))[:,None]
    for (sh,el,wr,mask),weight in zip(plan['arms'],arm_weights):
        sy=float(centerline(np.array([sh[2]]),levels,plan['cy'])[0])
        shift=np.array([(sh[0]-plane)*shoulder,(sh[1]-sy)*depth*.6,axial_map(np.array([sh[2]]),zz,sc)[0]])
        gain=1.;dg=None
        if mass and ar>0:
            axis=wr-sh;length=np.linalg.norm(axis);axis/=max(length,1e-12)
            front=np.array([0.,1.,0.]);front-=axis*np.dot(front,axis);n=np.linalg.norm(front)
            if n>1e-8:
                front/=n;other=np.cross(axis,front)
                gain=large_body_profiles.balanced_gain(a,(a-sh)@axis/length,mask,(front,other),ar) if balanced else large_body_profiles.mass_gain(a,(a-sh)@axis/length,mask,(front,other))
                if directional:
                    tt=(a-sh)@axis/length
                    gain=large_body_profiles.balanced_gain(a,tt,mask,(other,other),ar)
                    dg=large_body_profiles.balanced_gain(a,tt,mask,(front,front),ar)
        arm_delta=arm_chord(a,sh,el,wr,upper,fore,ar,depth,gain,dg) if chord else arm_field(a,sh,el,wr,upper,fore,ar,depth,axial_map,gain,dg)
        d+=(shift+arm_delta)*(weight/norm)[:,None]
    return final_solver.share_correction(a,a+d,np.asarray(protect)<=1e-8,seams)

def short_pelvic_join(z, knots, scales, transition=.13):
    """Replace just the pelvic scale transition with a C1 Hermite bridge.

    Match both plateaus in position and strain. The pelvis still interpolates
    the requested landmark; the calf, knee and upper chest retain their map.
    """
    k=np.asarray(knots,float);s=np.asarray(scales,float)
    dz=axial_plateau(z,k,s,transition)
    if s[1]>=.75+1e-9 or s[2]!=1.:return dz
    q=np.array([k[2]-.32*(k[2]-k[1]),k[2],k[2]+.60*(k[3]-k[2])])
    dst=q+axial_plateau(q,k,s,transition)
    slopes=np.r_[1.,2*s[:-1]*s[1:]/(s[:-1]+s[1:]),1.]
    plateau=(s-.5*transition*(slopes[:-1]+slopes[1:]))/(1.-transition)
    sec=np.diff(dst)/np.diff(q)
    tangents=(plateau[1],2*sec[0]*sec[1]/sec.sum(),plateau[2])
    for i,h in enumerate(np.diff(q)):
        ids=(z>=q[i])&(z<q[i+1]);t=(z[ids]-q[i])/h
        u,v=tangents[i:i+2]
        dz[ids]=dst[i]+h*(u*t+(3*sec[i]-2*u-v)*t**2+(u+v-2*sec[i])*t**3)-z[ids]
    return dz


def short_chain(a,plan,values,protect,seams,pelvic_join=False):
    """Length-only donor. Separate longitudinal compression from radial masks.
    Overlapping shoulder exclusions can have a sharp derivative even on an
    otherwise straight arm. Reconstruct support inside the confirmed chain
    using the proximal-to-distal axis; stop at the chest and outside the arm.
    """
    v=np.asarray(values,float)
    if np.any(v[:7]) or np.any(v[11:]):raise ValueError('length-only donor')
    z=a[:,2];k=plan['k']
    warp=short_pelvic_join if pelvic_join else axial_plateau
    dz=warp(z,k,[1+v[10],1+v[9],1.],transition=.13)
    out=a.copy();out[:,2]+=dz
    for sh,el,wr,mask in plan['arms']:
        axis=el-sh;size=np.linalg.norm(axis);axis=axis/size
        along=(a-sh)@axis
        radius=np.linalg.norm(a-sh-along[:,None]*axis,axis=1)
        inside=quintic((along/size-.015)/.28)*(1-quintic((radius/size-.21)/.14))
        gate=np.maximum(mask,inside*quintic(mask/.18))
        diff=arm_chord(a,sh,el,wr,v[7],v[8],0.,0.)
        out+=gate[:,None]*diff
    return final_solver.share_correction(a,out,np.asarray(protect)<=1e-8,seams)

def compatibility_balanced(base,plan,values,protect,seams,arm_mode=0,amount=1.):
    """Evaluate balanced radial growth in the conservative clearance field.
    Generates from the rest mesh, not from a previously accepted shape.
    """
    def leg(a,p,k,an,radius,mask):
        rad=core.leg_radial(a,p,k,an,radius)
        if radius<=0:return rad
        t=(a[:,2]-an[2])/(p[2]-an[2])
        axes=(np.array([1.,0.,0.]),np.array([0.,1.,0.]))
        gain=large_body_profiles.balanced_gain(a,t,mask,axes,radius)
        return rad*(1+amount*(gain-1))[:,None]
    field=core.arm_delta_axial if arm_mode else core.arm_delta
    return core.deform_clearance(base,plan,values,protect,seams,arm_field=field,leg_field=leg)

def arm_clearance_pose(base,raw,plan,protect,seams,degrees):
    """Minimal explicit A-pose clearance rotation around mapped shoulders.

    This is an alternate requested pose, not reduced limb growth or a
    body-mask leak. Full-weight distal vertices undergo rigid rotation.
    Root transitions use the already validated arm support. No remote
    torso/leg vertex is moved by this operation.
    """
    a=np.asarray(base,float);x=np.asarray(raw,float)
    if not 0<=degrees<=16:raise ValueError('clearance angle outside supported range')
    if degrees==0:return x.copy()
    d=np.zeros_like(x);active=np.zeros(len(a),bool)
    theta=np.deg2rad(degrees);c=np.cos(theta);s=np.sin(theta)
    for sh,el,wr,mask in plan['arms']:
        side=np.sign(sh[0]-plan['plane'])
        if side==0:continue
        dist=np.linalg.norm(a-sh,axis=1);near=np.argsort(dist)[:min(64,len(a))]
        w=np.exp(-(dist[near]/max(.035*plan['h'],1e-8))**2);w/=max(w.sum(),1e-15)
        pivot=sh+np.sum((x[near]-a[near])*w[:,None],axis=0)
        r=x-pivot;axis=np.array([0.,-side,0.])
        rot=(c-1)*r+s*np.cross(axis,r)+(1-c)*(r @ axis)[:,None]*axis
        d+=rot*np.clip(mask,0.,1.)[:,None];active|=mask>1e-8
    return final_solver.share_correction(x,x+d,active&(np.asarray(protect)<=1e-8),seams)
