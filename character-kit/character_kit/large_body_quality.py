"""Compare independently verified body fields; never replace a safe result
with a lower-retention or rougher alternative. All acceptance is discrete.
"""
import numpy as np
from . import large_body as modern,large_body_reference as legacy,adaptive_engine,final_solver,surface_smooth,large_body_field,large_body_fit,large_body_v2,large_body_bridge,large_body_integrity,large_body_redistribute
NAMES=modern.NAMES
SAMPLES=(.125,.25,.375,.5,.625,.75,.875,1.)
GROUPS=((0,1,2,3,4),(5,6),(7,8),(9,10,11,12))

def prepare(base,controls,plane,weights,graph):
    old=legacy.prepare(base,controls,plane,weights,graph)
    new=modern.prepare(base,controls,plane,weights,graph)
    return old,new

def joint_targets(base,plan,values,reference):
    """Reference-relative, anatomy-local directional edge targets.
    These are strain proxies, not measurements of enclosed joint volume.
    Compare with requested anisotropic scales rather than forcing rest lengths.
    """
    a=np.asarray(base,float); e,length,_,_=reference
    v=np.asarray(values,float); h=plan['h']; specs={}
    def add(name,center,axis,mask,radial,axial):
        axis=np.asarray(axis,float); n=np.linalg.norm(axis)
        if n<1e-12:return
        axis=axis/n
        t=np.abs((a-center)@axis)
        w=np.clip((1-t/(.075*h))*2,0.,1.)
        w=w*w*(3-2*w)*np.clip((mask-.55)/.4,0.,1.)
        ew=np.minimum(w[e[:,0]],w[e[:,1]])
        ids=np.flatnonzero(ew>.05)
        if len(ids)<8:return
        edges=e[ids]; d=a[edges[:,1]]-a[edges[:,0]]
        along=(d@axis)[:,None]*axis
        target=np.linalg.norm(radial*(d-along)+axial*along,axis=1)
        specs[name]=(edges,target,ew[ids],w)
    harmonic=lambda u,v:2*u*v/(u+v)
    for i,(p,k,an,mask) in enumerate(plan['legs']):
        add('knee_'+str(i),k,[0.,0.,1.],mask,1+v[6],harmonic(1+v[9],1+v[10]))
    for i,(sh,el,wr,mask) in enumerate(plan['arms']):
        u=el-sh; vv=wr-el
        axis=u/max(np.linalg.norm(u),1e-12)+vv/max(np.linalg.norm(vv),1e-12)
        add('elbow_'+str(i),el,axis,mask,1+v[5],harmonic(1+v[7],1+v[8]))
    return specs

def joint_metrics(x,specs):
    """Separate compression and absolute strain; report each joint."""
    out={}
    for name,(e,target,weight,w) in specs.items():
        length=np.linalg.norm(x[e[:,1]]-x[e[:,0]],axis=1)
        log=np.log(np.maximum(length/np.maximum(target,1e-15),1e-12))
        out[name]={'compression_p95':float(np.percentile(np.maximum(-log,0.),95)),
                   'strain_p95':float(np.percentile(np.abs(log),95)),
                   'compression_p99':float(np.percentile(np.maximum(-log,0.),99))}
    return out

def joint_polish(base,raw,specs,protect,seams,h):
    """Bounded local edge projections; only propose, never bypass audits."""
    a=np.asarray(base,float); r=np.asarray(raw,float); x=r.copy()
    movable=(np.asarray(protect)<=1e-8)&np.any(r!=a,axis=1)
    freedom=np.zeros(len(a),float)
    for _,_,_,w in specs.values():np.maximum(freedom,w,out=freedom)
    freedom*=movable
    if not np.any(freedom):return x
    for _ in range(8):
        sums=np.zeros_like(x); count=np.zeros(len(a))
        for e,target,weight,w in specs.values():
            d=x[e[:,1]]-x[e[:,0]]; length=np.linalg.norm(d,axis=1)
            goal=np.clip(length,.85*target,1.18*target)
            direction=np.divide(d,length[:,None],out=np.zeros_like(d),where=length[:,None]>1e-15)
            m=freedom[e]; denom=np.maximum(m.sum(axis=1),1.)
            correction=(length-goal)[:,None]*direction*weight[:,None]/denom[:,None]
            for j,sign in ((0,1.),(1,-1.)):
                np.add.at(sums,e[:,j],sign*correction*m[:,j,None])
                np.add.at(count,e[:,j],weight*m[:,j])
        x+=.65*sums/np.maximum(count,1.)[:,None]
        d=x-r; length=np.linalg.norm(d,axis=1)
        d*=np.minimum(1.,h*.006*freedom/np.maximum(length,1e-30))[:,None]
        x=final_solver.share_correction(r,r+d,freedom>0,seams)
    return x

def joint_patch(base,current,donor,specs,protect,seams,strength=1.,regions=('knee','elbow')):
    """Transfer a continuous local radial field without changing limb placement.
    Joint-center translation is removed; the patch has a smooth zero boundary.
    """
    a=np.asarray(base,float); x=np.asarray(current,float); d=np.asarray(donor,float)-x
    correction=np.zeros_like(x); support=np.zeros(len(a),float)
    movable=(np.asarray(protect)<=1e-8)&np.any(x!=a,axis=1)
    for name,(_,_,_,w) in specs.items():
        if not name.startswith(regions):continue
        w=w*movable
        if w.sum()<=1e-12:continue
        center=np.sum(d*w[:,None],axis=0)/w.sum()
        correction+=(d-center)*w[:,None]
        support+=w
    correction/=np.maximum(support,1.)[:,None]
    return final_solver.share_correction(x,x+strength*correction,movable&(support>0),seams)

def contour_specs(base,plan):
    """Sample fixed source-vertex bands along limbs; no topology resampling."""
    a=np.asarray(base,float); specs={}
    def add(name,p,q,mask):
        axis=q-p; length=np.linalg.norm(axis)
        if length<1e-12:return
        axis=axis/length; t=(a-p)@axis/length
        bins=[]
        for c in np.linspace(.12,.88,9):
            ids=np.flatnonzero((np.abs(t-c)<.07)&(mask>.8))
            if len(ids)<8:
                bins.append(None);continue
            x=a[ids]; x=x-x.mean(axis=0)
            radial=x-(x@axis)[:,None]*axis
            r=float(np.sqrt(np.mean(np.sum(radial**2,axis=1))))
            bins.append((ids,r) if r>1e-10 else None)
        if sum(b is not None for b in bins)>=5:specs[name]=(axis,bins)
    for i,(p,k,an,mask) in enumerate(plan['legs']):
        add('leg_'+str(i)+'_thigh',p,k,mask);add('leg_'+str(i)+'_calf',k,an,mask)
    for i,(sh,el,wr,mask) in enumerate(plan['arms']):
        add('arm_'+str(i)+'_upper',sh,el,mask);add('arm_'+str(i)+'_fore',el,wr,mask)
    return specs

def contour_metrics(x,specs):
    """Radial RMS profile variation relative to rest, not enclosed volume."""
    out={}
    for name,(axis,bins) in specs.items():
        ratios=[]
        for item in bins:
            if item is None:ratios.append(np.nan);continue
            ids,rest=item; p=x[ids];p=p-p.mean(axis=0)
            r=p-(p@axis)[:,None]*axis
            ratios.append(np.log(max(float(np.sqrt(np.mean(np.sum(r*r,axis=1))))/rest,1e-12)))
        ratios=np.asarray(ratios)
        second=np.abs(np.diff(ratios,n=2));second=second[np.isfinite(second)]
        first=np.abs(np.diff(ratios));first=first[np.isfinite(first)]
        if len(second):out[name]={'bend_p95':float(np.percentile(second,95)),'step_p95':float(np.percentile(first,95))}
    return out

def limb_patch(base,current,donor,plan,protect,seams,region,strength):
    """Blend continuous contour across a whole limb, not just the joint band.
    Taper at anatomical roots and extremities and retain each limb placement.
    """
    a=np.asarray(base,float);x=np.asarray(current,float);d=np.asarray(donor,float)-x
    movable=(np.asarray(protect)<=1e-8)&np.any(x!=a,axis=1)
    correction=np.zeros_like(x);support=np.zeros(len(a),float)
    def smooth(u):
        u=np.clip(u,0.,1.);return u*u*(3-2*u)
    chains=plan['legs'] if region=='knee' else plan['arms']
    for p,j,q,mask in chains:
        u=j-p;v=q-j; lu=np.linalg.norm(u);lv=np.linalg.norm(v)
        if min(lu,lv)<1e-12:continue
        t=(a-p)@u/(lu*lu);z=(a-j)@v/(lv*lv)
        gate=smooth(t/.28)*smooth((1.-z)/.23)*smooth((mask-.50)/.40)*movable
        if gate.sum()<1e-12:continue
        center=(d*gate[:,None]).sum(axis=0)/gate.sum()
        dd=d-center
        # Axial warps are handled by the main solver. Transfer radial shape only.
        axis=u/lu+v/lv;n=np.linalg.norm(axis)
        if n<1e-12:continue
        axis=axis/n;dd-= (dd@axis)[:,None]*axis
        correction+=dd*gate[:,None];support+=gate
    correction/=np.maximum(support,1.)[:,None]
    return final_solver.share_correction(x,x+strength*correction,movable&(support>0),seams)

def contact_blend(base,safe,donor,protect,seams,reference,graph,query,triangles,strength=.9):
    """Transfer a continuous field while preserving a previously safe shape
    near newly detected intersections. Bounded, sampled, non-destructive.
    """
    a=np.asarray(base,float);x=np.asarray(safe,float);d=np.asarray(donor,float)-x
    t=np.asarray(triangles,int).reshape(-1,3)
    movable=(np.asarray(protect)<=1e-8)&np.any(x!=a,axis=1)
    weight=np.full(len(a),float(strength));weight[~movable]=0.
    for iteration in range(4):
        y=final_solver.share_correction(x,x+d*weight[:,None],movable,seams)
        y=np.asarray(y,np.float32).astype(float)
        seeds=np.zeros(len(a),bool)
        for u in SAMPLES:
            p=a+(y-a)*u
            if any(adaptive_engine.distortion_counts(p,reference)):return None
            hit=query(p)
            if hit:
                pairs=np.asarray(list(hit),int).reshape(-1,2)
                seeds[t[pairs].ravel()]=True
        if not seeds.any():return y
        # Preserve the safe field exactly at contact triangles and smoothly
        # fade the rejected difference over adjacent mesh rings.
        zone=final_solver.grow(seeds,graph,2+iteration)
        atten=np.ones(len(a));atten[zone]=0.
        for _ in range(5):
            v=np.repeat(atten[:,None],3,axis=1)
            atten=surface_smooth.average(v,graph)[:,0]
            atten[zone]=0.
        weight*=np.clip(atten,0.,1.)
    return None

def triangle_measure(p):
    """Double area and scale-independent triangle compactness."""
    u=p[:,1]-p[:,0];v=p[:,2]-p[:,0]
    area=np.linalg.norm(np.cross(u,v),axis=1)
    den=np.sum(u*u+v*v+(v-u)**2,axis=1)
    return area,2*np.sqrt(3.)*area/np.maximum(den,1e-30)

def joint_face_targets(base,plan,values,reference,specs):
    """Compare local triangles against the same directional target as edges."""
    a=np.asarray(base,float);v=np.asarray(values,float);tri=reference[2];out={}
    harmonic=lambda u,v:2*u*v/(u+v)
    for name,(_,_,_,w) in specs.items():
        region,idx=name.split('_');idx=int(idx)
        if region=='knee':
            axis=np.array([0.,0.,1.]);rad=1+v[6];ax=harmonic(1+v[9],1+v[10])
        else:
            sh,el,wr,_=plan['arms'][idx];u=el-sh;vv=wr-el
            axis=u/max(np.linalg.norm(u),1e-12)+vv/max(np.linalg.norm(vv),1e-12)
            axis/=max(np.linalg.norm(axis),1e-12)
            rad=1+v[5];ax=harmonic(1+v[7],1+v[8])
        t=tri[np.min(w[tri],axis=1)>.05]
        if len(t)<8:continue
        p=a[t];p=p-p[:,:1]
        along=(p@axis)[...,None]*axis
        area,quality=triangle_measure(rad*(p-along)+ax*along)
        good=(area>1e-20)&(quality>1e-8)
        if good.sum()>=8:out[name]=(t[good],area[good],quality[good])
    return out

def joint_face_metrics(x,specs):
    out={}
    for name,(t,ref_area,ref_quality) in specs.items():
        area,quality=triangle_measure(x[t])
        compression=np.maximum(-np.log(np.maximum(area/ref_area,1e-12)),0.)
        loss=np.maximum(-np.log(np.maximum(quality/ref_quality,1e-12)),0.)
        out[name]={'area_compression_p95':float(np.percentile(compression,95)),
                   'aspect_loss_p95':float(np.percentile(loss,95))}
    return out

def chain_profile_specs(base,plan):
    """Fixed source-vertex bands spanning entire chains, including joints.
    Track both transverse axes independently rather than radial RMS alone.
    """
    a=np.asarray(base,float);out={}
    def add(name,path,mask,axis1,axis2,centers):
        bands=[]
        for center in centers:
            ids=np.flatnonzero((np.abs(path-center)<.055)&(mask>.75))
            if len(ids)<12:bands.append(None);continue
            p=a[ids]
            span=np.array([np.ptp(np.percentile(p@axis,[5,95])) for axis in (axis1,axis2)])
            bands.append((ids,span) if np.min(span)>1e-8 else None)
        if sum(b is not None for b in bands)>=7:out[name]=(axis1,axis2,bands)
    for i,(p,k,an,mask) in enumerate(plan['legs']):
        length=p[2]-an[2]
        if length<=1e-8:continue
        add('leg_'+str(i),(a[:,2]-an[2])/length,mask,np.array([1.,0.,0.]),np.array([0.,1.,0.]),np.linspace(.10,.94,17))
    for i,(sh,el,wr,mask) in enumerate(plan['arms']):
        axis=wr-sh;l=np.linalg.norm(axis)
        if l<1e-8:continue
        axis/=l;front=np.array([0.,1.,0.]);front-=axis*np.dot(front,axis)
        n=np.linalg.norm(front)
        if n<1e-8:continue
        front/=n;other=np.cross(axis,front)
        add('arm_'+str(i),(a-sh)@axis/l,mask,front,other,np.linspace(.10,.94,17))
    return out

def chain_profile_metrics(x,specs):
    out={}
    for name,(axis1,axis2,bands) in specs.items():
        ratios=[]
        for b in bands:
            if b is None:ratios.append([np.nan,np.nan]);continue
            ids,rest=b;p=x[ids]
            span=np.array([np.ptp(np.percentile(p@axis,[5,95])) for axis in (axis1,axis2)])
            ratios.append(np.log(np.maximum(span/rest,1e-12)))
        ratios=np.array(ratios)
        second=np.abs(np.diff(ratios,n=2,axis=0))
        if np.isfinite(second).any():
            out[name]={'width_bend_p95':float(np.nanpercentile(second[:,0],95)),
                       'depth_bend_p95':float(np.nanpercentile(second[:,1],95))}
    return out

def joint_fullness_specs(base,plan):
    """Three fixed source bands at and around each joint. Compare actual
    absolute cross-section ratios, not only deformation relative to rest."""
    a=np.asarray(base,float);out={}
    def add(name,p,j,q,mask,axis):
        l=np.linalg.norm(j-p);m=np.linalg.norm(q-j)
        if min(l,m)<1e-8:return
        axis=axis/max(np.linalg.norm(axis),1e-12)
        front=np.array([0.,1.,0.]);front-=axis*np.dot(front,axis)
        n=np.linalg.norm(front)
        if n<1e-8:return
        front/=n;other=np.cross(axis,front)
        path=(a-j)@axis;span=min(l,m)
        bands=[np.flatnonzero((np.abs(path-c*span)<.07*span)&(mask>.75)) for c in (-.27,0.,.27)]
        if min(map(len,bands))>=8:out[name]=(other,front,bands)
    for i,(p,j,q,mask) in enumerate(plan['legs']):
        add('knee_'+str(i),p,j,q,mask,np.array([0.,0.,-1.]))
    for i,(p,j,q,mask) in enumerate(plan['arms']):
        add('elbow_'+str(i),p,j,q,mask,q-p)
    return out

def joint_fullness_metrics(x,specs):
    out={}
    for name,(u,v,bands) in specs.items():
        widths=np.array([[np.ptp(np.percentile(x[ids]@ax,[5,95])) for ax in (u,v)] for ids in bands])
        ratios=widths[1]/np.maximum(np.sqrt(widths[0]*widths[2]),1e-12)
        out[name]={'width_ratio':float(ratios[0]),'depth_ratio':float(ratios[1])}
    return out

def fullness_deficit(metrics):
    # An explicit soft-mass style objective, not a universal anatomical ideal.
    return sum(max(0.,.86-v)**2+max(0.,v-1.12)**2 for j in metrics.values() for v in j.values())

def prominence_metrics(x,specs):
    """Absolute two-band chord residual in normalized transverse widths.
    Positive residuals are bulges, negative residuals notches. Unlike the
    rest-relative strain metric, this also detects amplified source peaks.
    """
    out={}
    for name,(axis1,axis2,bands) in specs.items():
        spans=[];rest=[]
        for b in bands:
            if b is None:spans.append([np.nan,np.nan]);rest.append([np.nan,np.nan]);continue
            ids,s=b;rest.append(s)
            spans.append([np.ptp(np.percentile(x[ids]@axis,[5,95])) for axis in (axis1,axis2)])
        spans=np.array(spans);rest=np.array(rest)
        if np.isfinite(spans).sum()<14:continue
        scale=np.nanmedian(rest,axis=0)
        norm=spans/np.maximum(scale,1e-12)
        res=norm[2:-2]-.5*(norm[:-4]+norm[4:])
        if not np.isfinite(res).any():continue
        out[name]=dict(peak_p95=float(np.nanpercentile(np.maximum(res,0.),95)),
                       notch_p95=float(np.nanpercentile(np.maximum(-res,0.),95)),
                       mean_scale=float(np.nanmean(spans/rest)))
    return out

def choose_balanced(baseline,candidate,active,improvement=.12):
    """Require lower absolute contour defects, without trading away safety,
    mean limb expansion, or a disproportionate local geometry regression.
    """
    if candidate is None:return baseline
    if baseline is None:return candidate
    a,b=baseline[1],candidate[1]
    fa=np.array([a['channel_factors'][k] for k in NAMES])[active]
    fb=np.array([b['channel_factors'][k] for k in NAMES])[active]
    if np.any(fb<fa-1e-9):return baseline
    if b['normalized_roughness']>a['normalized_roughness']*1.12+1e-12:return baseline
    if b['normalized_transition_p95']>a['normalized_transition_p95']*1.15+1e-12:return baseline
    for field,keys,tol in (
        ('joint_quality',('compression_p95','strain_p95','compression_p99'),.035),
        ('joint_face_quality',('area_compression_p95','aspect_loss_p95'),.045),
        ('chain_profile',('width_bend_p95','depth_bend_p95'),.05),
        ('limb_contour',('bend_p95','step_p95'),.05)):
        for name in a.get(field,{}):
            if name not in b.get(field,{}):return baseline
            if any(b[field][name][k]>a[field][name][k]+tol for k in keys):return baseline
    old=a.get('prominence',{});new=b.get('prominence',{})
    if not old or old.keys()!=new.keys():return baseline
    for name in old:
        u,v=old[name],new[name]
        # The new profile may redistribute thickness, not quietly weaken it.
        if v['mean_scale']<u['mean_scale']-.035:return baseline
        if v['mean_scale']>u['mean_scale']+.08:return baseline
        if any(v[k]>u[k]+.035 for k in ('peak_p95','notch_p95')):return baseline
    score=lambda m:sum(v['peak_p95']+v['notch_p95'] for v in m.values())
    return candidate if score(new)<(1.-improvement)*score(old) else baseline

def choose_structural(baseline,candidate,active,mass=False):
    """Same safety checks, favor lower whole-chain directional discontinuity.
    Never accept a worse active channel or severe joint/face regression."""
    if candidate is None:return baseline
    if baseline is None:return candidate
    a,b=baseline[1],candidate[1]
    fa=np.array([a['channel_factors'][k] for k in NAMES])[active]
    fb=np.array([b['channel_factors'][k] for k in NAMES])[active]
    if np.any(fb<fa-1e-9):return baseline
    if b['normalized_roughness']>a['normalized_roughness']*1.12+1e-12:return baseline
    if b['normalized_transition_p95']>a['normalized_transition_p95']*1.15+1e-12:return baseline
    for field,keys,tol in (
        ('joint_quality',('compression_p95','strain_p95','compression_p99'),.035),
        ('joint_face_quality',('area_compression_p95','aspect_loss_p95'),.045),
        ('chain_profile',('width_bend_p95','depth_bend_p95'),.035),
        ('limb_contour',('bend_p95','step_p95'),.045)):
        for name in a.get(field,{}):
            if name not in b.get(field,{}):return baseline
            if any(b[field][name][k]>a[field][name][k]+tol for k in keys):return baseline
    if mass:
        old=a.get('joint_fullness',{});new=b.get('joint_fullness',{})
        if old and old.keys()==new.keys():
            # No extra deep notch may be traded for improvement elsewhere.
            for name in old:
                for k in old[name]:
                    if new[name][k]<old[name][k]-.025:return baseline
            da=fullness_deficit(old);db=fullness_deficit(new)
            if da>1e-8 and db<da*.85:return candidate
        # A style-specific candidate must actually improve its style metric.
        return baseline
    sa=sum(sum(v.values()) for v in a.get('chain_profile',{}).values())
    sb=sum(sum(v.values()) for v in b.get('chain_profile',{}).values())
    if sa>1e-10 and sb<sa*.92:return candidate
    return choose(baseline,candidate,active)

def choose(baseline,candidate,active,joint_guard=True):
    if baseline is None:return candidate
    if candidate is None:return baseline
    a,b=baseline[1],candidate[1]
    fa=np.array([a['channel_factors'][k] for k in NAMES])[active]
    fb=np.array([b['channel_factors'][k] for k in NAMES])[active]
    # No unrequested regression in any active channel.
    if np.any(fb<fa-1e-9):return baseline
    transition_a=a.get('normalized_transition_p95',a['normalized_roughness'])
    transition_b=b.get('normalized_transition_p95',b['normalized_roughness'])
    if transition_b>transition_a*1.12+1e-12:return baseline
    ja=a.get('joint_quality',{});jb=b.get('joint_quality',{})
    common=(ja.keys()&jb.keys()) if joint_guard else set()
    # A smoother whole-body field must not hide worse local compression.
    for name in common:
        for key in ('compression_p95','strain_p95','compression_p99'):
            if jb[name][key]>ja[name][key]+.025:return baseline
    qa=a.get('joint_face_quality',{});qb=b.get('joint_face_quality',{})
    for name in (qa.keys()&qb.keys()) if joint_guard else ():
        for key in ('area_compression_p95','aspect_loss_p95'):
            if qb[name][key]>qa[name][key]+.04:return baseline
    if np.mean(fb)>np.mean(fa)+1e-9:
        return candidate if b['normalized_roughness']<=a['normalized_roughness']*1.15+1e-12 else baseline
    ca=a.get('limb_contour',{});cb=b.get('limb_contour',{})
    shared=(ca.keys()&cb.keys()) if joint_guard else set()
    for name in shared:
        if cb[name]['bend_p95']>ca[name]['bend_p95']+.045:return baseline
        if cb[name]['step_p95']>ca[name]['step_p95']+.060:return baseline
    if shared:
        sa=sum(ca[n]['bend_p95']+ca[n]['step_p95'] for n in shared)
        sb=sum(cb[n]['bend_p95']+cb[n]['step_p95'] for n in shared)
        if sb<sa*.90-1e-9 and b['normalized_roughness']<=a['normalized_roughness']*1.10+1e-12:return candidate
    if common:
        sa=sum(ja[n]['compression_p95']+ja[n]['strain_p95'] for n in common)
        sb=sum(jb[n]['compression_p95']+jb[n]['strain_p95'] for n in common)
        if sb<sa*.95-1e-9 and b['normalized_roughness']<=a['normalized_roughness']*1.08+1e-12:return candidate
    if b['normalized_roughness']<a['normalized_roughness']*.995:return candidate
    return baseline

def paired_displacement(a,seed,target,plan,edges,fixed,seams,indices=None):
    """Average only optimization drift on demonstrably mirrored geometry.

    No rest coordinates are symmetrized. Ambiguous matches, non-mirrored
    rest edges, asymmetric requests, split seams and protection opt out.
    """
    if any(len(batch) for batch in seams) or np.any(fixed):return None
    try:
        from mathutils.kdtree import KDTree
    except ImportError:return None
    reflected=a.copy();reflected[:,0]=2*plan['plane']-a[:,0]
    tree=KDTree(len(a))
    for i,point in enumerate(a):tree.insert(point,i)
    tree.balance();eps=plan['h']*1.e-6;opp=[]
    for point in reflected:
        hits=tree.find_range(point,eps)
        if len(hits)!=1:return None
        opp.append(hits[0][1])
    opp=np.asarray(opp,dtype=np.int64)
    if not np.array_equal(opp[opp],np.arange(len(a))):return None
    def edge_ids(e):
        return np.sort(np.minimum(e[:,0],e[:,1]).astype(np.int64)*len(a)+np.maximum(e[:,0],e[:,1]))
    if not np.array_equal(edge_ids(edges),edge_ids(opp[edges])):return None
    sign=np.array([-1.,1.,1.]);request=target-a
    if np.max(np.linalg.norm(request-request[opp]*sign,axis=1))>eps:return None
    delta=seed-a;err=delta[opp]*sign-delta
    mag=np.linalg.norm(err,axis=1).max()
    if not 2*eps<mag<.002*plan['h']:return None
    y=seed+.5*err
    stationary=np.all(delta==0,axis=1)
    y[stationary]=seed[stationary]
    if indices is not None:indices.append(opp)
    return y


def paired_elbow_step(a,x,opp,poses,front,h,mobile):
    """Share the compactness gradient across mirrored elbow patches.
    The proposal is bounded in rest-height units and independently audited.
    """
    if not front:return x
    red=large_body_redistribute
    u=x.copy();angle=120*np.sign(front);half=.5*np.deg2rad(angle)
    for _ in range(3):
        grad=np.zeros_like(a)
        for name,spec in poses.items():
            if not name.startswith('elbow'):continue
            ids,tri,w,_,_,_,axis=spec
            neutral,ng=red.log_grad(u[ids][tri])
            bent,cg=red.log_grad(large_body_v2.pose(u,a,spec,angle)[0])
            loss=neutral[:,1]-bent[:,1]
            threshold=np.percentile(loss,95)
            if threshold<=0:continue
            use=np.abs(loss-threshold)<.045
            theta=2*np.arctan2(w*np.sin(half),1-w+w*np.cos(half))
            g=(ng-red.rotate_back(cg,axis,theta[tri]))[:,:,:,1]
            np.add.at(grad,ids[tri[use]].ravel(),g[use].reshape(-1,3))
        grad+=grad[opp]*np.array([-1.,1.,1.])
        scale=np.minimum(.0000335*h/np.maximum(np.linalg.norm(grad,axis=1),1e-12),1.56e-7*h*h)
        u-=grad*(scale*mobile)[:,None]
    return u


def solve(base,plans,values,protect,seams,reference,graph,query,triangles,full_query=None,front=0,allow_clearance_pose=True):
    a=np.asarray(base,float);values=np.asarray(values,float);fixed=np.asarray(protect)>1e-8
    active=np.abs(values)>1e-8
    if not active.any():raise ValueError('neutral request')
    old,new=plans;full_query=full_query or query
    # Only the shape solver needs a proximal taper. Keep the reference,
    # rig masks and the original plan used for pose keys unchanged.
    if (active[3] or active[6]) and not large_body_field.large_body_profiles.soft_mass_request(values):
        spread=max(0.,values[3]-values[6])
        width=.020+.004*large_body_field.quintic((spread-.12)/.18)
        new=dict(new,legs=[])
        for p,j,end,mask in plans[1]['legs']:
            lateral=np.abs(a[:,0]-new['plane'])/new['h']
            proximal=modern.structure.smooth(((a[:,2]-p[2])/new['h']+.08)/.04)
            center=modern.structure.smooth(lateral/width)
            new['legs'].append((p,j,end,mask*(1.-proximal*(1.-center))))
    z=a[:,2];h=old['h'];transition=(z>old['k'][2]-.09*h)&(z<old['levels'][1]+.015*h)
    for sh,el,wr,mask in old['arms']:
        transition|=(mask>.05)&((np.linalg.norm(a-el,axis=1)<h*.085)|(np.linalg.norm(a-sh,axis=1)<h*.09))
    for p,kn,an,mask in new['legs']:
        transition|=(mask>.55)&(np.abs(z-kn[2])<h*.075)
    transition&=~fixed
    joint_cache={};face_cache={}
    contour=contour_specs(a,new)
    chain_profiles=chain_profile_specs(a,new)
    fullness=joint_fullness_specs(a,new)
    exact_sections=large_body_fit.cut_specs(a,new,reference[0])
    def specs(f):
        key=tuple(f)
        if key not in joint_cache:joint_cache[key]=joint_targets(a,new,values*f,reference)
        return joint_cache[key]
    def face_specs(f):
        key=tuple(f)
        if key not in face_cache:face_cache[key]=joint_face_targets(a,new,values*f,reference,specs(f))
        return face_cache[key]
    dense=len(a)>=40000;calls=0;attempts=0;diagnostics=[]
    def counted(x):
        nonlocal calls
        calls+=1;return query(x)
    def valid(x):
        return np.isfinite(x).all() and np.array_equal(x[fixed],a[fixed]) and not any(adaptive_engine.distortion_counts(x,reference))
    def audit(x,checker):
        for u in SAMPLES:
            y=a+(x-a)*u
            st=adaptive_engine.distortion_counts(y,reference)
            if any(st):return False,(u,'strain',list(st))
            hit=checker(y)
            if hit:return False,(u,'contacts',len(hit))
        return True,None
    def metrics(x,r,f,method):
        delta=x-a;err=float(np.sqrt(np.mean(np.sum((x-r)**2,axis=1))))
        request=float(np.sqrt(np.mean(np.sum((r-a)**2,axis=1))))
        if request<=1e-8 or err>request*.12:return None
        moving=(~fixed)&(graph[3]>0)&(np.any(delta!=0,axis=1)|np.any(r!=a,axis=1))
        rough=surface_smooth.roughness(a,x,moving,graph)
        rms=float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
        if rms<=1e-8:return None
        residual=np.linalg.norm(delta-surface_smooth.average(delta,graph),axis=1)
        p95=float(np.percentile(residual[transition],95)) if transition.any() else rough
        # Same source-vertex bands, so width measurement doesn't drift with height.
        sections={}
        for name,z in zip(('hip','waist','chest','shoulder'),old['levels'][:4]):
            ids=(np.abs(a[:,2]-z)<old['h']*.025)&(np.abs(a[:,0]-old['plane'])<old['h']*.14)&(old['arm']<.35)
            if ids.sum()<6:continue
            width=lambda y:float(np.percentile(y[ids,0],95)-np.percentile(y[ids,0],5))
            sections[name]={'base_mm':width(a)*1000,'target_mm':width(r)*1000,'actual_mm':width(x)*1000}
        return dict(method=method,factor=float(np.min(f[active])),mean_factor=float(np.mean(f[active])),channel_factors={k:float(v) for k,v in zip(NAMES,f)},target_error_mm=err*1000,target_rms_mm=request*1000,roughness_mm=rough*1000,normalized_roughness=rough/rms,transition_p95_mm=p95*1000,normalized_transition_p95=p95/rms,max_mm=float(np.max(np.linalg.norm(delta,axis=1))*1000),height_mm=float(np.ptp(x[:,2])*1000),sections=sections,joint_quality=joint_metrics(x,specs(f)),limb_contour=contour_metrics(x,contour),joint_face_quality=joint_face_metrics(x,face_specs(f)),chain_profile=chain_profile_metrics(x,chain_profiles),joint_fullness=joint_fullness_metrics(x,fullness),prominence=prominence_metrics(x,chain_profiles),exact_prominence=large_body_fit.cut_metrics(x,exact_sections))
    def accept(x,r,f,method):
        x=np.asarray(x,np.float32).astype(float)
        if not valid(x):return None
        m=metrics(x,r,f,method)
        if m is None:return None
        ok,reason=audit(x,counted)
        if not ok:diagnostics.append({'method':method,'failure':reason});return None
        return x,m
    def attempt(r,f,method,polish=False,request_target=None):
        nonlocal attempts
        attempts+=1
        x=modern.polish_field(a,r,new,graph,protect,seams)[0] if polish else r
        # At most one local endpoint repair; avoid hundreds of full audits.
        if not valid(x):
            x,_,_=final_solver.constrained_strain(a,x,reference,graph,protect,seams,adaptive_engine.distortion_counts,(a.copy(),0.,False))
        if valid(x):
            pairs=counted(x)
            if pairs and len(pairs)<=8:
                x,_=final_solver.coherent_contact_repair(a,x,triangles,pairs,counted,graph,protect,seams,valid,limit=old['h']*.008,max_queries=8 if dense else 18)
        return accept(x,r if request_target is None else request_target,f,method)
    def reference_candidate():
        try:
            x,m=legacy.solve(a,old,values,protect,seams,reference,graph,counted,triangles,max_repair_queries=6 if dense else None)
            f=np.array([m['channel_factors'][k] for k in NAMES])
            r=legacy.deform(a,old,values*f,protect,seams)
            return accept(x,r,f,'reference')
        except ValueError as ex:diagnostics.append({'method':'reference','failure':str(ex)})
        return None
    # The previously verified second iteration is the reference on ordinary
    # meshes. Dense meshes first try full raw fields and use bounded repairs.
    baseline=reference_candidate() if not dense else None
    full=np.ones(len(values));best=baseline
    factors=[full]
    if baseline is not None:
        f=np.array([baseline[1]['channel_factors'][k] for k in NAMES])
        if not np.array_equal(f,full):factors.append(f)
    for f in factors:
        r=modern.deform(a,new,values*f,protect,seams)
        for polish in (False,True):
            best=choose(best,attempt(r,f,'continuous_polished' if polish else 'continuous',polish),active,joint_guard=False)
        clearance=modern.deform_clearance(a,new,values*f,protect,seams)
        for polish in (False,True):
            best=choose(best,attempt(clearance,f,'clearance_polished' if polish else 'clearance',polish),active,joint_guard=False)
    if baseline is not None:
        # Polish the proven field too; its own requested geometry remains
        # the error reference. This is the safe alternative when the newer
        # radial field introduces collisions.
        f=np.array([baseline[1]['channel_factors'][k] for k in NAMES])
        r=legacy.deform(a,old,values*f,protect,seams)
        polished=modern.polish_field(a,baseline[0],new,graph,protect,seams)[0]
        best=choose(best,accept(polished,r,f,'reference_polished'),active,joint_guard=False)
    if dense:
        r=legacy.deform(a,old,values,protect,seams)
        baseline=attempt(r,full,'reference_fast')
        # Only use the more expensive reference search when no full-strength
        # result is available. Dense input has not been reference-certified.
        if baseline is None and (best is None or best[1]['factor']<.999):baseline=reference_candidate()
        best=choose(baseline,best,active,joint_guard=False)
    # A separated body can expose a real underarm collision previously
    # masked by arm-to-torso leakage. Try the smallest explicit clearance
    # pose before reducing a requested compound body channel.
    clearance_requests={}
    if allow_clearance_pose and (best is None or best[1]['factor']<.999) and values[5]>0 and values[1]>=0:
        raw=large_body_field.deform(a,new,values,protect,seams)
        # Compare a full-strength candidate to a full-strength generated
        # reference, not to an artificially smaller reduced morph. The
        # reference is ONLY a quality measure and may have collisions.
        full_reference=metrics(raw,raw,full,'full_request_diagnostic')
        for angle in (4.,6.,8.,10.,12.,16.):
            target=large_body_field.arm_clearance_pose(a,raw,new,protect,seams,angle)
            method='arm_clearance_'+str(int(angle))
            candidate=attempt(target,full,method,polish=True)
            if candidate is None:continue
            candidate[1]['clearance_degrees']=angle
            candidate[1]['clearance_pose_rms_mm']=float(np.sqrt(np.mean(np.sum((target-raw)**2,axis=1)))*1000)
            chosen=choose(best,candidate,active,joint_guard=False)
            # The candidate has already passed the independent eight
            # weight audit, protected points, target error and strain checks.
            if chosen is not candidate and full_reference is not None:
                cm=candidate[1];refm=full_reference
                better=(cm['normalized_roughness']<=.85*refm['normalized_roughness']
                    and cm['normalized_transition_p95']<=.90*refm['normalized_transition_p95'])
                for field,keys,tol in (('joint_quality',('compression_p95','strain_p95','compression_p99'),.035),
                                       ('joint_face_quality',('area_compression_p95','aspect_loss_p95'),.045)):
                    if cm[field].keys()!=refm[field].keys():better=False;break
                    if any(cm[field][n][k]>refm[field][n][k]+tol for n in refm[field] for k in keys):better=False;break
                if better:chosen=candidate
                else:diagnostics.append(dict(method=method,failure='full_strength_quality_guard'))
            if chosen is candidate:
                best=candidate;clearance_requests[method]=target
                break
    if best is None:
        # Eight-sample acceptance can reject the former four-sample solution.
        # Try only finite reduced requests, retaining the full validation.
        for f in (.85,.70,.50,.35,.25):
            fv=np.full(len(values),f)
            for field,plan,method in ((legacy,old,'reference_reduced'),(modern,new,'continuous_reduced')):
                r=field.deform(a,plan,values*fv,protect,seams)
                best=choose(best,attempt(r,fv,method),active,joint_guard=False)
            if best is not None:break
    if best is None:raise ValueError('대폭 체형: 8개 중간 검사 통과 후보 없음 '+str(diagnostics[-3:]))
    # Preserve the already verified winner unless a bounded local correction
    # passes the same target, strain, seam and eight-weight collision checks.
    verified_winner=best
    x,m=best
    f=np.array([m['channel_factors'][k] for k in NAMES])
    field=legacy if m['method'].startswith('reference') else modern
    if m['method'] in clearance_requests:r=clearance_requests[m['method']]
    elif field is legacy:r=legacy.deform(a,old,values*f,protect,seams)
    elif m['method'].startswith('clearance'):r=modern.deform_clearance(a,new,values*f,protect,seams)
    else:r=modern.deform(a,new,values*f,protect,seams)
    # A whole-field clearance morph can fail because of an unrelated hip
    # collision. Transfer its continuous knee/elbow field locally instead.
    # Only try extra candidates on demonstrably high-strain joints.
    donor=modern.deform_clearance(a,new,values*f,protect,seams)
    jq=m.get('joint_quality',{})
    # The old segment envelopes can produce visible circumferential rings.
    # Try a coherent full-body transfer before falling back to limb patches.
    # Only the high-strain reference cases warrant the extra sampled audits.
    if m['method'].startswith('reference') and any(max(j['strain_p95'],j['compression_p95'])>.12 for j in jq.values()):
        for amount in (.95,.65,.35):
            hybrid=contact_blend(a,best[0],donor,protect,seams,reference,graph,counted,triangles,amount)
            if hybrid is None:continue
            # The desired continuous field is itself a valid request model,
            # but compare error to the previous request as well.
            if np.sqrt(np.mean(np.sum((hybrid-r)**2,axis=1)))>np.sqrt(np.mean(np.sum((r-a)**2,axis=1)))*.12:continue
            candidate=accept(hybrid,r,f,m['method']+'_contact_blend')
            chosen=choose(best,candidate,active)
            if chosen is not best:
                best=chosen
                break
    jq=best[1].get('joint_quality',{})
    for region in ('knee','elbow'):
        if not any(n.startswith(region) and max(j['compression_p95'],j['strain_p95'])>.12 for n,j in jq.items()):continue
        for strength in (1.,.65,.35):
            patched=limb_patch(a,best[0],donor,new,protect,seams,region,strength)
            if np.array_equal(patched,best[0]):continue
            candidate=accept(patched,r,f,best[1]['method']+'_'+region+'_limb')
            chosen=choose(best,candidate,active)
            if chosen is not best:
                best=chosen
                break
    jq=best[1].get('joint_quality',{})
    for region in ('knee','elbow'):
        if not any(n.startswith(region) and max(j['compression_p95'],j['strain_p95'])>.12 for n,j in jq.items()):continue
        for strength in (1.,.6,.3):
            patched=joint_patch(a,best[0],donor,specs(f),protect,seams,strength,(region,))
            if np.array_equal(patched,best[0]):continue
            pm=joint_metrics(patched,specs(f))
            previous=best[1]['joint_quality']
            names=[n for n in pm if n.startswith(region)]
            if not names or sum(pm[n]['strain_p95']+pm[n]['compression_p95'] for n in names)>=sum(previous[n]['strain_p95']+previous[n]['compression_p95'] for n in names)*.98:continue
            candidate=accept(patched,r,f,best[1]['method']+'_'+region+'_patch')
            chosen=choose(best,candidate,active)
            if chosen is not best:
                best=chosen
                break
    if any(n.startswith('elbow') and j['strain_p95']>.12 for n,j in best[1].get('joint_quality',{}).items()):
        arm_donor=modern.deform_clearance(a,new,values*f,protect,seams,arm_field=modern.arm_delta_axial)
        movable=(~fixed)&np.any(best[0]!=a,axis=1)&(new['arm']>1e-8)
        for amount in (1.,.65,.35):
            x=best[0]
            blend=np.clip(new['arm'],0.,1.)[:,None]*amount
            shaped=final_solver.share_correction(x,x+(arm_donor-x)*blend,movable,seams)
            candidate=accept(shaped,r,f,best[1]['method']+'_axial_arm')
            chosen=choose(best,candidate,active)
            if chosen is not best:
                best=chosen
                break
    x,m=best
    corrected=joint_polish(a,x,specs(f),protect,seams,h)
    if not np.array_equal(corrected,x):
        candidate=accept(corrected,r,f,m['method']+'_joint')
        best=choose(best,candidate,active)
    # Compare a new directly generated anatomical field with the complete
    # previous engine output. It is not a polish of that output.
    previous_engine=best
    structural_trials=[]
    for f2 in (np.ones(len(values)),f):
        if np.array_equal(f2,f) and not np.array_equal(f,np.ones(len(values))) and best[1]['factor']>=.999:continue
        variants=[(False,False,False,'anatomical_c2'),(True,False,False,'anatomical_measured')]
        if np.any(np.abs(values[5:9]*f2[5:9])>.10):variants.append((True,False,True,'anatomical_chord'))
        if large_body_field.large_body_profiles.soft_mass_request(values*f2):
            variants.append((True,True,True,'anatomical_soft_mass_chord'))
            variants.append((True,True,False,'anatomical_soft_mass'))
        for measured,mass,chord,method in variants:
            raw=large_body_field.deform(a,new,values*f2,protect,seams,measured=measured,mass=mass,chord=chord)
            candidate=attempt(raw,f2,method)
            old_best=best
            best=choose_structural(best,candidate,active,mass=mass)
            structural_trials.append({'method':method,'passed':candidate is not None,
                                      'chosen':best is not old_best,
                                      'metrics':None if candidate is None else candidate[1]})
        if large_body_field.large_body_profiles.soft_mass_request(values*f2):
            for mode in ('balanced','chord','directional','clearance','clearance_polished'):
                # Independent generation alternatives. The conservative
                # field reuses the verified support scheme, not its old mesh.
                if mode.startswith('clearance'):
                    raw=large_body_field.compatibility_balanced(a,new,values*f2,protect,seams,arm_mode=1)
                else:
                    raw=large_body_field.deform(a,new,values*f2,protect,seams,balanced=True,chord=mode=='chord',directional=mode=='directional')
                method={'balanced':'anatomical_balanced','chord':'anatomical_balanced_chord',
                        'directional':'anatomical_balanced_directional','clearance':'clearance_balanced_axial',
                        'clearance_polished':'clearance_balanced_axial_polished'}[mode]
                candidate=attempt(raw,f2,method,polish=mode=='clearance_polished')
                old_best=best;best=choose_balanced(best,candidate,active)
                structural_trials.append({'method':method,'passed':candidate is not None,
                                          'chosen':best is not old_best,
                                          'metrics':None if candidate is None else candidate[1]})
        if np.array_equal(f2,f):break
    if not active[:7].any() and not active[11:].any() and values[7:11].min()<=-.25:
        donor=large_body_field.short_chain(a,new,values,protect,seams)
        for polished in (False,True):
            label='short_chain_polished' if polished else 'short_chain'
            proposal=attempt(donor,full,label,polish=polished)
            old_best=best
            best=choose_structural(best,proposal,active)
            structural_trials.append(dict(method=label,chosen=best is not old_best,passed=proposal is not None,
                                         metrics=None if proposal is None else proposal[1]))
        if values[9]<=-.25 and best[1]['method'].startswith('short_chain'):
            # Preserve the r3 winner unless both the localized junction and
            # overall displacement improve at unchanged active strength.
            donor=large_body_field.short_chain(a,new,values,protect,seams,pelvic_join=True)
            label='short_pelvic_join'
            proposal=attempt(donor,full,label,polish=True)
            old_best=best
            if proposal is not None:
                zone=(a[:,2]>new['k'][2]-.11*h)&(a[:,2]<new['k'][2]+.04*h)
                def residuals(coords):
                    delta=coords-a
                    return np.linalg.norm(delta-surface_smooth.average(delta,graph),axis=1)
                if zone.sum()>=16:
                    left,right=residuals(best[0]),residuals(proposal[0])
                    if (np.percentile(right[zone],95)<np.percentile(left[zone],95)
                            and right[zone].max()<=left[zone].max()
                            and np.percentile(right,95)<=np.percentile(left,95)
                            and proposal[1]['normalized_roughness']<=best[1]['normalized_roughness']):
                        best=choose_structural(best,proposal,active)
            structural_trials.append(dict(method=label,chosen=best is not old_best,passed=proposal is not None,
                                         metrics=None if proposal is None else proposal[1]))
    # Keep the complete previously verified winner. Fit continuous field
    # coefficients, not mesh coordinates independently. The generated
    # alternatives and the verified field are separate starting conditions.
    pre_fit=best
    clearance_info=None
    if clearance_requests and pre_fit[1]['method'].startswith('arm_clearance_'):
        # The selected clearance angle is reported even if later local
        # refinement changes the method label.
        method=next(iter(clearance_requests))
        clearance_info=dict(degrees=float(method.rsplit('_',1)[1]),
            rms_mm=float(np.sqrt(np.mean(np.sum((clearance_requests[method]-large_body_field.deform(a,new,values,protect,seams))**2,axis=1)))*1000))
    # The verified geometry before optimization is an immutable target.
    # All coefficient refinements are bounded against this SAME request;
    # never evaluate an optimized candidate against itself.
    fit_target=pre_fit[0].copy()
    f3=np.array([best[1]['channel_factors'][k] for k in NAMES])
    if large_body_field.large_body_profiles.soft_mass_request(values*f3):
        fitted_sources=[
            ('verified',best[0],False),
            ('balanced',large_body_field.deform(a,new,values*f3,protect,seams,balanced=True),False),
            ('clearance',large_body_field.compatibility_balanced(a,new,values*f3,protect,seams,arm_mode=1),True)]
        for label,seed,polish in fitted_sources:
            # The direct balanced field may benefit from the same optional
            # displacement regularization used for older irregular meshes.
            try:
                fitted,coeff=large_body_fit.fit(a,seed,new,protect,seams,chain_profiles,specs(f3))
                if np.array_equal(fitted,seed):continue
                method='section_fit_'+label
                candidate=attempt(fitted,f3,method,polish=polish,request_target=fit_target)
                if candidate is None and label=='balanced':
                    method+='_polished'
                    candidate=attempt(fitted,f3,method,polish=True,request_target=fit_target)
                old_best=best;best=choose_balanced(best,candidate,active)
                structural_trials.append({'method':method,'passed':candidate is not None,
                                          'chosen':best is not old_best,'coefficients':coeff,
                                          'metrics':None if candidate is None else candidate[1]})
            except (ValueError,np.linalg.LinAlgError) as ex:
                diagnostics.append({'method':'section_fit_'+label,'failure':str(ex)})
    if large_body_field.large_body_profiles.soft_mass_request(values*f3):
        # Refine the low-dimensional field around the unchanged verified
        # reference. Reject regression against that reference, not only
        # against the last accepted candidate, to prevent cumulative drift.
        jobs=[('detail',chain_profiles,specs(f3),1.,.35,True),
              ('detail_wide',chain_profiles,specs(f3),1.4,.35,True)]
        if not dense:
            for prefix,joint_prefix in (('leg','knee'),('arm','elbow')):
                cs={k:v for k,v in chain_profiles.items() if k.startswith(prefix)}
                js={k:v for k,v in specs(f3).items() if k.startswith(joint_prefix)}
                jobs.append((prefix,cs,js,1.,.25,True))
        for label,cs,js,strength,sw,detailed in jobs:
            seed=pre_fit[0] if label.startswith('detail') else best[0]
            try:
                target,coef=large_body_fit.fit(a,seed,new,protect,seams,cs,js,strength=strength,strain_weight=sw,detailed=detailed)
                for amount in (1.,.70,.45):
                    x=seed+(target-seed)*amount
                    if not valid(x):continue
                    method='section_fit_'+label
                    mm=metrics(x,fit_target,f3,method)
                    if mm is None:continue
                    proposal=(x,mm)
                    if choose_balanced(pre_fit,proposal,active,improvement=.06) is pre_fit:continue
                    if choose_balanced(best,proposal,active,improvement=.025) is best:continue
                    candidate=accept(x,fit_target,f3,method)
                    if candidate is None:continue
                    if choose_balanced(pre_fit,candidate,active,improvement=.06) is pre_fit:continue
                    old_best=best
                    best=choose_balanced(best,candidate,active,improvement=.025)
                    structural_trials.append({'method':method,'passed':True,'chosen':best is not old_best,
                                              'coefficient_fraction':amount,'coefficients':coef,'metrics':candidate[1]})
                    if best is not old_best:break
            except (ValueError,np.linalg.LinAlgError) as ex:
                diagnostics.append({'method':'section_fit_'+label,'failure':str(ex)})
    if large_body_field.large_body_profiles.soft_mass_request(values*f3) and exact_sections:
        # Optimize on actual edge-plane intersections, not vertex sampling.
        # Existing vertex-band checks remain independent non-regression gates.
        seed=pre_fit[0]
        for strength,sw in ((1.,.5),(1.4,.35)):
            try:
                target,coef=large_body_fit.fit(a,seed,new,protect,seams,exact_sections,specs(f3),strength=strength,strain_weight=sw,detailed=True,exact=True)
                for amount in (1.,.75,.5):
                    x=seed+(target-seed)*amount
                    if not valid(x):continue
                    mm=metrics(x,fit_target,f3,'section_fit_exact')
                    if mm is None:continue
                    proposal=(x,mm)
                    if choose_balanced(pre_fit,proposal,active,improvement=.06) is pre_fit:continue
                    prior_exact=best[1]['exact_prominence'];newm=mm['exact_prominence']
                    if prior_exact.keys()!=newm.keys() or not prior_exact:continue
                    if any(newm[n]['mean_scale']<prior_exact[n]['mean_scale']-.035 or newm[n]['mean_scale']>prior_exact[n]['mean_scale']+.06 for n in prior_exact):continue
                    if any(newm[n][k]>prior_exact[n][k]+.025 for n in prior_exact for k in ('peak_p95','notch_p95')):continue
                    score=lambda m:sum(v['peak_p95']+v['notch_p95'] for v in m.values())
                    if score(newm)>=score(prior_exact)*.93:continue
                    if choose_balanced(best,proposal,active,improvement=-.02) is best:continue
                    candidate=accept(x,fit_target,f3,'section_fit_exact')
                    if candidate is None:continue
                    if choose_balanced(pre_fit,candidate,active,improvement=.06) is pre_fit:continue
                    best=candidate
                    structural_trials.append({'method':'section_fit_exact','passed':True,'chosen':True,
                                              'coefficient_fraction':amount,'coefficients':coef,'metrics':candidate[1]})
                    break
            except (ValueError,np.linalg.LinAlgError) as ex:
                diagnostics.append({'method':'section_fit_exact','failure':str(ex)})
    # V2 evaluates the same material cuts in 32 directions and a separate
    # controlled hinge model. It is never selected by neutral appearance alone.
    angular=large_body_v2.sections(a,new,reference[0])
    poses=large_body_v2.pose_specs(a,new,reference[2])
    before_v2=best
    def v2_measure(x):
        return dict(envelope=large_body_v2.describe(x,angular),pose=large_body_v2.pose_metrics(x,a,poses))
    def v2_choose(old,newm):
        prev,cur=old['envelope'],newm['envelope']
        if not prev or prev.keys()!=cur.keys():return False
        for n in prev:
            if abs(cur[n]['mean']-prev[n]['mean'])>.04:return False
            if any(cur[n][k]>prev[n][k]+.025 for k in ('peak','notch','worst')):return False
        p,q=old['pose'],newm['pose']
        if not p or p.keys()!=q.keys():return False
        # Pose regressions cannot be hidden by aggregate neutral scores.
        if any(q[n][k]>p[n][k]+.025 for n in p for k in ('compression','shape')):return False
        envelope=lambda m:sum(v['peak']+v['notch']+.5*v['worst'] for v in m.values())
        bend=lambda m:sum(v['compression']+v['shape'] for v in m.values())
        return envelope(cur)<.96*envelope(prev) or (envelope(cur)<=1.01*envelope(prev) and bend(q)<.95*bend(p))
    before_v2_metrics=v2_measure(best[0])
    v2_current=before_v2_metrics
    if large_body_field.large_body_profiles.soft_mass_request(values*f3) and angular and poses:
        jobs=[('locked',None,0.,None),('neutral',None,.15,None),('pose',None,.50,None),('direct',pre_fit[0],.30,None)]
        if not dense:
            # Isolate a chain family so one elbow cannot hide a knee
            # improvement, and the reverse. Use the current verified seed.
            jobs.extend([('locked_leg',None,0.,'leg'),('locked_arm',None,0.,'arm'),('leg',None,.12,'leg'),('arm',None,.12,'arm'),
                         ('leg_pose',None,.65,'leg'),('arm_pose',None,.65,'arm')])
        for seed_label,source,pw,prefix in jobs:
            if dense and seed_label not in ('neutral','locked'):continue
            seed=best[0] if source is None else source
            cs=angular if prefix is None else {k:v for k,v in angular.items() if k.startswith(prefix)}
            joint_prefix='knee' if prefix=='leg' else 'elbow'
            js=specs(f3) if prefix is None else {k:v for k,v in specs(f3).items() if k.startswith(joint_prefix)}
            ps=poses if prefix is None else {k:v for k,v in poses.items() if k.startswith(joint_prefix)}
            if not cs or not ps:continue
            counts={}
            def reject(reason):counts[reason]=counts.get(reason,0)+1
            try:
                target,coef=large_body_v2.optimize(a,seed,new,protect,seams,cs,js,ps,pose_weight=pw,lock_joints=seed_label.startswith('locked'))
                for amount in (1.,.75,.50,.30,.15):
                    x=seed+(target-seed)*amount
                    if not valid(x):reject('strain');continue
                    method='v2_'+seed_label
                    mm=metrics(x,fit_target,f3,method)
                    if mm is None:reject('target');continue
                    proposal=(x,mm)
                    if choose_balanced(pre_fit,proposal,active,improvement=-.01) is pre_fit:reject('reference');continue
                    if choose_balanced(best,proposal,active,improvement=-.02) is best:reject('neutral_guard');continue
                    vm=v2_measure(x)
                    if not v2_choose(before_v2_metrics,vm) or not v2_choose(v2_current,vm):reject('angular_or_pose');continue
                    candidate=accept(x,fit_target,f3,method)
                    if candidate is None:reject('sample_audit');continue
                    vm=v2_measure(candidate[0])
                    if not v2_choose(before_v2_metrics,vm) or not v2_choose(v2_current,vm):reject('rounded_guard');continue
                    best=candidate;v2_current=vm
                    structural_trials.append(dict(method=method,passed=True,chosen=True,coefficient_fraction=amount,coefficients=coef,metrics=candidate[1],v2=vm))
                    break
                if counts:diagnostics.append(dict(method='v2_'+seed_label,rejections=counts))
            except (ValueError,np.linalg.LinAlgError) as ex:
                diagnostics.append({'method':'v2_'+seed_label,'failure':str(ex)})
    # Pelvis/shoulder junctions need a separate measure: the limb
    # sections cannot observe the branching surface there.
    bridge_specs=large_body_bridge.prepare(a,new,reference[0])
    before_bridge=best
    bridge_reference=large_body_bridge.metrics(best[0],bridge_specs,h)
    if large_body_field.large_body_profiles.soft_mass_request(values*f3):
        for prefix in ('hip','shoulder'):
            seed=best[0]
            try:
                target,coef=large_body_bridge.optimize(a,seed,new,protect,seams,bridge_specs,prefix)
                if not coef:continue
                for amount in (1.,.75,.50,.25):
                    x=seed+(target-seed)*amount
                    if not valid(x):continue
                    bm=large_body_bridge.metrics(x,bridge_specs,h)
                    if bm.keys()!=bridge_reference.keys():continue
                    names=[n for n in bm if n.startswith(prefix)]
                    if not names:continue
                    score=lambda m:sum(m[n]['p95']+.5*m[n]['worst'] for n in names)
                    old_bridge=large_body_bridge.metrics(seed,bridge_specs,h)
                    if score(bm)>=.94*score(old_bridge):continue
                    if any(bm[n][k]>bridge_reference[n][k]+.012 for n in bm for k in ('p95','worst')):continue
                    method='bridge_'+prefix
                    mm=metrics(x,fit_target,f3,method)
                    if mm is None:continue
                    # Local junction candidates must preserve limb envelope,
                    # shape request, strain and pose. Require actual bridge
                    # improvement rather than a change in an unrelated score.
                    if choose_balanced(pre_fit,(x,mm),active,improvement=-.01) is pre_fit:continue
                    if choose_balanced(best,(x,mm),active,improvement=-.015) is best:continue
                    vm=v2_measure(x);pv=v2_measure(seed)
                    if vm['pose'].keys()!=pv['pose'].keys() or vm['envelope'].keys()!=pv['envelope'].keys():continue
                    if any(vm['pose'][n][k]>pv['pose'][n][k]+.012 for n in pv['pose'] for k in ('compression','shape')):continue
                    if any(vm['envelope'][n][k]>pv['envelope'][n][k]+.012 for n in pv['envelope'] for k in ('peak','notch','worst')):continue
                    candidate=accept(x,fit_target,f3,method)
                    if candidate is None:continue
                    best=candidate
                    structural_trials.append(dict(method=method,passed=True,chosen=True,coefficient_fraction=amount,coefficients=coef,metrics=candidate[1],bridge=bm))
                    break
            except (ValueError,np.linalg.LinAlgError) as ex:
                diagnostics.append({'method':'bridge_'+prefix,'failure':str(ex)})
    # Ordinary side expansion used to miss the junction pass entirely. Audit
    # a lateral-only field against the same verified geometry and factors.
    hip,leg=(values*f3)[[3,6]]
    if hip >= .18 and hip-leg >= .12 and all('hip_'+str(i) in bridge_reference for i in range(2)):
        seed=best[0]
        lateral=large_body_bridge.lateral_transition(a,seed,new,hip,leg,protect,seams)
        try:
            bridge,_=large_body_bridge.optimize(a,seed,new,protect,seams,bridge_specs,'hip')
        except (ValueError,np.linalg.LinAlgError):
            bridge=seed
        proposal=seed+.30*(bridge-seed)+.65*(lateral-seed)
        # One local gradient step on displacement, not the source surface.
        # Pin originally static vertices and all seam batches with a fixed member.
        zone=np.abs(z-new['levels'][0])/h
        w=large_body_field.quintic((.135-zone)/.055)*(1-new['arm'])
        # Reserve extra distortion margin along the branching inner seam.
        e,length,_,_=reference
        stretched=np.linalg.norm(seed[e[:,0]]-seed[e[:,1]],axis=1)/length
        # Use the same medial exclusion on both sides. Triangle diagonals
        # are not necessarily mirrored, even on a perfectly symmetric body.
        medial=np.abs(a[:,0]-new['plane'])/h
        w*=large_body_field.quintic((medial-.027)/.025)
        pins=np.unique(e[(stretched>1.86)|(stretched<.45)])
        w[pins]=0
        mobile=(~fixed)&np.any(seed!=a,axis=1)&(w>0)
        d=proposal-a
        proposal=final_solver.share_correction(seed,proposal+.72*w[:,None]*(surface_smooth.average(d,graph)-d),mobile,seams)
        previous=large_body_bridge.metrics(seed,bridge_specs,h)
        for amount in (1.,.75,.5,.25):
            x=(seed+amount*(proposal-seed)).astype(np.float32).astype(float)
            if not valid(x):continue
            bm=large_body_bridge.metrics(x,bridge_specs,h)
            if bm.keys()!=previous.keys():continue
            e,l,t,ar=reference
            def extremes(y):
                edge=np.linalg.norm(y[e[:,0]]-y[e[:,1]],axis=1)/l
                area=triangle_measure(y[t])[0]/ar
                return np.array([edge.max(),-edge.min(),area.max(),-area.min()])
            if np.any(extremes(x)>extremes(seed)+1e-6):continue
            if any(bm[n][k]>previous[n][k]+1e-7 for n in previous for k in ('p95','worst')):continue
            if any(bm[n]['p95']>.94*previous[n]['p95'] for n in previous if n.startswith('hip')):continue
            mm=metrics(x,fit_target,f3,'lateral_transition')
            if mm is None:continue
            if mm['normalized_roughness']>best[1]['normalized_roughness']:continue
            if mm['normalized_transition_p95']>best[1]['normalized_transition_p95']:continue
            if choose_balanced(best,(x,mm),active,improvement=-.015) is best:continue
            if choose_balanced(pre_fit,(x,mm),active,improvement=-.01) is pre_fit:continue
            vm=v2_measure(x);pv=v2_measure(seed)
            if any(vm[k].keys()!=pv[k].keys() for k in pv):continue
            if any(vm[k][n][j]>pv[k][n][j]+.012 for k,keys in [('pose',('compression','shape')),('envelope',('peak','notch','worst'))] for n in pv[k] for j in keys):continue
            candidate=accept(x,fit_target,f3,'lateral_transition')
            if candidate is not None:
                best=candidate
                structural_trials.append(dict(method='lateral_transition',chosen=True,passed=True,coefficient_fraction=amount,bridge=bm))
                break
    # Prioritize actual local crushing, not aggregate silhouette polish.
    # The fixed fit_target and all sampled collision checks remain in force.
    before_integrity=best
    integrity_specs=large_body_integrity.chain_specs(a,new,reference[0])
    surface_specs=large_body_integrity.surface_specs(a,new,reference[2])
    strain_specs=large_body_integrity.triangle_specs(a,new,values*f3,reference[2])
    def integrity_measure(x):
        return dict(sections=large_body_integrity.evaluate(x,integrity_specs),
                    polar=large_body_integrity.polar_measure(x,surface_specs),
                    strain=large_body_integrity.strain_report(x,strain_specs))
    integrity_reference=integrity_measure(best[0])
    def integrity_score(m,region):
        # Real polar rays and independent support envelopes; don't select
        # a candidate that merely moves the defect out of a sampled axis.
        return sum(v['notch99']+v['area95']+.6*v.get('ring95',0.)
                   for field in ('sections','polar') for n,v in m[field].items() if n.startswith(region))
    def integrity_guard(x,mm,im,seed,old_im,region):
        for k in ('sections','polar','strain'):
            if old_im[k].keys()!=im[k].keys() or integrity_reference[k].keys()!=im[k].keys():return False
        for k in ('sections','polar'):
            for n,v in im[k].items():
                old=integrity_reference[k][n];prior=old_im[k][n]
                if not .955<=v['mean_area']/max(old['mean_area'],1e-12)<=1.045:return False
                if any(v[key]>old[key]+.015 or v[key]>prior[key]+.012 for key in ('notch99','area95')):return False
                if k=='polar' and (v['ring95']>old['ring95']+.008 or v['cuts']<.95*old['cuts']):return False
        for n,v in im['strain'].items():
            for key,val in v.items():
                tol=.04 if key.endswith('99') else .025
                if val>integrity_reference['strain'][n][key]+tol or val>old_im['strain'][n][key]+tol:return False
        if integrity_score(im,region)>=.90*integrity_score(old_im,region):return False
        if mm['normalized_roughness']>before_integrity[1]['normalized_roughness']*1.15:return False
        if mm['normalized_transition_p95']>before_integrity[1]['normalized_transition_p95']*1.15:return False
        for field,keys,tol in (('joint_quality',('compression_p95','strain_p95','compression_p99'),.035),
                               ('joint_face_quality',('area_compression_p95','aspect_loss_p95'),.045)):
            for name,refm in before_integrity[1][field].items():
                if name not in mm[field] or any(mm[field][name][k]>refm[k]+tol for k in keys):return False
        for name,refm in before_integrity[1]['prominence'].items():
            if name not in mm['prominence']:return False
            cur=mm['prominence'][name]
            if abs(cur['mean_scale']-refm['mean_scale'])>.035:return False
            if any(cur[k]>refm[k]+.03 for k in ('peak_p95','notch_p95')):return False
        pv=v2_measure(before_integrity[0]);nv=v2_measure(x)
        if pv['pose'].keys()!=nv['pose'].keys():return False
        for name,oldp in pv['pose'].items():
            angle=int(name.rsplit('_',1)[1])
            tol=.035 if front==0 or angle*front>0 else .065
            if any(nv['pose'][name][k]>oldp[k]+tol+1e-6 for k in ('compression','shape')):return False
        return True
    if large_body_field.large_body_profiles.soft_mass_request(values*f3) and integrity_specs and strain_specs and poses:
        for region in ('legs','arms'):
            seed=best[0];old_im=integrity_measure(seed)
            if not any(k.startswith(region) for k in old_im['sections']):continue
            targets=[('polar',large_body_integrity.polar_restore(a,seed,new,surface_specs,protect,seams,region)),
                     ('radius',large_body_integrity.restore(a,seed,new,integrity_specs,protect,seams,region))]
            if not dense:
                targets.append(('redistribute',large_body_integrity.restore(a,seed,new,integrity_specs,protect,seams,region,mode='redistribute')))
            chosen=None;chosen_score=integrity_score(old_im,region)
            for label,target in targets:
                if np.max(np.linalg.norm(target-seed,axis=1))<1e-8:continue
                try:
                    # Evaluate the direct target and the independently
                    # constrained continuous field. A candidate may never
                    # be its own requested target in the quality audit.
                    fitted,coef=large_body_integrity.constrained_restore(a,seed,new,integrity_specs,protect,seams,region,strain_specs,poses,front=front,target=target)
                    for kind,proposal,coeff in (('direct',target,[]),('fit',fitted,coef)):
                        for amount in (1.,.75,.5):
                            x=(seed+(proposal-seed)*amount).astype(np.float32).astype(float)
                            if not valid(x):continue
                            method='anti_crush_'+region+'_'+label+'_'+kind
                            mm=metrics(x,fit_target,f3,method)
                            if mm is None:continue
                            im=integrity_measure(x)
                            sc=integrity_score(im,region)
                            if sc>=chosen_score or not integrity_guard(x,mm,im,seed,old_im,region):continue
                            candidate=accept(x,fit_target,f3,method)
                            if candidate is None:continue
                            chosen=candidate;chosen_score=sc
                            structural_trials.append(dict(method=method,passed=True,chosen=True,coefficient_fraction=amount,coefficients=coeff,metrics=candidate[1],integrity=im))
                            break
                except (ValueError,np.linalg.LinAlgError) as ex:
                    diagnostics.append(dict(method='anti_crush_'+region+'_'+label,failure=str(ex)))
            if chosen is not None:best=chosen
    # A second broad-ring restoration pass is justified only where a
    # substantial localized notch remains after the first audited pass.
    # Keep the original integrity reference fixed to avoid cumulative drift.
    if not dense and large_body_field.large_body_profiles.soft_mass_request(values*f3) and surface_specs and strain_specs and poses:
        for region in ('legs','arms'):
            seed=best[0];prior=integrity_measure(seed)
            if integrity_score(prior,region)<.20:continue
            winner=None;winner_score=integrity_score(prior,region)
            for width,axial in ((.085,.35),(.105,.65),(.125,.9)):
                try:
                    target=large_body_integrity.polar_restore(a,seed,new,surface_specs,protect,seams,region,width=width,axial=axial)
                    fitted,coef=large_body_integrity.constrained_restore(
                        a,seed,new,integrity_specs,protect,seams,region,strain_specs,poses,
                        front=front,pose_tol=.01,target=target,reverse_tol=.01,strain_tol=(.015,.02))
                    for amount in (1.,.75,.50):
                        x=(seed+(fitted-seed)*amount).astype(np.float32).astype(float)
                        if not valid(x):continue
                        method='anti_crush_refine_'+region
                        mm=metrics(x,fit_target,f3,method)
                        if mm is None:continue
                        im=integrity_measure(x);score=integrity_score(im,region)
                        if score>=winner_score or not integrity_guard(x,mm,im,seed,prior,region):continue
                        candidate=accept(x,fit_target,f3,method)
                        if candidate is None:continue
                        winner=candidate;winner_score=score
                        structural_trials.append(dict(method=method,passed=True,chosen=True,ring_width=width,coefficient_fraction=amount,coefficients=coef,metrics=candidate[1],integrity=im))
                        break
                except (ValueError,np.linalg.LinAlgError) as ex:
                    diagnostics.append(dict(method='anti_crush_refine_'+region,failure=str(ex)))
            if winner is not None:best=winner
    # Vertex redistribution on the actual accepted surface is distinct
    # from radial reconstruction. Improve posed triangle compactness while
    # retaining shape and the independently established request reference.
    before_redistribute=best
    pose_reference=large_body_v2.pose_metrics(a,a,poses)
    pose_before_redistribute=large_body_v2.pose_metrics(best[0],a,poses)
    def pose_excess(m,region):
        return sum(max(0.,v[k]-pose_reference[n][k])
                   for n,v in m.items() if n.startswith(region) and n in pose_reference
                   and (front==0 or int(n.rsplit('_',1)[1])*front>0)
                   for k in ('compression','shape'))
    if large_body_field.large_body_profiles.soft_mass_request(values*f3) and poses:
        for region in ('knee','elbow'):
            seed=best[0];pm=large_body_v2.pose_metrics(seed,a,poses);im=integrity_measure(seed)
            js={k:v for k,v in specs(f3).items() if k.startswith(region)}
            ps={k:v for k,v in poses.items() if k.startswith(region)}
            if not js or not ps or pose_excess(pm,region)<.03:continue
            winner=None;winner_score=pose_excess(pm,region);counts={}
            def reject(reason):counts[reason]=counts.get(reason,0)+1
            for weight in (.45,.85,1.5):
                try:
                    target=large_body_redistribute.optimize(a,seed,reference[2],js,ps,protect,seams,h,front,weight,iterations=15)
                    def proposals():
                        yield 'surface',target,[]
                        if winner is None and weight==.85 and not dense:
                            chain='legs' if region=='knee' else 'arms'
                            for objective in (4.,0.):
                                fitted,coef=large_body_integrity.constrained_restore(
                                    a,seed,new,integrity_specs,protect,seams,chain,strain_specs,poses,
                                    front=front,pose_tol=.01,target=target,reverse_tol=.01,strain_tol=(.02,.02),pose_objective=objective)
                                yield 'objective' if objective else 'constrained',fitted,coef
                                if winner is not None:break
                    for kind,proposal,coef in proposals():
                        for amount in (1.,.75,.50,.30):
                            x=(seed+(proposal-seed)*amount).astype(np.float32).astype(float)
                            method='surface_redistribute_'+region+('_'+kind if kind!='surface' else '')
                            if not valid(x):reject('strain');continue
                            mm=metrics(x,fit_target,f3,method)
                            if mm is None:reject('target');continue
                            pv=large_body_v2.pose_metrics(x,a,poses)
                            if pv.keys()!=pm.keys():reject('coverage');continue
                            score=pose_excess(pv,region)
                            if score>=min(.96*pose_excess(pm,region),winner_score):reject('pose_objective');continue
                            if any(pv[n][k]>pm[n][k]+.015 for n in pm for k in ('compression','shape')):reject('local_pose');continue
                            if any(pv[n][k]>pose_before_redistribute[n][k]+.02 for n in pm for k in ('compression','shape')):reject('cumulative_pose');continue
                            nm=integrity_measure(x)
                            if any(nm[k].keys()!=im[k].keys() for k in nm):reject('integrity_coverage');continue
                            if any(nm[k][n][v]>im[k][n][v]+.012 for k in ('sections','polar') for n in im[k] for v in ('notch99','area95')):reject('notch');continue
                            if any(abs(nm[k][n]['mean_area']/max(im[k][n]['mean_area'],1e-12)-1)>.02 for k in ('sections','polar') for n in im[k]):reject('area');continue
                            if any(nm['strain'][n][k]>im['strain'][n][k]+.025 for n in im['strain'] for k in im['strain'][n]):reject('principal_strain');continue
                            if mm['normalized_roughness']>best[1]['normalized_roughness']*1.12:reject('roughness');continue
                            if mm['normalized_transition_p95']>best[1]['normalized_transition_p95']*1.12:reject('transition');continue
                            if choose_balanced(best,(x,mm),active,improvement=-.025) is best:reject('neutral_guard');continue
                            candidate=accept(x,fit_target,f3,method)
                            if candidate is None:reject('sample_audit');continue
                            winner=candidate;winner_score=score
                            structural_trials.append(dict(method=method,passed=True,chosen=True,pose_weight=weight,coefficient_fraction=amount,coefficients=coef,metrics=candidate[1],pose_before=pm,pose_after=pv))
                            break
                except (ValueError,np.linalg.LinAlgError) as ex:
                    diagnostics.append(dict(method='surface_redistribute_'+region,failure=str(ex)))
            if counts:diagnostics.append(dict(method='surface_redistribute_'+region,rejections=counts))
            if winner is not None:best=winner
    before_pair=best
    if large_body_field.large_body_profiles.soft_mass_request(values*f3):
        seed,prior=best
        indices=[]
        paired=paired_displacement(a,seed,fit_target,new,reference[0],fixed,seams,indices)
        if paired is not None:
            # One bounded gradient step only on changed displacement pairs.
            # Do not blur rest positions, stationary vertices or head detail.
            active_pair=(np.linalg.norm(paired-seed,axis=1)>1.e-7*h)&(z<old['k'][-1])
            delta=paired-a
            grad=surface_smooth.average(delta,graph)-delta
            size=np.maximum(np.linalg.norm(grad,axis=1),1e-12)
            opp=indices[0]
            mobile=np.any(seed!=a,axis=1)&(z<old['k'][-1])
            mobile=mobile&mobile[opp]
            active_pair=active_pair&active_pair[opp]&mobile
            paired+=grad*(active_pair*np.minimum(.08,.00008*h/size))[:,None]
            paired=paired_elbow_step(a,paired,opp,poses,front,h,mobile)
            candidate=accept(paired,fit_target,f3,prior['method']+'_paired')
            if candidate is not None:
                y,mm=candidate
                im=integrity_measure(seed);nm=integrity_measure(y)
                pm=large_body_v2.pose_metrics(seed,a,poses);pv=large_body_v2.pose_metrics(y,a,poses)
                keep=(mm['normalized_roughness']<=prior['normalized_roughness'] and
                      mm['normalized_transition_p95']<=prior['normalized_transition_p95'] and
                      np.linalg.norm(y-fit_target)<=np.linalg.norm(seed-fit_target) and
                      pv.keys()==pm.keys() and all(pv[n][k]<=pm[n][k]+.015 for n in pm for k in ('compression','shape')) and
                      all(nm[k].keys()==im[k].keys() for k in im) and
                      all(nm[k][n][v]<=im[k][n][v]+.012 for k in ('sections','polar') for n in im[k] for v in ('notch99','area95')) and
                      all(nm['strain'][n][k]<=im['strain'][n][k]+.025 for n in im['strain'] for k in im['strain'][n]))
                if keep:best=candidate
                structural_trials.append(dict(method='paired_displacement',passed=True,chosen=bool(keep),metrics=mm))
    x,m=best
    ok,reason=audit(x,full_query)
    if not ok:
        # A failed full-BVH check of the new candidate must not discard the
        # original winner; it can be better than the legacy reference.
        fallback=None
        for previous in (before_pair,before_redistribute,before_integrity,before_bridge,before_v2,pre_fit,previous_engine,verified_winner,baseline):
            if previous is None or previous is best:continue
            if audit(previous[0],full_query)[0]:
                fallback=previous;break
        if fallback is None:raise ValueError('대폭 체형 최종 전체 BVH 실패 '+str(reason))
        x,m=fallback
    m=dict(m,clearance_pose=clearance_info if m['factor']>=.999 else None,pose_reference=pose_reference,pose_before_redistribute=pose_before_redistribute,anti_crush_before=integrity_reference,anti_crush=integrity_measure(x),bridge=large_body_bridge.metrics(x,bridge_specs,h),bridge_before=bridge_reference,v2=v2_measure(x),v2_before=before_v2_metrics,fit_target_error_mm=float(np.sqrt(np.mean(np.sum((x-fit_target)**2,axis=1)))*1000),source_prominence=prominence_metrics(a,chain_profiles),source_exact_prominence=large_body_fit.cut_metrics(a,exact_sections),structural_trials=structural_trials,pre_fit=pre_fit[1],previous_engine=previous_engine[1],reference=None if baseline is None else baseline[1],attempts=attempts,query_calls=calls,checked_weights=list(SAMPLES),rejected=diagnostics)
    return x,m
