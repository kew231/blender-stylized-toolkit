"""V2 material-section and pose-aware field optimization.

The source topology is immutable. Signed support distances in 32 directions
describe the section envelope (not interior concavities). A continuous
angular/longitudinal field changes it; no per-vertex mesh smoothing.
Pose metrics use a controlled single-hinge dual-quaternion proxy, not an
artist rig. Native Blender armature validation remains independent.
"""
import numpy as np
from . import large_body_field as field, large_body_fit as fit, final_solver

def sections(base,plan,edges,directions=32):
    out={}
    for name,(u,v,cuts) in fit.cut_specs(base,plan,edges).items():
        theta=np.arange(directions)*2*np.pi/directions
        axes=np.cos(theta)[:,None]*u+np.sin(theta)[:,None]*v
        rows=[]
        for c in cuts:
            if c is None:rows.append(None);continue
            ids,t,_=c
            p=base[ids[:,0]]*(1-t[:,None])+base[ids[:,1]]*t[:,None]
            # Paired directions make width recoverable but retain asymmetric
            # front/back support relative to the section centroid.
            center=p.mean(axis=0)
            values=np.percentile((p-center) @ axes.T,98,axis=0)
            rows.append((ids,t,np.maximum(values,1e-9)))
        out[name]=(axes,rows)
    return out

def supports(x,axes,cut,b=None):
    ids,t,_=cut
    p=x[ids[:,0]]*(1-t[:,None])+x[ids[:,1]]*t[:,None]
    p-=p.mean(axis=0);proj=p @ axes.T
    index=np.argsort(proj,axis=0);loc=.98*(len(p)-1)
    l=int(loc);h=min(l+1,len(p)-1);f=loc-l
    k=np.arange(len(axes));i=index[l,k];j=index[h,k]
    values=(1-f)*proj[i,k]+f*proj[j,k]
    if b is None:return values,None
    pb=b[ids[:,0]]*(1-t[:,None,None])+b[ids[:,1]]*t[:,None,None]
    pb-=pb.mean(axis=0)
    derivative=np.einsum('di,dip->dp',axes,(1-f)*pb[i]+f*pb[j])
    return values,derivative

def describe(x,specs):
    out={}
    for name,(axes,cuts) in specs.items():
        values=[];rest=[]
        for c in cuts:
            if c is None:values.append(np.full(len(axes),np.nan));rest.append(np.full(len(axes),np.nan));continue
            values.append(supports(x,axes,c)[0]);rest.append(c[2])
        values=np.array(values);rest=np.array(rest)
        scale=np.maximum(np.nanmedian(rest,axis=0),1e-9)
        norm=values/scale;d=norm[2:-2]-.5*(norm[:-4]+norm[4:])
        if not np.isfinite(d).any():continue
        out[name]=dict(peak=float(np.nanpercentile(np.maximum(d,0),95)),
                       notch=float(np.nanpercentile(np.maximum(-d,0),95)),
                       worst=float(np.nanpercentile(np.abs(d),99)),
                       mean=float(np.nanmean(values/rest)))
    return out

def rows(x,b,specs):
    rr=[];jj=[];mm=[];mv=[]
    for axes,cuts in specs.values():
        values=[];jac=[];rest=[]
        for c in cuts:
            if c is None:
                values.append(np.full(len(axes),np.nan));rest.append(np.full(len(axes),np.nan));jac.append(np.zeros((len(axes),b.shape[2])));continue
            y,j=supports(x,axes,c,b);values.append(y);jac.append(j);rest.append(c[2])
        values=np.array(values);jac=np.array(jac);rest=np.array(rest)
        scale=np.maximum(np.nanmedian(rest,axis=0),1e-9)
        good=np.isfinite(values).all(axis=1)
        if good.sum()<5:continue
        for i in range(2,len(cuts)-2):
            if not (good[i-2] and good[i] and good[i+2]):continue
            rr.extend((values[i]-.5*(values[i-2]+values[i+2]))/scale)
            jj.extend((jac[i]-.5*(jac[i-2]+jac[i+2]))/scale[:,None])
        mm.extend(np.mean(jac[good]/rest[good,:,None],axis=0))
        mv.extend(np.mean(values[good]/rest[good],axis=0))
    return np.asarray(jj),np.asarray(rr),np.asarray(mm),np.asarray(mv)

def angular_basis(base,plan,region,protect,seams):
    a=np.asarray(base,float);n=len(a);out=None
    for p,j,q,mask in plan[region]:
        if region=='legs':
            length=p[2]-q[2]
            if length<1e-8:continue
            t=(a[:,2]-q[2])/length;at=(j[2]-q[2])/length
            center=field.measured_leg_center(a,p,j,q,mask)
            rad=np.column_stack((a[:,:2]-center,np.zeros(n)))
            u=np.array([1.,0.,0.]);v=np.array([0.,1.,0.]);axis=np.array([0.,0.,1.])
        else:
            axis=q-p;length=np.linalg.norm(axis)
            if length<1e-8:continue
            axis/=length;t=(a-p)@axis/length;at=float((j-p)@axis/length)
            if not .12<at<.88:continue
            path=np.clip(t,0.,1.)*length
            center=np.column_stack([field.centerline(path,[0.,at*length,length],[p[i],j[i],q[i]]) for i in range(3)])
            rad=a-center;rad-=(rad@axis)[:,None]*axis
            v=np.array([0.,1.,0.]);v-=axis*np.dot(v,axis);v/=max(np.linalg.norm(v),1e-12);u=np.cross(axis,v)
        if not .12<at<.88:continue
        gate=field.quintic(t/.16)*field.quintic((1-t)/.16)*np.clip(mask,0.,1.)
        # Align opposite limbs to the same outward coordinate.
        sign=1 if p[0]>=plan.get('plane',0.) else -1
        angle=np.arctan2(rad@v,sign*(rad@u))
        knots=np.linspace(.12,.88,7)
        w=np.exp(-.5*((t[:,None]-knots)/.13)**2)
        w/=np.maximum(w.sum(axis=1),1e-15)[:,None];w*=gate[:,None]
        modes=[np.ones(n),np.cos(angle),np.sin(angle),np.cos(2*angle),np.sin(2*angle)]
        b=[rad*(w[:,i]*m)[:,None] for m in modes for i in range(len(knots))]
        # Axial shear around the actual joint, with opposite anterior and
        # posterior modes. The center landmark is not translated.
        joint_gate=np.exp(-.5*((t-at)/.105)**2)*gate
        axial=length*(t-at)*joint_gate
        b.extend(axial[:,None]*axis*m[:,None] for m in modes[:3])
        block=np.stack(b,axis=2);out=block if out is None else out+block
    if out is None:return np.empty((n,3,0))
    for i in range(out.shape[2]):
        out[:,:,i]=final_solver.share_correction(np.zeros_like(a),out[:,:,i],np.asarray(protect)<=1e-8,seams)
    return out

def pose_specs(base,plan,triangles):
    out={};a=np.asarray(base,float);tri=np.asarray(triangles,int)
    for region,label in (('legs','knee'),('arms','elbow')):
        for i,(p,j,q,mask) in enumerate(plan[region]):
            axis=q-j;length=np.linalg.norm(axis)
            if length<1e-8:continue
            axis/=length
            t=(a-j)@axis
            # Do not accidentally include a distal joint in the test band.
            band=.18*min(length,np.linalg.norm(j-p))
            eligible=(np.abs(t)<band)&(np.linalg.norm(a-j,axis=1)<2.5*band)&(mask>.65)
            tris=tri[np.all(eligible[tri],axis=1)]
            if len(tris)<8:continue
            if len(tris)>900:tris=tris[np.linspace(0,len(tris)-1,900,dtype=int)]
            ids=np.unique(tris);local=np.searchsorted(ids,tris)
            width=.12*length
            w=field.quintic((t[ids]+width)/(2*width))*np.clip(mask[ids],0.,1.)
            near=np.flatnonzero(mask>.7)
            if len(near)<8:continue
            dist=np.linalg.norm(a[near]-j,axis=1);near=near[np.argsort(dist)[:min(64,len(near))]]
            d=np.linalg.norm(a[near]-j,axis=1);pw=np.exp(-(d/max(.035*plan['h'],1e-8))**2);pw/=max(pw.sum(),1e-15)
            bend=np.cross(axis,np.array([0.,1. if label=='elbow' else -1.,0.]))
            norm=np.linalg.norm(bend)
            if norm<1e-8:continue
            out[label+'_'+str(i)]=(ids,local,w,j,near,pw,bend/norm)
    return out

def pose(x,a,spec,angle,b=None):
    ids,tri,w,j,near,pw,axis=spec
    pivot=j+np.sum((x[near]-a[near])*pw[:,None],axis=0)
    # Normalized dual-quaternion blend of identity and a rotation around
    # the shared pivot, equivalent to a weighted half-angle rotation.
    half=np.deg2rad(angle)*.5
    theta=2*np.arctan2(w*np.sin(half),1-w+w*np.cos(half))
    c=np.cos(theta);s=np.sin(theta);v=x[ids]-pivot
    y=pivot+c[:,None]*v+s[:,None]*np.cross(axis,v)+(1-c)[:,None]*(v@axis)[:,None]*axis
    if b is None:return y[tri],None
    bp=np.einsum('i,ijk->jk',pw,b[near]);bv=b[ids]-bp
    cross=np.cross(axis,bv.transpose(0,2,1)).transpose(0,2,1)
    along=np.einsum('i,nip->np',axis,bv)
    jac=bp+c[:,None,None]*bv+s[:,None,None]*cross+(1-c)[:,None,None]*axis[None,:,None]*along[:,None,:]
    return y[tri],jac[tri]

def triangle(p):
    u=p[:,1]-p[:,0];v=p[:,2]-p[:,0]
    area=np.linalg.norm(np.cross(u,v),axis=1)
    den=np.sum(u*u+v*v+(v-u)**2,axis=1)
    return area,2*np.sqrt(3)*area/np.maximum(den,1e-30)

def pose_metrics(x,a,specs):
    out={}
    for name,spec in specs.items():
        ids,tri,*_=spec;area,compact=triangle(x[ids][tri])
        good=(area>1e-15)&(compact>1e-8)
        if good.sum()<8:continue
        for angle in (-120,-90,-45,45,90,120):
            p,_=pose(x,a,spec,angle);ar,qu=triangle(p)
            out[name+'_'+str(angle)]=dict(compression=float(np.percentile(np.maximum(-np.log(np.maximum(ar[good]/area[good],1e-12)),0),95)),shape=float(np.percentile(np.maximum(-np.log(np.maximum(qu[good]/compact[good],1e-12)),0),95)))
    return out

def pose_rows(x,a,b,specs):
    rr=[];jj=[]
    # Differentiate log triangle area analytically. Relative to the
    # neutral candidate, so merely inflating the entire limb does not help.
    def area_jac(p,j):
        u=p[:,1]-p[:,0];v=p[:,2]-p[:,0];du=j[:,1]-j[:,0];dv=j[:,2]-j[:,0]
        cr=np.cross(u,v);area=np.linalg.norm(cr,axis=1)
        dc=np.cross(du.transpose(0,2,1),v[:,None,:])+np.cross(u[:,None,:],dv.transpose(0,2,1))
        derivative=np.einsum('ni,npi->np',cr,dc)/np.maximum(area**2,1e-30)[:,None]
        den=np.sum(u*u+v*v+(v-u)**2,axis=1)
        dden=2*(np.einsum('ni,nip->np',u,du)+np.einsum('ni,nip->np',v,dv)+np.einsum('ni,nip->np',v-u,dv-du))
        compact=2*np.sqrt(3)*area/np.maximum(den,1e-30)
        return area,derivative,compact,derivative-dden/np.maximum(den,1e-30)[:,None]
    for spec in specs.values():
        ids,tri,*_=spec
        ar0,j0,q0,k0=area_jac(x[ids][tri],b[ids][tri])
        for angle in (-120,-90,90,120):
            p,j=pose(x,a,spec,angle,b);ar,d,q,k=area_jac(p,j)
            for neutral,bent,jn,jb,threshold in ((ar0,ar,j0,d,.15),(q0,q,k0,k,.10)):
                r=np.log(np.maximum(bent/np.maximum(neutral,1e-30),1e-12))
                good=(neutral>1e-15)&(bent>1e-15)&(r<-threshold)
                if not good.any():continue
                w=np.sqrt(np.minimum(-r[good],2.))/np.sqrt(len(r))
                rr.extend((r[good]+threshold)*w);jj.extend((jb[good]-jn[good])*w[:,None])
    return np.asarray(jj).reshape(-1,b.shape[2]),np.asarray(rr)

def locked_basis(a,plan,region,protect,seams,poses):
    """Leave evaluated hinge triangles and their pivot samples exactly fixed.
    The rest-coordinate taper spans a broad axial zone outside those
    landmarks, so adjacent muscle profiles can improve independently.
    This is a silhouette candidate, not a fix for the locked joint itself.
    """
    b=angular_basis(a,plan,region,protect,seams)
    gate=np.ones(len(a));locked=np.zeros(len(a),bool)
    prefix='knee' if region=='legs' else 'elbow'
    for i,(p,j,q,mask) in enumerate(plan[region]):
        spec=poses.get(prefix+'_'+str(i))
        if spec is None:continue
        ids,_,_,_,near,_,_=spec;idx=np.r_[ids,near];locked[idx]=True
        axis=q-j;length=np.linalg.norm(axis)
        if length<1e-8:continue
        axis/=length;t=(a-j)@axis
        lo=t[idx].min();hi=t[idx].max()
        gap=np.maximum(lo-t,t-hi)
        taper=field.quintic(gap/(.025*plan['h']))
        gate=np.minimum(gate,1-np.clip(mask,0,1)*(1-taper))
    gate[locked]=0.
    b*=gate[:,None,None]
    movable=(np.asarray(protect)<=1e-8)&~locked
    for i in range(b.shape[2]):
        b[:,:,i]=final_solver.share_correction(np.zeros_like(a),b[:,:,i],movable,seams)
    return b

def optimize(a,seed,plan,protect,seams,section_specs,joint_specs,poses,pose_weight=.25,lock_joints=False):
    result=seed.copy();report={}
    for region,prefix,joint_prefix in (('legs','leg','knee'),('arms','arm','elbow')):
        cs={k:v for k,v in section_specs.items() if k.startswith(prefix)}
        js={k:v for k,v in joint_specs.items() if k.startswith(joint_prefix)}
        ps={k:v for k,v in poses.items() if k.startswith(joint_prefix)}
        if not cs or not js:continue
        b=locked_basis(a,plan,region,protect,seams,poses) if lock_joints else angular_basis(a,plan,region,protect,seams);n=b.shape[2]
        if not n:continue
        start=result.copy();coef=np.zeros(n);_,_,_,mean0=rows(start,b,cs)
        bound=np.r_[np.full(7,.25),np.full(28,.14),np.full(3,.35)]
        for _ in range(4):
            x=start+np.einsum('ijk,k->ij',b,coef)
            j,r,m,mean=rows(x,b,cs)
            if not len(j):break
            e,er=fit.strain_rows(x,b,js)
            pj,pr=pose_rows(x,a,b,ps) if pose_weight>0 and not lock_joints else (np.empty((0,n)),np.empty(0))
            w=np.sqrt(1+3*np.minimum(np.abs(r)/max(np.median(np.abs(r)),.025),3))/np.sqrt(len(r))
            mw=4/np.sqrt(max(len(mean),1));reg=.045
            mat=np.concatenate((j*w[:,None],e*.30,pj*pose_weight,m*mw,np.eye(n)*reg))
            rhs=-np.concatenate((r*w,er*.30,pr*pose_weight,(mean-mean0)*mw,coef*reg))
            delta=np.linalg.lstsq(mat,rhs,rcond=1e-6)[0]
            coef=np.clip(coef+.7*delta,-bound,bound)
        result=start+np.einsum('ijk,k->ij',b,coef);report[region]=coef.tolist()
    return final_solver.share_correction(a,result,np.asarray(protect)<=1e-8,seams),report
