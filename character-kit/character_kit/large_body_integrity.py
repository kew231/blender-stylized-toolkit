"""Anti-crush anatomical fields and independent local strain measurements.

Material cuts follow the original triangle correspondence. Polar envelopes
are measured only on closed, sufficiently star-shaped sections. Candidate
geometry remains topology preserving. Controlled hinge measurements are
not a substitute for validation of an artist's own rig.
"""
import numpy as np
from . import large_body_field as field, final_solver, large_body_v2 as v2

def chain_specs(base,plan,edges):
    a=np.asarray(base,float);e=np.asarray(edges,int);out={}
    for region in ('legs','arms'):
        for i,(p,j,q,mask) in enumerate(plan[region]):
            if region=='legs':
                axis=np.array([0.,0.,1.]);origin=q;length=p[2]-q[2]
                u=np.array([1.,0.,0.]);v=np.array([0.,1.,0.])
            else:
                axis=q-p;length=np.linalg.norm(axis);origin=p
                if length<=1e-8:continue
                axis=axis/length;v=np.array([0.,1.,0.]);v-=axis*np.dot(v,axis)
                if np.linalg.norm(v)<1e-8:continue
                v/=np.linalg.norm(v);u=np.cross(axis,v)
            if length<=1e-8:continue
            t=(a-origin) @ axis/length;joint=float((j-origin) @ axis/length)
            if not .15<joint<.85:continue
            ee=e[np.min(mask[e],axis=1)>.75];ts=t[ee]
            positions=[];cuts=[]
            for c in np.linspace(.10,.92,61):
                hit=(ts.min(axis=1)<=c)&(ts.max(axis=1)>c)
                ids=ee[hit];qq=ts[hit]
                if len(ids)<8:continue
                f=(c-qq[:,0])/(qq[:,1]-qq[:,0]);positions.append(c);cuts.append((ids,f))
            if len(cuts)>=25:out[region+'_'+str(i)]=(t,mask,axis,u,v,joint,np.array(positions),cuts,length)
    return out

def samples(x,spec):
    _,_,axis,u,v,_,pos,cuts,_=spec
    centers=[];radii=[]
    axes=np.array([u,v]);dirs=np.cos(np.arange(16)*np.pi/8)[:,None]*u+np.sin(np.arange(16)*np.pi/8)[:,None]*v
    for ids,f in cuts:
        p=x[ids[:,0]]*(1-f[:,None])+x[ids[:,1]]*f[:,None]
        uv=np.percentile(p @ axes.T,[2,98],axis=0);mid=uv.mean(axis=0)
        center=mid[0]*u+mid[1]*v+np.median(p @ axis)*axis
        centers.append(center);radii.append(np.percentile((p-center) @ dirs.T,98,axis=0))
    return np.asarray(centers),np.maximum(np.asarray(radii),1e-8)

def trend(pos,values,width=.10):
    d=pos[None,:]-pos[:,None];w=np.exp(-.5*(d/width)**2)
    sw=w.sum(1);sx=(w*d).sum(1);sxx=(w*d*d).sum(1)
    return (sxx[:,None]*(w @ values)-sx[:,None]*((w*d) @ values))/np.maximum((sw*sxx-sx*sx)[:,None],1e-12)

def targets(x,spec,mode="fill",balance=.75):
    _,_,_,_,_,joint,pos,_,_=spec
    centers,radii=samples(x,spec)
    broad=trend(pos,radii,.095)
    gate=np.exp(-.5*((pos-joint)/.155)**4)
    deficit=np.maximum(broad-radii,0.)
    desired=radii+np.minimum(1.6*deficit,.28*radii)*gate[:,None]
    if mode=="redistribute":
        change=(broad-radii)*gate[:,None]
        raw=np.clip(1.65*np.where(change>0,balance*change,change)/radii,-.18,.24)
        mass=(radii[:,0]+radii[:,8])*(radii[:,4]+radii[:,12])
        w=field.quintic((pos-pos[0])/.10)*field.quintic((pos[-1]-pos)/.10)*(1-gate)
        err=np.sum(mass*np.mean(raw,axis=1))/np.maximum(np.sum(mass*w),1e-12)
        raw-=np.clip(err,-.06,.06)*w[:,None]
        return centers,radii,np.clip(trend(pos,raw,.025),-.18,.28)
    return centers,radii,np.clip(trend(pos,desired/radii-1,.025),0,.28)

def evaluate(x,specs):
    out={}
    for name,spec in specs.items():
        _,_,_,_,_,j,pos,_,_=spec
        _,r=samples(x,spec);broad=trend(pos,r,.095);use=np.abs(pos-j)<.18
        if use.sum()<6:continue
        bad=np.maximum(1-r/np.maximum(broad,1e-8),0.)[use]
        area=np.pi*.25*(r[:,0]+r[:,8])*(r[:,4]+r[:,12])
        at=trend(pos,area[:,None],.095)[:,0]
        deficit=np.maximum(1-area/np.maximum(at,1e-12),0.)[use]
        out[name]=dict(notch95=float(np.percentile(bad,95)),notch99=float(np.percentile(bad,99)),
                       area95=float(np.percentile(deficit,95)),mean_area=float(np.mean(area)))
    return out

def restore(base,seed,plan,specs,protect,seams,region,amount=1.,directional=(1.,1.),mode="fill",balance=.75):
    a=np.asarray(base,float);x=np.asarray(seed,float);correction=np.zeros_like(x)
    for name,spec in specs.items():
        if not name.startswith(region):continue
        t,mask,axis,u,v,joint,pos,cuts,length=spec
        center,radii,gain=targets(x,spec,mode,balance)
        c=np.column_stack([field.centerline(np.clip(t,pos[0],pos[-1]),pos,center[:,i]) for i in range(3)])
        radial=x-c;xx=radial @ u;yy=radial @ v
        angle=np.arctan2(yy,xx)%(2*np.pi);ind=angle/(np.pi/8);lo=np.floor(ind).astype(int)%16;frac=ind-np.floor(ind)
        gains=np.column_stack([np.interp(t,pos,gain[:,i]) for i in range(16)])
        ids=np.arange(len(a));g=(1-frac)*gains[ids,lo]+frac*gains[ids,(lo+1)%16]
        gate=field.quintic((t-pos[0])/.07)*field.quintic((pos[-1]-t)/.07)*np.clip(mask,0,1)
        correction+=amount*(g*gate)[:,None]*(directional[0]*xx[:,None]*u+directional[1]*yy[:,None]*v)
    return final_solver.share_correction(a,x+correction,np.asarray(protect)<=1e-8,seams)

def triangle_specs(base,plan,values,triangles):
    a=np.asarray(base,float);tri=np.asarray(triangles,int);out={}
    for region,label,ri,si in (('legs','knee',6,9),('arms','elbow',5,7)):
        for i,(p,j,q,mask) in enumerate(plan[region]):
            axis=q-p;length=np.linalg.norm(axis)
            if length<1e-8:continue
            if region=='legs':axis=np.array([0.,0.,1.])
            else:axis/=length
            radius=.23*min(np.linalg.norm(j-p),np.linalg.norm(q-j))
            if radius<1e-8:continue
            w=(np.abs((a-j) @ axis)<radius)&(mask>.75)
            ids=tri[np.all(w[tri],axis=1)]
            if len(ids)<8:continue
            radial=1+values[ri];sc=1+values[si:si+2];axial=2*sc[0]*sc[1]/sum(sc)
            d=a[ids[:,1:]]-a[ids[:,:1]]
            expected=radial*d+(axial-radial)*(d @ axis)[...,None]*axis
            gram=expected @ expected.transpose(0,2,1)
            eig,vec=np.linalg.eigh(gram);good=(eig[:,0]>1e-14)&(eig[:,0]/np.maximum(eig[:,1],1e-30)>1e-5)
            eig=eig[good];vec=vec[good];ids=ids[good]
            if len(ids)<8:continue
            inv=(vec/np.sqrt(eig)[:,None,:]) @ vec.transpose(0,2,1)
            if len(ids)>1200:
                sel=np.linspace(0,len(ids)-1,1200,dtype=int);ids=ids[sel];inv=inv[sel]
            out[label+'_'+str(i)]=(ids,inv)
    return out

def quantile(v,jac=None,q=.95):
    v=np.asarray(v,float);order=np.argsort(v);loc=q*(len(v)-1);i=int(loc);k=min(i+1,len(v)-1);f=loc-i
    a=order[i];b=order[k]
    return float((1-f)*v[a]+f*v[b]), None if jac is None else (1-f)*jac[a]+f*jac[b]

def triangle_values(x,spec,b=None):
    ids,inv=spec;d=x[ids[:,1:]]-x[ids[:,:1]]
    grad=d.transpose(0,2,1) @ inv
    u,s,v=np.linalg.svd(grad,full_matrices=False)
    log=np.log(np.maximum(s,1e-12));vals=[np.maximum(-log[:,1],0),np.maximum(-log.sum(axis=1),0),log[:,0]-log[:,1]]
    if b is None:return vals,[None]*3
    dd=b[ids[:,1:]]-b[ids[:,:1]]
    dg=np.einsum('ntip,ntk->nikp',dd,inv)
    dlog=np.einsum('nik,nikp->nkp',u,np.einsum('nijp,nkj->nikp',dg,v))/np.maximum(s,1e-12)[:,:,None]
    ds=[-dlog[:,1]*(log[:,1]<0)[:,None],-dlog.sum(axis=1)*(log.sum(axis=1)<0)[:,None],dlog[:,0]-dlog[:,1]]
    return vals,ds

def strain_measure(x,specs,b=None):
    vals={};jac={}
    for name,spec in specs.items():
        v,j=triangle_values(x,spec,b)
        for k,arr,deriv in zip(('collapse','area_loss','shear'),v,j):
            for pct in (.95,.99):
                key=(name,k,pct);vals[key],jac[key]=quantile(arr,deriv,pct)
    return vals,jac

def strain_report(x,specs):
    v,_=strain_measure(x,specs);out={}
    for (name,k,pct),value in v.items():out.setdefault(name,{})[k+str(int(pct*100))]=value
    return out

def triangle_log(p,j=None):
    u=p[:,1]-p[:,0];v=p[:,2]-p[:,0];cross=np.cross(u,v)
    ar=np.linalg.norm(cross,axis=1);den=np.sum(u*u+v*v+(v-u)**2,axis=1)
    values=np.column_stack((np.log(np.maximum(ar,1e-30)),np.log(np.maximum(2*np.sqrt(3)*ar/np.maximum(den,1e-30),1e-30))))
    if j is None:return values,None
    du=j[:,1]-j[:,0];dv=j[:,2]-j[:,0]
    dc=np.cross(du.transpose(0,2,1),v[:,None,:])+np.cross(u[:,None,:],dv.transpose(0,2,1))
    da=np.einsum('ni,npi->np',cross,dc)/np.maximum(ar**2,1e-30)[:,None]
    dd=2*(np.einsum('ni,nip->np',u,du)+np.einsum('ni,nip->np',v,dv)+np.einsum('ni,nip->np',v-u,dv-du))
    return values,np.stack((da,da-dd/np.maximum(den,1e-30)[:,None]),axis=1)

def pose_measure(x,a,specs,b=None):
    vals={};jac={}
    for name,spec in specs.items():
        ids,tri,*_=spec;rest,rj=triangle_log(x[ids][tri],None if b is None else b[ids][tri])
        for angle in (-120,-90,-45,45,90,120):
            p,j=v2.pose(x,a,spec,angle,b);current,cj=triangle_log(p,j)
            diff=rest-current;loss=np.maximum(diff,0)
            grad=None if b is None else (rj-cj)*(diff>0)[:,:,None]
            for i,k in enumerate(('compression','shape')):
                key=(name,angle,k,.95);vals[key],jac[key]=quantile(loss[:,i],None if grad is None else grad[:,i],.95)
    return vals,jac

def correction_basis(a,seed,plan,specs,protect,seams,region,mode='fill',target=None):
    if target is None:target=restore(a,seed,plan,specs,protect,seams,region,1.,mode=mode)
    d=target-seed;blocks=[]
    for name,spec in specs.items():
        if not name.startswith(region):continue
        t,mask,axis,u,v,joint,pos,_,length=spec
        center,_=samples(seed,spec)
        c=np.column_stack([field.centerline(np.clip(t,pos[0],pos[-1]),pos,center[:,i]) for i in range(3)])
        r=seed-c;xx=r @ u;yy=r @ v;rad=xx[:,None]*u+yy[:,None]*v
        sign=1 if name.endswith('_1') else -1
        angle=np.arctan2(yy,sign*xx)
        angle_nodes=np.arange(8)*np.pi/4
        w=np.exp(3*(np.cos(angle[:,None]-angle_nodes)-1));w/=np.maximum(w.sum(axis=1),1e-15)[:,None]
        own=np.clip(mask,0,1);basis=[d*(w[:,i]*own)[:,None] for i in range(8)]
        tt=t-joint;gate=field.quintic((t-pos[0])/.09)*field.quintic((pos[-1]-t)/.09)*own
        for width in (.10,.19):
            g=np.exp(-.5*(tt/width)**2)*gate
            for m in (np.ones(len(a)),np.cos(angle),np.sin(angle)):
                basis.append((tt*length*g*m*.30)[:,None]*axis)
        for offset in (-.19,-.095,0.,.095,.19):
            g=np.exp(-.5*((tt-offset)/.07)**2)*gate
            for m in (np.ones(len(a)),np.cos(angle),np.sin(angle),np.cos(2*angle),np.sin(2*angle)):
                basis.append(rad*(g*m*.12)[:,None])
        blocks.append(np.stack(basis,axis=2))
    if not blocks:return np.empty((len(a),3,0)),target
    b=sum(blocks);movable=np.asarray(protect)<=1e-8
    for i in range(b.shape[2]):b[:,:,i]=final_solver.share_correction(np.zeros_like(a),b[:,:,i],movable,seams)
    return b,target

def constrained_restore(a,seed,plan,specs,protect,seams,region,tri_specs,poses,front=0,mode='fill',pose_tol=.035,target=None,reverse_tol=.065,strain_tol=(.025,.04),pose_objective=0.):
    b,target=correction_basis(a,seed,plan,specs,protect,seams,region,mode,target)
    n=b.shape[2]
    if not n:return seed.copy(),[]
    prefix='knee' if region=='legs' else 'elbow'
    ts={k:v for k,v in tri_specs.items() if k.startswith(prefix)};ps={k:v for k,v in poses.items() if k.startswith(prefix)}
    if not ts or not ps:return seed.copy(),[]
    pv,_=pose_measure(seed,a,ps);sv,_=strain_measure(seed,ts)
    # The wizard's front sign identifies physical flexion. Reverse bending
    # is a separate, explicitly bounded stress test. Unknown sign uses the
    # stricter threshold in both directions.
    limits={('p',)+k:v+(pose_tol if front==0 or k[1]*front>0 else reverse_tol) for k,v in pv.items()}
    limits.update({('s',)+k:v+(strain_tol[0] if k[-1]==.95 else strain_tol[1]) for k,v in sv.items()})
    def measurements(x,jac=False):
        p,pj=pose_measure(x,a,ps,b if jac else None);s,sj=strain_measure(x,ts,b if jac else None)
        vals={('p',)+k:v for k,v in p.items()};vals.update({('s',)+k:v for k,v in s.items()})
        j={('p',)+k:v for k,v in pj.items()};j.update({('s',)+k:v for k,v in sj.items()})
        return vals,j
    active=np.any(np.abs(b)>1e-12,axis=(1,2));B=b[active].reshape(-1,n);d=(target-seed)[active].ravel()
    if not len(B):return seed.copy(),[]
    scale=max(float(np.mean(np.sum(d.reshape(-1,3)**2,axis=1))),1e-9)
    H=B.T @ B/(len(d)*scale)+np.diag(np.r_[np.full(8,.0005),np.full(n-8,.002)])
    rhs=B.T @ d/(len(d)*scale)
    # Optimize excess relative to the original pose, not just closeness to
    # a proposed neutral correction. All other directions remain constrained.
    orig,_=pose_measure(a,a,ps)
    objective_keys=[('p',)+k for k in orig if front==0 or k[1]*front>0]
    objective_targets=np.array([orig[k[1:]] for k in objective_keys])
    obj_weight=pose_objective/max(len(objective_keys),1)
    def objective_residual(vals):return np.maximum(np.array([vals[k] for k in objective_keys])-objective_targets,0.)
    lo=np.r_[np.zeros(8),np.full(n-8,-1.)];hi=np.r_[np.full(8,1.25),np.ones(n-8)]
    c=np.zeros(n)
    def objective(v,vals):
        residual=objective_residual(vals)
        return float(.5*v @ H @ v-rhs @ v+obj_weight*(residual @ residual))
    for _ in range(12):
        x=seed+np.einsum('ijk,k->ij',b,c);vals,j=measurements(x,True)
        keys=list(limits);G=np.array([j[k] for k in keys]);cap=np.array([limits[k]-vals[k] for k in keys])
        G=np.concatenate((G,np.eye(n),-np.eye(n)));cap=np.r_[cap,hi-c,c-lo]
        res=objective_residual(vals);J=np.array([j[k] for k in objective_keys]);J*= (res>0)[:,None]
        mat=H+2*obj_weight*(J.T @ J);inv=np.linalg.inv(mat)
        step=inv @ (rhs-H @ c-2*obj_weight*(J.T @ res));dirs=G @ inv;norm=np.einsum('ij,ij->i',dirs,G)
        dual=np.zeros(len(G));den=np.maximum(norm,1e-15)
        for __ in range(24):
            change=0.
            for i in range(len(G)):
                next_dual=max(0.,dual[i]+(G[i] @ step-cap[i])/den[i])
                delta=next_dual-dual[i];dual[i]=next_dual
                step-=dirs[i]*delta;change=max(change,abs(delta)*np.sqrt(den[i]))
            if change<1e-7:break
        if np.linalg.norm(step)<1e-5:break
        accepted=False
        for frac in (1.,.7,.45,.25,.12,.06):
            cc=np.clip(c+step*frac,lo,hi)
            y=seed+np.einsum('ijk,k->ij',b,cc);m,_=measurements(y)
            if objective(cc,m)>=objective(c,vals)-1e-9:continue
            if all(m[k]<=limits[k]+1e-6 for k in limits):c=cc;accepted=True;break
        if not accepted:break
    return final_solver.share_correction(a,seed+np.einsum('ijk,k->ij',b,c),np.asarray(protect)<=1e-8,seams),c.tolist()

def surface_specs(base,plan,triangles):
    a=np.asarray(base,float);tri=np.asarray(triangles,int);out={}
    for region in ('legs','arms'):
        for i,(p,j,q,mask) in enumerate(plan[region]):
            if region=='legs':
                origin=q;axis=np.array([0.,0.,1.]);u=np.array([1.,0.,0.]);v=np.array([0.,1.,0.]);length=p[2]-q[2]
            else:
                origin=p;axis=q-p;length=np.linalg.norm(axis)
                if length<=1e-8:continue
                axis/=length;v=np.array([0.,1.,0.]);v-=axis*np.dot(v,axis)
                if np.linalg.norm(v)<1e-8:continue
                v/=np.linalg.norm(v);u=np.cross(axis,v)
            if length<=1e-8:continue
            t=(a-origin) @ axis/length;joint=float((j-origin) @ axis/length)
            if not .15<joint<.85:continue
            ee=tri[np.min(mask[tri],axis=1)>.65];tt=t[ee]
            cuts=[];pos=[]
            for c in np.linspace(max(.10,joint-.30),min(.92,joint+.30),81):
                hit=(tt.min(1)<=c)&(tt.max(1)>c);ids=ee[hit];ts=tt[hit]
                if len(ids)<12:continue
                e0=ids[:,[0,1,2]];e1=ids[:,[1,2,0]]
                s0=ts[:,[0,1,2]];s1=ts[:,[1,2,0]]
                active=(np.minimum(s0,s1)<=c)&(np.maximum(s0,s1)>c)
                valid=active.sum(1)==2
                if valid.sum()<12:continue
                e0=e0[valid][active[valid]].reshape(-1,2);e1=e1[valid][active[valid]].reshape(-1,2)
                s0=s0[valid][active[valid]].reshape(-1,2);s1=s1[valid][active[valid]].reshape(-1,2)
                pair=np.sort(np.column_stack((e0.ravel(),e1.ravel())),axis=1)
                _,count=np.unique(pair,axis=0,return_counts=True)
                if np.any(count!=2):continue
                frac=(c-s0)/(s1-s0);cuts.append((e0,e1,frac));pos.append(c)
            if len(cuts)>=35:out[region+'_'+str(i)]=(t,mask,axis,u,v,joint,np.array(pos),cuts,length)
    return out

def polar_samples(x,spec):
    _,_,axis,u,v,_,pos,cuts,length=spec
    theta=np.arange(48)*2*np.pi/48;dirs=np.column_stack((np.cos(theta),np.sin(theta)))
    centers=[];radius=[];valid=[]
    for e0,e1,f in cuts:
        seg=x[e0]*(1-f[...,None])+x[e1]*f[...,None]
        proj=np.stack((seg @ u,seg @ v),axis=-1)
        mid=np.percentile(proj.reshape(-1,2),[1,99],axis=0).mean(axis=0)
        centers.append(mid[0]*u+mid[1]*v+np.median(seg @ axis)*axis)
        p=proj[:,0]-mid;d=proj[:,1]-proj[:,0]
        cross=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]
        den=cross(dirs[None,:,:],d[:,None,:]);good=np.abs(den)>1e-12
        r=np.divide(cross(p,d)[:,None],den,out=np.full_like(den,np.nan),where=good)
        s=np.divide(cross(p[:,None,:],dirs[None,:,:]),den,out=np.full_like(den,np.nan),where=good)
        hit=(r>0)&(s>=-1e-7)&(s<=1+1e-7)&good
        value=np.max(np.where(hit,r,0.),axis=0)
        near=np.min(np.where(hit,r,np.inf),axis=0)
        ok=np.mean((value>1e-8)&((value-near)<.005*length))>=.96
        valid.append(ok);radius.append(value)
    center=np.asarray(centers);r=np.asarray(radius);good=np.asarray(valid)
    if good.sum()<30:return None
    for i in range(len(r)):
        if not good[i]:continue
        ok=r[i]>1e-8
        if not ok.all():
            k=np.flatnonzero(ok);r[i]=np.interp(np.arange(len(theta)),np.r_[k[-1]-48,k,k[0]+48],np.r_[r[i,k[-1]],r[i,k],r[i,k[0]]])
    return pos[good],center[good],r[good]

def polar_measure(x,specs):
    out={}
    for name,spec in specs.items():
        data=polar_samples(x,spec)
        if data is None:continue
        pos,center,r=data;joint=spec[5]
        broad=trend(pos,r,.095);near=np.abs(pos-joint)<.18
        if near.sum()<8:continue
        loss=np.maximum(1-r/np.maximum(broad,1e-8),0.)[near]
        area=.5*np.sin(2*np.pi/48)*np.sum(r*np.roll(r,-1,axis=1),axis=1)
        am=trend(pos,area[:,None],.095)[:,0]
        deficit=np.maximum(1-area/np.maximum(am,1e-12),0.)[near]
        ring=np.abs(r-trend(pos,r,.035))/np.maximum(broad,1e-8)
        out[name]=dict(notch99=float(np.percentile(loss,99)),area95=float(np.percentile(deficit,95)),
                       ring95=float(np.percentile(ring[near],95)),mean_area=float(np.mean(area)),cuts=int(len(pos)))
    return out

def polar_restore(a,seed,plan,specs,protect,seams,region,strength=1.,width=.065,angular=1.,axial=.65):
    d=np.zeros_like(seed)
    for name,spec in specs.items():
        if not name.startswith(region):continue
        result=polar_samples(seed,spec)
        if result is None:continue
        pos,center,r=result;t,mask,axis,u,v,joint,_,_,length=spec
        smooth=.60*trend(pos,r,width)+.40*trend(pos,r,.125)
        diff=1.35*(smooth-r);diff=.64*diff+.18*np.roll(diff,1,axis=1)+.18*np.roll(diff,-1,axis=1)
        w=np.exp(-.5*((pos-joint)/.18)**4)
        desired=r+np.clip(diff,-.20*r,.30*r)*w[:,None]
        mass=lambda rr:np.sum(rr*np.roll(rr,-1,axis=1),axis=1)
        balance=np.sum(mass(desired))/max(np.sum(mass(r)),1e-15)
        desired*=1+np.clip((balance**-.5-1),-.035,.035)*w[:,None]
        c=np.column_stack([field.centerline(np.clip(t,pos[0],pos[-1]),pos,center[:,i]) for i in range(3)])
        radial=seed-c;xx=radial @ u;yy=radial @ v
        theta=np.arctan2(yy,xx)%(2*np.pi);q=theta/(2*np.pi/48);lo=q.astype(int)%48;fr=q-np.floor(q)
        ix=np.arange(len(a));rho=np.hypot(xx,yy)
        val=np.column_stack([np.interp(t,pos,desired[:,i]) for i in range(48)])
        target=(1-fr)*val[ix,lo]+fr*val[ix,(lo+1)%48]
        gate=field.quintic((t-pos[0])/.07)*field.quintic((pos[-1]-t)/.07)*np.clip(mask,0,1)*np.exp(-.5*((t-joint)/.18)**4)
        change=np.clip(target-rho,-.20*np.maximum(rho,1e-8),.30*np.maximum(rho,1e-8))
        d+=strength*(gate*change/np.maximum(rho,1e-8))[:,None]*(xx[:,None]*u+angular*yy[:,None]*v)
        if axial>0:
            pts=[]
            for e0,e1,f in spec[7]:
                p=(seed[e0]*(1-f[...,None])+seed[e1]*f[...,None]).reshape(-1,3)
                uv=np.column_stack((p @ u,p @ v));mid=uv.mean(axis=0)
                mat=np.column_stack((np.ones(len(p)),uv-mid))
                coeff=np.linalg.lstsq(mat,p @ axis,rcond=1e-8)[0]
                pts.append(np.r_[mid,coeff])
            data=np.asarray(pts);coords=spec[6];smooth_data=trend(coords,data,.045)
            plane=np.column_stack([np.interp(t,coords,smooth_data[:,i]) for i in range(5)])
            z=plane[:,2]+plane[:,3]*(seed @ u-plane[:,0])+plane[:,4]*(seed @ v-plane[:,1])
            error=np.clip(z-seed @ axis,-.009*plan['h'],.009*plan['h'])
            d+=strength*axial*(error*gate)[:,None]*axis
    return final_solver.share_correction(a,seed+d,np.asarray(protect)<=1e-8,seams)
