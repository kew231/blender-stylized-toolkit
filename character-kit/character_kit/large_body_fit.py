"""Fit continuous rest-coordinate field coefficients to measured sections.
No topology changes, vertex-wise smoothing or rig modification. Candidate
must still pass the independent solver's full collision and strain audit.
"""
import numpy as np
from . import large_body_field as field, final_solver

def basis(base,plan,region,protect,seams,detailed=False):
    a=np.asarray(base,float);n=len(a);blocks=[]
    for p,j,q,mask in plan[region]:
        if region=='legs':
            lo=q[2];length=p[2]-lo
            if length<=1e-8:continue
            t=(a[:,2]-lo)/length;joint=(j[2]-lo)/length
            center=field.measured_leg_center(a,p,j,q,mask)
            radial=np.column_stack((a[:,:2]-center,np.zeros(n)))
            axes=(np.array([1.,0.,0.]),np.array([0.,1.,0.]));axis=np.array([0.,0.,1.])
        else:
            axis=q-p;length=np.linalg.norm(axis)
            if length<=1e-8:continue
            axis/=length;t=(a-p)@axis/length;joint=float((j-p)@axis/length)
            if not .1<joint<.9:continue
            path=np.clip(t,0.,1.)*length
            center=np.column_stack([field.centerline(path,[0.,joint*length,length],[p[i],j[i],q[i]]) for i in range(3)])
            radial=a-center;radial-=((radial@axis)[:,None]*axis)
            front=np.array([0.,1.,0.]);front-=axis*np.dot(front,axis);front/=max(np.linalg.norm(front),1e-12)
            axes=(front,np.cross(axis,front))
        if not .1<joint<.9:continue
        gate=field.quintic(t/.17)*field.quintic((1-t)/.19)*np.clip(mask,0.,1.)
        centers=np.linspace(.12,.88,9 if detailed else 7)
        shapes=np.exp(-.5*((t[:,None]-centers)/(.105 if detailed else .13))**2)
        shapes/=np.maximum(shapes.sum(axis=1),1e-15)[:,None]
        shapes*=gate[:,None]
        arr=[]
        for u in axes:
            off=(radial@u)[:,None]*u
            arr.extend(off*shapes[:,i,None] for i in range(len(centers)))
        # Axial modes vanish at all three landmarks. They change the local
        # axial Jacobian without requesting another segment length.
        jt=np.clip(t,0.,1.);shared=jt*(1-jt)*(jt-joint)*np.exp(-.5*((jt-joint)/.18)**2)
        left=field.quintic(jt/max(joint,1e-8))*field.quintic((joint-jt)/max(joint,1e-8))
        right=field.quintic((jt-joint)/max(1-joint,1e-8))*field.quintic((1-jt)/max(1-joint,1e-8))
        for shape in (shared,left,right):arr.append(shape[:,None]*axis*length*gate[:,None])
        blocks.append(np.stack(arr,axis=2))
    if not blocks:return np.empty((n,3,0))
    # Shared coefficients on both sides preserve source asymmetry.
    b=sum(blocks)
    movable=np.asarray(protect)<=1e-8
    for i in range(b.shape[2]):b[:,:,i]=final_solver.share_correction(np.zeros_like(a),b[:,:,i],movable,seams)
    return b

def width_rows(x,b,specs):
    rows=[];values=[];means=[];mean_values=[]
    for u,v,bands in specs.values():
        for axis_index,ax in enumerate((u,v)):
            jac=[];width=[];rest=[]
            for band in bands:
                if band is None:jac.append(None);width.append(np.nan);rest.append(np.nan);continue
                ids,s=band;order=ids[np.argsort(x[ids]@ax)]
                l=order[int(.05*(len(order)-1))];h=order[int(.95*(len(order)-1))]
                width.append(float((x[h]-x[l])@ax));rest.append(s[axis_index]);jac.append(ax @ (b[h]-b[l]))
            scale=max(float(np.nanmedian(rest)),1e-12);good=np.isfinite(width)
            if np.sum(good)<5:continue
            for i in range(2,len(bands)-2):
                if not (good[i-2] and good[i] and good[i+2]):continue
                rows.append((jac[i]-.5*(jac[i-2]+jac[i+2]))/scale)
                values.append((width[i]-.5*(width[i-2]+width[i+2]))/scale)
            means.append(np.mean([jac[i]/rest[i] for i in range(len(bands)) if good[i]],axis=0))
            mean_values.append(float(np.mean([width[i]/rest[i] for i in range(len(bands)) if good[i]])))
    return np.array(rows),np.array(values),np.array(means),np.array(mean_values)

def strain_rows(x,b,specs):
    rows=[];res=[]
    for e,target,w,_ in specs.values():
        if len(e)>2500:
            ids=np.linspace(0,len(e)-1,2500,dtype=int);e=e[ids];target=target[ids];w=w[ids]
        d=x[e[:,1]]-x[e[:,0]];norm=np.maximum(np.sum(d*d,axis=1),1e-20)
        jac=np.einsum('ij,ijk->ik',d,b[e[:,1]]-b[e[:,0]])/norm[:,None]
        err=np.log(np.maximum(np.sqrt(norm)/np.maximum(target,1e-15),1e-12))
        weight=np.sqrt(w*(1+12*np.minimum(np.abs(err),.35)))/np.sqrt(len(e))
        rows.append(jac*weight[:,None]);res.append(err*weight)
    return (np.concatenate(rows),np.concatenate(res)) if rows else (np.empty((0,b.shape[2])),np.empty(0))

def fit(base,raw,plan,protect,seams,chain_specs,joint_specs,strength=1.,strain_weight=.35,detailed=False,exact=False):
    a=np.asarray(base,float);raw=np.asarray(raw,float);result=raw.copy();report={}
    for region,prefix,joint_prefix in (('legs','leg','knee'),('arms','arm','elbow')):
        cs={k:v for k,v in chain_specs.items() if k.startswith(prefix)}
        js={k:v for k,v in joint_specs.items() if k.startswith(joint_prefix)}
        if not cs or not js:continue
        b=basis(a,plan,region,protect,seams,detailed);p=b.shape[2]
        if not p:continue
        row_fn=cut_rows if exact else width_rows
        coefficients=np.zeros(p);start=result.copy();_,_,_,mean0=row_fn(start,b,cs)
        bound=np.r_[np.full(p-3,.25),np.full(3,.28)]*strength
        # Fit the fixed source-coordinate basis by bounded Gauss-Newton steps.
        for _ in range(5 if detailed else 3):
            x=start+np.einsum('ijk,k->ij',b,coefficients)
            w,r,m,mean=row_fn(x,b,cs);j,e=strain_rows(x,b,js)
            if not len(w):break
            ww=np.sqrt(1+3*np.minimum(np.abs(r)/max(float(np.median(np.abs(r))),.025),3.))/np.sqrt(len(w)) if detailed else np.ones(len(w))/np.sqrt(len(w));mw=3./np.sqrt(max(len(m),1));rw=.035
            mat=np.concatenate((w*ww[:,None],j*strain_weight,m*mw,np.eye(p)*rw))
            rhs=-np.concatenate((r*ww,e*strain_weight,(mean-mean0)*mw,coefficients*rw))
            delta=np.linalg.lstsq(mat,rhs,rcond=1e-6)[0]
            coefficients=np.clip(coefficients+.75*delta,-bound,bound)
        result=start+np.einsum('ijk,k->ij',b,coefficients)
        report[region]=coefficients.tolist()
    return final_solver.share_correction(a,result,np.asarray(protect)<=1e-8,seams),report


def cut_specs(base,plan,edges):
    """Intersect source mesh edges with exact material-section planes.
    Interpolated endpoints retain identical correspondence under the morph.
    Unlike vertex bands, this measures the mesh even at irregular densities.
    """
    a=np.asarray(base,float);e=np.asarray(edges,int);out={}
    def add(name,t,mask,axes):
        good=np.min(mask[e],axis=1)>.75;ee=e[good]
        if not len(ee):return
        ts=t[ee];cuts=[]
        for c in np.linspace(.10,.94,21):
            hit=(np.min(ts,axis=1)<=c)&(np.max(ts,axis=1)>c)
            ids=ee[hit];q=ts[hit]
            if len(ids)<8:cuts.append(None);continue
            u=(c-q[:,0])/(q[:,1]-q[:,0]);p=a[ids[:,0]]*(1-u[:,None])+a[ids[:,1]]*u[:,None]
            span=np.array([np.ptp(np.percentile(p@axis,[2,98])) for axis in axes])
            cuts.append((ids,u,span) if np.min(span)>1e-8 else None)
        if sum(c is not None for c in cuts)>=9:out[name]=(*axes,cuts)
    for i,(p,j,q,m) in enumerate(plan['legs']):
        length=p[2]-q[2]
        if length>1e-8:add('leg_'+str(i),(a[:,2]-q[2])/length,m,(np.array([1.,0.,0.]),np.array([0.,1.,0.])))
    for i,(p,j,q,m) in enumerate(plan['arms']):
        axis=q-p;length=np.linalg.norm(axis)
        if length<=1e-8:continue
        axis/=length;front=np.array([0.,1.,0.]);front-=axis*np.dot(front,axis)
        n=np.linalg.norm(front)
        if n<=1e-8:continue
        front/=n;add('arm_'+str(i),(a-p)@axis/length,m,(front,np.cross(axis,front)))
    return out

def cut_width(x,cut,axis,b=None):
    ids,u,_=cut;p=x[ids[:,0]]*(1-u[:,None])+x[ids[:,1]]*u[:,None]
    v=p@axis;order=np.argsort(v);loc=np.array([.02,.98])*(len(order)-1)
    low=loc.astype(int);high=np.minimum(low+1,len(order)-1);frac=loc-low
    l=order[low];h=order[high]
    val=(1-frac)*v[l]+frac*v[h];width=val[1]-val[0]
    if b is None:return width,None
    def bv(k):return (1-u[k,None,None])*b[ids[k,0]]+u[k,None,None]*b[ids[k,1]]
    j=(1-frac[:,None,None])*bv(l)+frac[:,None,None]*bv(h)
    return width,axis@(j[1]-j[0])

def cut_rows(x,b,specs):
    rows=[];values=[];means=[];mean_values=[]
    for u,v,cuts in specs.values():
        for index,axis in enumerate((u,v)):
            jac=[];width=[];rest=[]
            for cut in cuts:
                if cut is None:jac.append(None);width.append(np.nan);rest.append(np.nan);continue
                w,j=cut_width(x,cut,axis,b);width.append(w);jac.append(j);rest.append(cut[2][index])
            good=np.isfinite(width);scale=max(float(np.nanmedian(rest)),1e-12)
            if good.sum()<5:continue
            for i in range(2,len(cuts)-2):
                if not (good[i-2] and good[i] and good[i+2]):continue
                rows.append((jac[i]-.5*(jac[i-2]+jac[i+2]))/scale)
                values.append((width[i]-.5*(width[i-2]+width[i+2]))/scale)
            means.append(np.mean([jac[i]/rest[i] for i in range(len(cuts)) if good[i]],axis=0))
            mean_values.append(float(np.mean([width[i]/rest[i] for i in range(len(cuts)) if good[i]])))
    return np.array(rows),np.array(values),np.array(means),np.array(mean_values)

def cut_metrics(x,specs):
    out={}
    for name,(u,v,cuts) in specs.items():
        widths=[];rest=[]
        for cut in cuts:
            if cut is None:widths.append([np.nan]*2);rest.append([np.nan]*2);continue
            widths.append([cut_width(x,cut,axis)[0] for axis in (u,v)]);rest.append(cut[2])
        widths=np.array(widths);rest=np.array(rest);norm=widths/np.maximum(np.nanmedian(rest,axis=0),1e-12)
        residual=norm[2:-2]-.5*(norm[:-4]+norm[4:])
        if not np.isfinite(residual).any():continue
        out[name]=dict(peak_p95=float(np.nanpercentile(np.maximum(residual,0),95)),notch_p95=float(np.nanpercentile(np.maximum(-residual,0),95)),mean_scale=float(np.nanmean(widths/rest)))
    return out
