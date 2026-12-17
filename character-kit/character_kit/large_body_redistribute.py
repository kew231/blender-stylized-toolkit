"""Bounded surface-constrained joint vertex redistribution.

Vertex indices, UV values, weight values and shape-key connectivity remain
unchanged. Movement is limited to the incident triangles of the verified
neutral surface; triangle interpolation can still alter the discretized
surface and texture spacing, so the ordinary deformation audits are required.
"""
import numpy as np
from . import final_solver, large_body_v2 as v2

def projection_specs(seed,tri,active):
    t=np.asarray(tri,int)
    ids=t.reshape(-1);faces=np.repeat(t,3,axis=0)
    keep=active[ids]
    return ids[keep],seed[faces[keep]]

def project(proposed,seed,spec):
    ids,p=spec
    if not len(ids):return seed.copy()
    x=proposed[ids];u=p[:,1]-p[:,0];v=p[:,2]-p[:,0];d=x-p[:,0]
    uu=np.sum(u*u,axis=1);uv=np.sum(u*v,axis=1);vv=np.sum(v*v,axis=1)
    du=np.sum(d*u,axis=1);dv=np.sum(d*v,axis=1)
    den=uu*vv-uv*uv;good=den>1e-24
    b=np.divide(du*vv-dv*uv,den,out=np.zeros_like(den),where=good)
    c=np.divide(dv*uu-du*uv,den,out=np.zeros_like(den),where=good)
    plane=p[:,0]+b[:,None]*u+c[:,None]*v
    dist=np.where(good&(b>=0)&(c>=0)&(b+c<=1),np.sum((x-plane)**2,axis=1),np.inf)
    point=plane.copy()
    for i,j in ((0,1),(1,2),(2,0)):
        edge=p[:,j]-p[:,i]
        t=np.clip(np.sum((x-p[:,i])*edge,axis=1)/np.maximum(np.sum(edge*edge,axis=1),1e-30),0,1)
        y=p[:,i]+t[:,None]*edge
        dd=np.sum((x-y)**2,axis=1);hit=dd<dist
        point[hit]=y[hit];dist[hit]=dd[hit]
    # Choose nearest incident triangle for each vertex, deterministic ties.
    order=np.lexsort((np.arange(len(ids)),dist,ids))
    ii=ids[order];first=np.r_[True,ii[1:]!=ii[:-1]]
    winner=order[first];out=seed.copy();out[ids[winner]]=point[winner]
    return out

def log_grad(p):
    u=p[:,1]-p[:,0];v=p[:,2]-p[:,0];cr=np.cross(u,v)
    ar=np.linalg.norm(cr,axis=1);den=np.sum(u*u+v*v+(v-u)**2,axis=1)
    gu=np.cross(v,cr)/np.maximum(ar**2,1e-30)[:,None]
    gv=np.cross(cr,u)/np.maximum(ar**2,1e-30)[:,None]
    du=2*(2*u-v)/np.maximum(den,1e-30)[:,None]
    dv=2*(2*v-u)/np.maximum(den,1e-30)[:,None]
    ag=np.stack((-gu-gv,gu,gv),axis=1)
    qg=np.stack((-gu-gv+du+dv,gu-du,gv-dv),axis=1)
    log=np.column_stack((np.log(np.maximum(ar,1e-30)),np.log(np.maximum(2*np.sqrt(3)*ar/np.maximum(den,1e-30),1e-30))))
    return log,np.stack((ag,qg),axis=-1)

def rotate_back(g,axis,theta):
    c=np.cos(theta)[...,None,None];s=np.sin(theta)[...,None,None]
    cross=np.cross(axis,g.transpose(0,1,3,2)).transpose(0,1,3,2)
    along=np.einsum('i,ntik->ntk',axis,g)
    return c*g-s*cross+(1-c)*axis[None,None,:,None]*along[:,:,None,:]

def pose_gradient(a,x,specs,front):
    grad=np.zeros_like(x);count=np.zeros(len(x))
    for name,spec in specs.items():
        ids,tri,w,j,near,pw,axis=spec
        neutral,ng=log_grad(x[ids][tri]);neutral_ref,_=log_grad(a[ids][tri])
        angles=(90,120) if front>0 else (-90,-120) if front<0 else (-90,90,-120,120)
        for angle in angles:
            bent,_=v2.pose(x,a,spec,angle);ref,_=v2.pose(a,a,spec,angle)
            current,cg=log_grad(bent);refp,_=log_grad(ref)
            loss=neutral-current;ref_loss=np.maximum(neutral_ref-refp,0)
            residual=np.maximum(loss-ref_loss-.015,0)
            # Area and compactness are independently optimized, including
            # high loss tails. Analytic local gradient ignores the derivative
            # of pivot samples; the independent acceptance audit does not.
            strength=np.minimum(residual,2.)*np.array([.45,1.])
            half=np.deg2rad(angle)*.5
            theta=2*np.arctan2(w*np.sin(half),1-w+w*np.cos(half))
            g=ng-rotate_back(cg,axis,theta[tri])
            d=np.sum(g*strength[:,None,None,:],axis=-1)
            actual=ids[tri];np.add.at(grad,actual.reshape(-1),d.reshape(-1,3))
            np.add.at(count,actual.reshape(-1),np.ones(actual.size))
    return grad/np.maximum(count,1.)[:,None]

def optimize(a,seed,tri,joints,poses,protect,seams,h,front=0,pose_weight=.40,iterations=10):
    freedom=np.zeros(len(a));edge_sum=np.zeros(len(a));edge_count=np.zeros(len(a))
    for e,target,weight,w in joints.values():
        np.maximum(freedom,w,out=freedom)
        lengths=np.linalg.norm(seed[e[:,1]]-seed[e[:,0]],axis=1)
        for side in (0,1):
            np.add.at(edge_sum,e[:,side],lengths);np.add.at(edge_count,e[:,side],1.)
    movable=(np.asarray(protect)<=1e-8)&(freedom>1e-5)
    freedom*=movable
    if not movable.any():return seed.copy()
    local=edge_sum/np.maximum(edge_count,1.)
    local=np.maximum(local,.0005*h)
    spec=projection_specs(seed,tri,movable);x=seed.copy()
    for _ in range(iterations):
        acc=np.zeros_like(x);count=np.zeros(len(x))
        for e,target,weight,w in joints.values():
            d=x[e[:,1]]-x[e[:,0]];length=np.linalg.norm(d,axis=1)
            goal=np.clip(length,.92*target,1.12*target)
            step=(length-goal)[:,None]*d/np.maximum(length,1e-15)[:,None]
            for i,sign in ((0,1.),(1,-1.)):
                np.add.at(acc,e[:,i],sign*step*weight[:,None]*.5)
                np.add.at(count,e[:,i],weight)
        direction=acc/np.maximum(count,1.)[:,None]
        if pose_weight>0:
            pg=pose_gradient(a,x,poses,front)
            d=-pg*local[:,None]**2
            mag=np.linalg.norm(d,axis=1)
            d*=np.minimum(1.,local*.25/np.maximum(mag,1e-15))[:,None]
            direction+=pose_weight*d
        proposed=x+.65*direction*freedom[:,None]
        d=proposed-seed;mag=np.linalg.norm(d,axis=1)
        limit=np.minimum(.006*h,.55*local)*freedom
        proposed=seed+d*np.minimum(1.,limit/np.maximum(mag,1e-15))[:,None]
        x=project(proposed,seed,spec)
        x=final_solver.share_correction(seed,x,movable,seams)
    return final_solver.share_correction(a,x,np.asarray(protect)<=1e-8,seams)
