"""Bounded, topology-preserving morph constraints. NumPy only; no persistent edits."""
import numpy as np


def share_correction(raw, candidate, freedom, seams):
    correction = candidate - raw
    correction[~freedom] = 0.
    for ids in seams:
        permitted = np.all(freedom[ids], axis=1)
        correction[ids[~permitted]] = 0.
        good = ids[permitted]
        if len(good):
            correction[good] = correction[good].mean(axis=1)[:, None, :]
    return raw + correction


def grow(zone, graph, rings=2):
    src, dst = graph[:2]
    zone = zone.copy()
    for _ in range(rings):
        zone[src[zone[dst]]] = True
    return zone


def constrained_strain(base, raw, ref, graph, protect, seams, counts, fallback):
    """Try local edge/area projections and local displacement backtracking.
    Accept only globally verified strain-safe candidates closer to the request.
    The original guard remains the fallback; stationary/protected points stay fixed
    in the new local candidates. No topology or weight mutation.
    """
    base = np.asarray(base, float); raw = np.asarray(raw, float)
    if not any(counts(raw, ref)):
        return fallback
    best, factor, used = fallback
    best_error = np.sum((best - raw)**2)
    e, length, t, area = ref
    movable = np.any(raw != base, axis=1) & (np.asarray(protect) <= 1e-8)
    def bad(x):
        ratio = np.linalg.norm(x[e[:,1]]-x[e[:,0]],axis=1)/length
        p = x[t]; ar = np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)/area
        return (ratio < .35)|(ratio > 2.), (ar < .25)|(ar > 4.)
    def accept(x):
        nonlocal best,factor,used,best_error
        x = share_correction(raw,x,movable,seams)
        error = np.sum((x-raw)**2)
        if error < best_error-1e-20 and np.isfinite(x).all() and not any(counts(x,ref)):
            best, factor, used, best_error = x,1.,True,error
    # Jacobi constraint projections on edges and triangle areas. Relative
    # area gradient resolves thin-triangle strain without scaling the body.
    x = raw.copy()
    for iteration in range(24):
        be,bt=bad(x)
        if not (be.any() or bt.any()):
            accept(x);break
        ix=e[be]; tri=t[bt]; sums=np.zeros_like(x); n=np.zeros(len(x))
        if len(ix):
            u=x[ix[:,1]]-x[ix[:,0]]; l=np.linalg.norm(u,axis=1)
            target=np.clip(l,.40*length[be],1.85*length[be]); m=movable[ix].astype(float)
            direction=np.divide(u,l[:,None],out=np.zeros_like(u),where=l[:,None]>1e-15)
            zero=l<=1e-15
            if zero.any():direction[zero]=(base[ix[zero,1]]-base[ix[zero,0]])/length[be][zero,None]
            corr=(l-target)[:,None]*direction/np.maximum(m.sum(axis=1),1)[:,None]
            for j,sign in [(0,1),(1,-1)]:
                np.add.at(sums,ix[:,j],sign*corr*m[:,j,None]);np.add.at(n,ix[:,j],m[:,j])
        if len(tri):
            p=x[tri];normal=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]); ar=np.linalg.norm(normal,axis=1)
            direction=np.divide(normal,ar[:,None],out=np.zeros_like(normal),where=ar[:,None]>1e-20)
            zero=ar<=1e-20
            if zero.any():
                q=base[tri[zero]];direction[zero]=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])/area[bt][zero,None]
            grad=np.stack([np.cross(p[:,1]-p[:,2],direction),np.cross(p[:,2]-p[:,0],direction),np.cross(p[:,0]-p[:,1],direction)],axis=1)
            m=movable[tri].astype(float); denom=np.sum(grad**2*m[:,:,None],axis=(1,2))
            target=np.clip(ar,.32*area[bt],3.6*area[bt]);lam=np.divide(target-ar,denom,out=np.zeros_like(ar),where=denom>1e-30)
            for j in range(3):
                np.add.at(sums,tri[:,j],grad[:,j]*lam[:,None]*m[:,j,None]);np.add.at(n,tri[:,j],m[:,j])
        x += .85*sums/np.maximum(n,1)[:,None]
        x=share_correction(raw,x,movable,seams)
        if iteration%4==3:accept(x)
    # Local backtracking: repeatedly reduce only the offending neighborhood.
    # A distant rigidly translated limb never has to be scaled with a thin ear.
    x=raw.copy();delta=raw-base;alpha=np.ones(len(x))
    for i in range(20):
        be,bt=bad(x)
        if not (be.any() or bt.any()):accept(x);break
        zone=np.zeros(len(x),bool);zone[e[be].ravel()]=True;zone[t[bt].ravel()]=True
        outer=grow(zone,graph,2+min(i//5,3))
        alpha[outer&movable]*=.78;alpha[zone&movable]*=.65
        x=share_correction(raw,base+alpha[:,None]*delta,movable,seams)
        if i%3==2:accept(x)
    return best,factor,used


def surface_rotation(base, deformed, binding):
    """Closest proper rotation from rest/current tangent frames. Degenerate
    or ill-conditioned triangles fall back to identity, not a random axis."""
    if binding is None:return np.eye(3)
    _,ix,_,_=binding
    if ix is None:return np.eye(3)
    frames=[]
    for a in (base,deformed):
        q=np.asarray(a,float)[ix];u=q[1]-q[0];v=q[2]-q[0];n=np.cross(u,v)
        s=max(np.linalg.norm(u),np.linalg.norm(v),1e-30);area=np.linalg.norm(n)
        if not np.isfinite(q).all() or not np.isfinite(area) or area<s*s*1e-5 or s<1e-14:return np.eye(3)
        frames.append(np.column_stack((u,v,n/area*s)))
    try:
        f=frames[1]@np.linalg.inv(frames[0]);u,s,v=np.linalg.svd(f)
        if s[-1]<1e-6 or s[0]/s[-1]>1e4:return np.eye(3)
        fix=np.eye(3);fix[-1,-1]=np.linalg.det(u@v)
        return u@fix@v
    except np.linalg.LinAlgError:return np.eye(3)


def transport_frame(rest,current,offset,rotation):
    """Rotate residual R/S axes with the surface, retaining body-space G input."""
    r=np.asarray(rest,float);m=np.asarray(current,float);q=np.asarray(rotation,float)
    if np.array_equal(r[:3,:3],m[:3,:3]):return m.copy()
    if not all(np.isfinite(a).all() for a in (r,m,q,offset)):return m.copy()
    try:linear=m[:3,:3]@np.linalg.inv(r[:3,:3])
    except np.linalg.LinAlgError:return m.copy()
    out=m.copy();linear=q@linear@q.T
    out[:3,:3]=linear@r[:3,:3]
    out[:3,3]=m[:3,3]+(np.eye(3)-linear)@offset
    return out if np.isfinite(out).all() else m.copy()


def closed_components(base, triangles, reps):
    """Only closed, consistently oriented edge-manifold connected shells.
    Seam representatives establish connectivity, original coordinates measure volume.
    Reject shells sharing a vertex between otherwise disconnected face groups.
    """
    t=np.asarray(triangles,np.intp).reshape(-1,3);r=np.asarray(reps,np.intp)[t]
    if not len(t):return []
    edges=np.concatenate([r[:,[0,1]],r[:,[1,2]],r[:,[2,0]]]);fids=np.tile(np.arange(len(t)),3)
    keys=np.sort(edges,axis=1);order=np.lexsort((keys[:,1],keys[:,0]));keys=keys[order];edges=edges[order];fids=fids[order]
    starts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1,len(keys)]
    parent=np.arange(len(t));bad_faces=set()
    def root(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for lo,hi in zip(starts[:-1],starts[1:]):
        ids=fids[lo:hi];a=root(ids[0])
        for k in ids[1:]:parent[root(k)]=a
        if hi-lo!=2 or keys[lo,0]==keys[lo,1] or not np.array_equal(edges[lo],edges[hi-1][::-1]):bad_faces.update(ids.tolist())
    bad_roots={root(i) for i in bad_faces};groups={}
    for i in range(len(t)):
        k=root(i)
        if k not in bad_roots:groups.setdefault(k,[]).append(i)
    vertex_owner={};shared=set()
    bad_vertices=set(r[[i for i in range(len(t)) if root(i) in bad_roots]].ravel().tolist())
    for k,ids in groups.items():
        for v in np.unique(r[ids]):
            if v in bad_vertices:shared.add(k)
            if v in vertex_owner:shared.update((k,vertex_owner[v]))
            else:vertex_owner[v]=k
    out=[]
    for k,ids in groups.items():
        if k in shared:continue
        tri=t[ids];vertices=np.unique(tri);origin=np.asarray(base)[vertices].mean(axis=0)
        target=volume_value(base,tri,origin)
        if abs(target)>max(np.linalg.norm(np.ptp(np.asarray(base)[vertices],axis=0))**3*1e-10,1e-30):out.append((tri,vertices,origin,target))
    return out


def volume_value(a,tri,origin):
    q=np.asarray(a)[tri]-origin
    return float(np.einsum('ij,ij->i',q[:,0],np.cross(q[:,1],q[:,2])).sum()/6)


def preserve_volume(base,raw,components,protect,seams,valid=lambda x:True):
    """Signed enclosed volume constraint, not a surface-area proxy. Correct
    only moving unprotected vertices. Preserve intentional scaling by caller.
    Return achieved errors; impossible constraints remain explicitly unresolved."""
    base=np.asarray(base,float);raw=np.asarray(raw,float);x=raw.copy()
    freedom=np.any(raw!=base,axis=1)&(np.asarray(protect)<=1e-8)
    for tri,verts,origin,target in components:
        if not freedom[verts].any():continue
        for _ in range(12):
            v=volume_value(x,tri,origin);err=target-v
            if abs(err)<=abs(target)*.002:break
            q=x[tri]-origin;g=np.zeros_like(x)
            for j in range(3):np.add.at(g,tri[:,j],np.cross(q[:,(j+1)%3],q[:,(j+2)%3])/6)
            g[~freedom]=0
            for ids in seams:
                good=np.all(freedom[ids],axis=1);g[ids[~good]]=0
                if good.any():g[ids[good]]=g[ids[good]].mean(axis=1)[:,None,:]
            denom=np.sum(g*g)
            if denom<=1e-30:break
            step=err/denom*g
            maxstep=np.linalg.norm(step,axis=1).max();limit=np.linalg.norm(np.ptp(base[verts],axis=0))*.025
            if maxstep>limit>0:step*=limit/maxstep
            accepted=False
            for factor in (1.,.5,.25,.125,.0625):
                cand=x+step*factor
                if abs(target-volume_value(cand,tri,origin))<abs(err) and valid(cand):x=cand;accepted=True;break
            if not accepted:break
    errors=[abs(volume_value(x,t,o)-v)/abs(v) for t,_,o,v in components]
    return x,errors


def resolve_collisions(base,raw,triangles,pairs,query,graph,protect,seams,valid=lambda x:True):
    """Discrete new-contact repair with best verified partial solution.
    Prefer fewer intersections, then lower target displacement error. Preserve
    protected/stationary vertices and avoid reverting a successful local repair
    when another contact is impossible to resolve. No continuous collision claim.
    """
    base=np.asarray(base,float);raw=np.asarray(raw,float);t=np.asarray(triangles,int)
    if not pairs:return raw,0,1.
    freedom=np.any(raw!=base,axis=1)&(np.asarray(protect)<=1e-8)
    if not freedom.any():return raw,len(pairs),1.
    delta=raw-base;alpha=np.ones(len(raw));x=raw.copy();remaining=set(pairs)
    best=raw;best_pairs=set(pairs);best_error=0.;factor=1.
    def consider(cand,contacts,global_factor=1.):
        nonlocal best,best_pairs,best_error,factor
        error=float(np.sum((cand-raw)**2))
        if (len(contacts),error)<(len(best_pairs),best_error) and valid(cand):
            best=cand.copy();best_pairs=set(contacts);best_error=error;factor=global_factor
    for i in range(16):
        zone=np.zeros(len(raw),bool);zone[t[np.asarray(sorted(remaining),int).ravel()].ravel()]=True
        outer=grow(zone,graph,2+min(i//4,4));alpha[outer&freedom]*=.7;alpha[zone&freedom]*=.6
        cand=share_correction(raw,base+delta*alpha[:,None],freedom,seams)
        if np.array_equal(cand,x):
            if not (outer&freedom).any():break
            continue
        x=cand;remaining=query(x);consider(x,remaining)
        if not remaining:break
    if len(best_pairs)<len(pairs):
        safe=best.copy();target_count=len(best_pairs)
        for f in (.25,.5,.75,.875,.9375):
            cand=raw+f*(safe-raw);contacts=query(cand)
            if len(contacts)<=target_count and valid(cand):consider(cand,contacts);break
        if not best_pairs:return best,0,factor
    # Prefer a local partial repair to an equally effective global reduction.
    for f in (.875,.75,.5,.25,.125,.0625,0.):
        cand=share_correction(raw,base+f*delta,freedom,seams)
        if np.array_equal(cand,raw):continue
        contacts=query(cand)
        if len(contacts)<len(best_pairs):consider(cand,contacts,f)
        if not best_pairs:break
    return best,len(best_pairs),factor


def resolve_collisions_regional(base,raw,triangles,pairs,query,graph,protect,seams,valid=lambda x:True):
    """Smooth graph-distance rollback, followed by the verified legacy fallback.
    Optimize squared target error among collision-free candidates; no topology edits.
    BVH contact candidates are discrete, not continuous collision guarantees.
    """
    a=np.asarray(base,float);raw=np.asarray(raw,float);t=np.asarray(triangles,int)
    if not pairs:return raw,0,1.
    freedom=np.any(raw!=a,axis=1)&(np.asarray(protect)<=1e-8)
    if not freedom.any():return raw,len(pairs),1.
    src,dst=graph[:2];delta=raw-a
    best=raw;best_pairs=set(pairs);best_error=0.;factor=1.
    def consider(candidate,contacts,f=1.):
        nonlocal best,best_pairs,best_error,factor
        err=float(np.sum((candidate-raw)**2))
        if (len(contacts),err)<(len(best_pairs),best_error) and valid(candidate):
            best=candidate.copy();best_pairs=set(contacts);best_error=err;factor=f
    seeds=np.zeros(len(a),bool);seeds[t[np.asarray(sorted(pairs),int).ravel()].ravel()]=True
    for iteration in range(3):
        distance=np.full(len(a),10000,np.int32);distance[seeds]=0;front=seeds.copy()
        for k in range(1,33):
            nxt=np.zeros(len(a),bool);nxt[src[front[dst]]]=True;nxt&=distance==10000
            if not nxt.any():break
            distance[nxt]=k;front=nxt
        all_new=set()
        for width in (4,8,16,32):
            u=np.clip(distance/width,0,1);ramp=u*u*(3-2*u)
            for minimum in (0.,.125,.25):
                alpha=minimum+(1-minimum)*ramp
                candidate=share_correction(raw,a+delta*alpha[:,None],freedom,seams)
                if not valid(candidate):continue
                contacts=query(candidate);consider(candidate,contacts);all_new.update(contacts)
            if not best_pairs:break
        if not best_pairs:break
        expanded=seeds.copy()
        if all_new:expanded[t[np.asarray(sorted(all_new),int).ravel()].ravel()]=True
        if np.array_equal(expanded,seeds):break
        seeds=expanded
    if best_pairs:
        old,left,f=resolve_collisions(a,raw,t,pairs,query,graph,protect,seams,valid)
        consider(old,query(old),f)
    return best,len(best_pairs),factor


def separate_contact_candidates(raw,triangles,pairs,query,graph,protect,seams,valid=lambda x:True,limit=None):
    """Bounded discrete contact separation. Candidate directions are triangle
    face normals and edge-cross axes; no continuous collision claim. Preserve
    immovable vertices and verify each accepted candidate using the caller.
    """
    r=np.asarray(raw,float);t=np.asarray(triangles,int);x=r.copy();fixed=np.asarray(protect)>1e-8
    if not pairs:return x,0
    scale=max(float(np.linalg.norm(np.ptp(r,axis=0))),1e-8)
    eps=scale*2e-6;limit=scale*.005 if limit is None else float(limit)
    contacts=set(pairs)
    from . import surface_smooth
    for iteration in range(min(12,max(3,len(contacts)*2))):
        best=x;best_contacts=contacts;best_error=float(np.sum((x-r)**2))
        for i,j in sorted(contacts)[:8]:
            ia=t[i];ib=t[j];a=x[ia];b=x[ib];fa=~fixed[ia];fb=~fixed[ib]
            if not fa.any() and not fb.any():continue
            ea=np.roll(a,-1,axis=0)-a;eb=np.roll(b,-1,axis=0)-b
            axes=np.vstack([np.cross(ea[0],ea[1]),np.cross(eb[0],eb[1]),np.cross(ea[:,None,:],eb[None,:,:]).reshape(-1,3)])
            lengths=np.linalg.norm(axes,axis=1);axes=axes[lengths>1e-20]/lengths[lengths>1e-20,None]
            candidates=[]
            for n in axes:
                ap=a @ n;bp=b @ n
                for sign,dist in ((1,bp.max()-ap.min()),(-1,ap.max()-bp.min())):
                    if dist<-eps:continue
                    candidates.append((max(float(dist),0.)+eps,sign*n))
            for dist,n in sorted(candidates,key=lambda v:v[0])[:6]:
                for split in ((.5,.5),(1.,0.),(0.,1.)):
                    if split[0] and not fa.any() or split[1] and not fb.any():continue
                    for factor in (1.,2.,4.):
                        amount=dist*factor
                        if amount>limit:continue
                        correction=np.zeros_like(x);correction[ia[fa]]=n*amount*split[0];correction[ib[fb]]=-n*amount*split[1]
                        seeds=np.zeros(len(x),bool);seeds[ia[fa]]=True;seeds[ib[fb]]=True
                        freedom=grow(seeds,graph,2)&~fixed
                        # Never inadvertently push the other triangle with a smoothed seed.
                        stop=np.zeros(len(x),bool);stop[ia]=True;stop[ib]=True
                        anchor=correction.copy()
                        for _ in range(2):
                            avg=surface_smooth.average(correction,graph)
                            correction[freedom&~stop]=.45*avg[freedom&~stop]
                            correction[stop]=anchor[stop];correction[~freedom]=0
                        candidate=share_correction(x,x+correction,freedom,seams)
                        if np.max(np.linalg.norm(candidate-r,axis=1))>limit or not valid(candidate):continue
                        hit=query(candidate);err=float(np.sum((candidate-r)**2))
                        if (len(hit),err)<(len(best_contacts),best_error):
                            best,best_contacts,best_error=candidate,hit,err
                        if not hit:return candidate,0
        if len(best_contacts)>=len(contacts):break
        x,contacts=best,set(best_contacts)
    return x,len(contacts)


def coherent_contact_repair(base,raw,triangles,pairs,query,graph,protect,seams,valid=lambda x:True,limit=None,max_queries=None):
    """Try a common local displacement before reducing the global morph.
    The original geometry of a newly intersecting pair is nonintersecting in
    the baseline audit. A shared translation preserves that local relation.
    Nearby vertices receive a bounded graph-diffused correction.
    """
    a=np.asarray(base,float);r=np.asarray(raw,float);t=np.asarray(triangles,int)
    fixed=np.asarray(protect)>1e-8;limit=float(np.linalg.norm(np.ptp(a,axis=0))*.008 if limit is None else limit)
    x=r.copy();contacts=set(pairs);queries=0
    from . import surface_smooth
    for _ in range(min(8,max(2,len(contacts)*2))):
        if not contacts:return x,0
        best=x;best_contacts=contacts;best_err=float(np.sum((x-r)**2))
        for i,j in sorted(contacts)[:8]:
            ids=np.unique(t[[i,j]]);free=ids[~fixed[ids]]
            if not len(free):continue
            delta=x-a
            centers=[delta[ids].mean(axis=0),delta[t[i]].mean(axis=0),delta[t[j]].mean(axis=0)]
            if fixed[ids].any():centers.insert(0,delta[ids[fixed[ids]]].mean(axis=0))
            # A local affine map can retain the intended axial stretch when
            # a common rigid offset would change the shape more than needed.
            ref=a[ids]-a[ids].mean(axis=0);dst=x[ids]-x[ids].mean(axis=0)
            mat=np.eye(3)+np.linalg.lstsq(ref,dst-ref,rcond=1e-5)[0]
            if np.isfinite(mat).all() and .5<np.linalg.det(mat)<2 and np.linalg.norm(mat-np.eye(3))<.5:
                affine=ref @ mat+x[ids].mean(axis=0)
            else:affine=None
            targets=[a[ids]+center for center in centers]
            if affine is not None:targets.append(affine)
            for target in targets:
                corr=np.zeros_like(x);corr[free]=target[~fixed[ids]]-x[free]
                if np.max(np.linalg.norm(corr,axis=1))>limit:continue
                seeds=np.zeros(len(a),bool);seeds[free]=True;stop=np.zeros(len(a),bool);stop[ids]=True
                for rings in (1,3,6):
                    freedom=grow(seeds,graph,rings)&~fixed
                    current=corr.copy()
                    for __ in range(rings+1):
                        avg=surface_smooth.average(current,graph);sel=freedom&~stop
                        current[sel]=.65*avg[sel];current[stop]=corr[stop];current[~freedom]=0
                    cand=share_correction(x,x+current,freedom,seams)
                    if np.max(np.linalg.norm(cand-r,axis=1))>limit or not valid(cand):continue
                    if max_queries is not None and queries>=max_queries:return best,len(best_contacts)
                    hit=query(cand);queries+=1;err=float(np.sum((cand-r)**2))
                    if (len(hit),err)<(len(best_contacts),best_err):
                        best,best_contacts,best_err=cand,hit,err
            if not best_contacts:break
        if len(best_contacts)>=len(contacts):break
        x,contacts=best,set(best_contacts)
    return x,len(contacts)
