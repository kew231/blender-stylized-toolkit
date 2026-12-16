"""Facial attachment hierarchy, rest-frame surface bindings and quality selection.
NumPy only; the Blender integration supplies explicit user-selected surface triangles.
"""
import numpy as np
try:
    from .eye import fit_socket
except ImportError:
    from eye import fit_socket


def apply(points,m):
    return np.asarray(points) @ m[:3,:3].T+m[:3,3]


def socket_tree(base,current,sockets):
    """Body-local displacement frames. Children fit residuals in parent's frame.
    FOLLOW children inherit parent exactly; EYE prevents residual rotation.
    """
    base=np.asarray(base,float); current=np.asarray(current,float)
    out={}; visiting=set()
    def visit(sid):
        if sid in out:return out[sid]
        if sid in visiting or sid not in sockets:raise ValueError('socket cycle or missing parent')
        visiting.add(sid); s=sockets[sid]; parent=s.get('parent'); p=visit(parent) if parent else np.eye(4)
        mode=s.get('mode','RIGID'); ids=np.asarray(s.get('indices',[]),dtype=int)
        if mode=='FOLLOW':
            if not parent: raise ValueError('FOLLOW socket needs a parent')
            result=p.copy()
        else:
            if mode not in ('RIGID','SCALE','EYE','EYE_SCALE'):raise ValueError('unknown socket mode')
            if ids.ndim!=1 or len(ids)<3 or len(set(ids.tolist()))!=len(ids) or min(ids)<0 or max(ids)>=len(base):raise ValueError('invalid socket anchors')
            local=apply(current[ids],np.linalg.inv(p))
            result=p @ fit_socket(base[ids],local,mode,s.get('weights'))
        if not np.isfinite(result).all():raise ValueError('invalid socket frame')
        visiting.remove(sid);out[sid]=result;return result
    for sid in sockets:visit(sid)
    return out


def frames(tri):
    tri=np.asarray(tri,float); x=tri[:,1]-tri[:,0]; n=np.cross(x,tri[:,2]-tri[:,0]); lx=np.linalg.norm(x,axis=1); ln=np.linalg.norm(n,axis=1)
    if np.any(lx<1e-12) or np.any(ln<1e-16):raise ValueError('surface triangle collapsed')
    x=x/lx[:,None]; n=n/ln[:,None]; y=np.cross(n,x)
    return np.stack((x,y,n),axis=2)


def barycentric(points,tri):
    tri=np.asarray(tri,float); v=tri[:,1:]-tri[:,:1]; d=np.asarray(points,float)-tri[:,0]
    a=np.sum(v[:,0]*v[:,0],1); b=np.sum(v[:,0]*v[:,1],1); c=np.sum(v[:,1]*v[:,1],1)
    e=np.sum(d*v[:,0],1); f=np.sum(d*v[:,1],1); det=a*c-b*b
    if np.any(det<=1e-28):raise ValueError('invalid surface triangle')
    u=(c*e-b*f)/det; w=(a*f-b*e)/det
    return np.column_stack((1-u-w,u,w))


def surface_frames(surface,triangles,bary,normal_triangles=None):
    """Use smoothly interpolated vertex normals from the selected patch.
    The fallback face frame preserves a defined orientation at sharp corners.
    """
    surf=np.asarray(surface,float); tris=np.asarray(triangles,int); t=surf[tris]; basis=frames(t)
    if normal_triangles is None:return basis
    nt=np.asarray(normal_triangles,int).reshape(-1,3); q=surf[nt]
    n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]); accum=np.zeros_like(surf)
    for i in range(3):np.add.at(accum,nt[:,i],n)
    length=np.linalg.norm(accum,axis=1); accum/=np.maximum(length,1e-30)[:,None]
    sm=np.einsum('ni,nij->nj',bary,accum[tris]); ln=np.linalg.norm(sm,axis=1); sm/=np.maximum(ln,1e-30)[:,None]
    face_normal=basis[:,:,2]; ok=(ln>1e-12)&(np.sum(sm*face_normal,1)>.2)
    normal=np.where(ok[:,None],sm,face_normal)
    x=basis[:,:,0]; x=x-normal*np.sum(x*normal,axis=1)[:,None]; lx=np.linalg.norm(x,axis=1)
    bad=lx<1e-12; x[bad]=basis[bad,:,0]; normal[bad]=face_normal[bad];lx=np.linalg.norm(x,axis=1)
    x/=lx[:,None]; y=np.cross(normal,x)
    return np.stack((x,y,normal),axis=2)


def source_depth(points,basis,original_offset):
    """Estimate thin asset thickness from its own best-fit plane, not the
    target skin's changing distance. This avoids preserving a flat brow's
    pre-fit gap variation on a curved face. Nonplanar assets remain approximate.
    """
    p=np.asarray(points,float)
    if len(p)<3:depth=original_offset[:,2]
    else:
        q=p-p.mean(0); _,s,vt=np.linalg.svd(q,full_matrices=False)
        if len(s)<2 or s[1]<1e-12:depth=original_offset[:,2]
        else:
            n=vt[-1]; mean=basis[:,:,2].mean(0); ln=np.linalg.norm(mean)
            if ln<1e-12:raise ValueError('inconsistent selected surface normals')
            mean/=ln
            if np.dot(n,mean)<0:n=-n
            if np.dot(n,mean)<.35:n=mean
            depth=q @ n
    return depth-depth.min()


def bind_surface(points,surface,triangles,closest,gap=0.,strength=1.,keep_depth=True,normal_triangles=None):
    """Closest points come from a restricted BVH; transfer rest-frame offsets.
    Source thickness is approximated by its best-fit plane for thin assets.
    """
    points=np.asarray(points,float); tris=np.asarray(triangles,int); surf=np.asarray(surface,float)
    t=surf[tris]; close=np.asarray(closest,float); bary=barycentric(close,t)
    # Blender BVH nearest points use float32; tiny triangles near the face can
    # produce out-of-range barycentric coordinates from harmless roundoff.
    clipped=np.clip(bary,0,1); clipped/=np.maximum(clipped.sum(1),1e-30)[:,None]
    projected=np.einsum('ni,nij->nj',clipped,t)
    length=np.max(np.linalg.norm(t-np.roll(t,1,axis=1),axis=2),axis=1)
    tolerance=5e-7*np.maximum(1.,np.max(np.abs(t),axis=(1,2)))+length*1e-3
    if np.any(np.linalg.norm(projected-close,axis=1)>tolerance):raise ValueError('projection outside triangle')
    bary=clipped; close=projected
    basis=surface_frames(surf,tris,bary,normal_triangles)
    offset=np.einsum('nji,nj->ni',basis,points-close)
    snap=np.zeros_like(offset)
    snap[:,2]=source_depth(points,basis,offset)+gap if keep_depth else gap
    offset=offset+(snap-offset)*float(np.clip(strength,0,1))
    binding={'triangles':tris.tolist(),'bary':bary.tolist(),'offset':offset.tolist()}
    if normal_triangles is not None:binding['normal_triangles']=np.asarray(normal_triangles,int).tolist()
    return binding


def surface_points(surface,binding):
    surf=np.asarray(surface,float); tris=np.asarray(binding['triangles'],int); t=surf[tris]
    bary=np.asarray(binding['bary'],float); off=np.asarray(binding['offset'],float)
    if bary.shape!=(len(t),3) or off.shape!=bary.shape or not np.isfinite(bary).all() or not np.isfinite(off).all():raise ValueError('invalid surface binding')
    return np.einsum('ni,nij->nj',bary,t)+np.einsum('nij,nj->ni',surface_frames(surf,tris,bary,binding.get('normal_triangles')),off)


def edge_metrics(base,result,edges,active):
    e=np.asarray(edges,int).reshape(-1,2); a=np.asarray(base,float); b=np.asarray(result,float)
    if not len(e):return (0.,0.)
    x=np.linalg.norm(a[e[:,1]]-a[e[:,0]],axis=1); y=np.linalg.norm(b[e[:,1]]-b[e[:,0]],axis=1)
    ok=(x>1e-10)&np.any(np.asarray(active)[e]>1e-8,axis=1)
    if not np.any(ok):return (0.,0.)
    q=np.abs(np.log(np.maximum(y[ok]/x[ok],1e-12)))
    return float(np.percentile(q,95)),float(q.max())


def select_regularized(base,raw,refined,edges,active):
    """Never choose a smoothing result that worsens either P95 or worst edge
    log strain vs raw. This is not an anatomical or collision guarantee."""
    baseline=edge_metrics(base,raw,edges,active); best=np.asarray(raw,float); score=baseline
    for alpha in (1.,.75,.5,.25):
        q=raw+(refined-raw)*alpha; m=edge_metrics(base,q,edges,active)
        if m[0]<=baseline[0]+1e-10 and m[1]<=baseline[1]+1e-10 and sum(m)<sum(score):best=q;score=m
    return best


def shape_coordinates(base,current,reference=None):
    a=np.asarray(base,float); b=np.asarray(current,float); r=a if reference is None else np.asarray(reference,float)
    if a.shape!=b.shape or r.shape!=a.shape or not all(np.isfinite(x).all() for x in (a,b,r)):raise ValueError('invalid shape capture')
    return a+(b-r)


def clip_region(weights,base,edges,allowed,feather=0.):
    """Limit one handle to a user-defined patch; geodesic border feather.
    No vertices outside the patch receive any influence.
    """
    import heapq
    a=np.asarray(base,float); w=np.asarray(weights,float).copy(); mask=np.asarray(allowed,bool)
    if mask.shape!=(len(a),) or w.shape!=(len(a),):raise ValueError('invalid patch')
    w[~mask]=0
    if feather<=0:return w
    dist=np.full(len(a),np.inf); graph=[[] for _ in a]; heap=[]
    for i,j in edges:
        length=float(np.linalg.norm(a[i]-a[j])); graph[i].append((j,length));graph[j].append((i,length))
        if mask[i]!=mask[j]:
            k=i if mask[i] else j
            if length*.5<dist[k]:dist[k]=length*.5;heapq.heappush(heap,(dist[k],k))
    while heap:
        d,i=heapq.heappop(heap)
        if d!=dist[i] or d>=feather:continue
        for j,l in graph[i]:
            q=d+l
            if mask[j] and q<dist[j] and q<feather:dist[j]=q;heapq.heappush(heap,(q,j))
    x=np.clip(dist/feather,0,1);w*=x*x*(3-2*x)
    return w


def severe_quality(base,result,edges,triangles,min_edge=.15,max_edge=4.,min_area=.015):
    """Vectorized degeneracy screen. Does not detect self-intersection."""
    a=np.asarray(base,float); b=np.asarray(result,float); e=np.asarray(edges,int).reshape(-1,2); t=np.asarray(triangles,int).reshape(-1,3)
    if not np.isfinite(b).all():raise ValueError('non-finite deformation')
    al=np.linalg.norm(a[e[:,1]]-a[e[:,0]],axis=1); bl=np.linalg.norm(b[e[:,1]]-b[e[:,0]],axis=1); valid=al>1e-10
    ratio=bl[valid]/al[valid]
    def area(v):
        p=v[t];return np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
    aa=area(a);ba=area(b); valid=aa>1e-16
    return {'short':int(np.sum(ratio<min_edge)),'long':int(np.sum(ratio>max_edge)),'collapsed':int(np.sum(ba[valid]/aa[valid]<min_area))}


def mix_relative_shapes(preview,records):
    """Apply Blender-style relative key differences to a controller preview.
    Each record is (key coordinates, relative coordinates, value, mask or None).
    Not a modifier/armature evaluator.
    """
    out=np.asarray(preview,float).copy()
    for coords,rel,value,mask in records:
        a=np.asarray(coords,float); b=np.asarray(rel,float); v=float(value)
        if a.shape!=out.shape or b.shape!=out.shape or not np.isfinite(v) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('invalid relative shape key')
        delta=(a-b)*v
        if mask is not None:
            w=np.asarray(mask,float)
            if w.shape!=(len(out),) or not np.isfinite(w).all():raise ValueError('invalid shape key mask')
            delta*=np.clip(w,0,1)[:,None]
        out+=delta
    return out


def quality_reference(base,edges,triangles):
    """Invariant geometry used by both regularization and the severe-quality guard."""
    a=np.asarray(base,float);e=np.asarray(edges,int).reshape(-1,2);t=np.asarray(triangles,int).reshape(-1,3)
    length=np.linalg.norm(a[e[:,1]]-a[e[:,0]],axis=1)
    p=a[t];area=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
    return e,t,length,area

def select_regularized_cached(base,raw,refined,active,reference):
    e,_,length,_=reference
    ok=(length>1e-10)&((active[e[:,0]]>1e-8)|(active[e[:,1]]>1e-8))
    ix=e[ok];x=length[ok]
    if not len(ix):return np.asarray(raw,float)
    # Gather affected endpoints once; construct full mesh only for winner.
    left=raw[ix[:,0]];right=raw[ix[:,1]]
    dl=refined[ix[:,0]]-left;dr=refined[ix[:,1]]-right
    def metrics(l,r):
        q=np.abs(np.log(np.maximum(np.linalg.norm(r-l,axis=1)/x,1e-12)))
        return float(np.percentile(q,95)),float(q.max())
    baseline=metrics(left,right);score=baseline;best_alpha=0.
    for alpha in (1.,.75,.5,.25):
        m=metrics(left+dl*alpha,right+dr*alpha)
        if m[0]<=baseline[0]+1e-10 and m[1]<=baseline[1]+1e-10 and sum(m)<sum(score):
            best_alpha=alpha;score=m
    return raw+(refined-raw)*best_alpha if best_alpha else np.asarray(raw,float)

def severe_quality_cached(base,result,reference,min_edge=.15,max_edge=4.,min_area=.015):
    a=np.asarray(base,float);b=np.asarray(result,float);e,t,length,area=reference
    if not np.isfinite(b).all():raise ValueError('non-finite deformation')
    changed=np.any(a!=b,axis=1)
    # Unchanged edges and triangles have ratio 1. For unusual thresholds
    # use the original full check, preserving public function semantics.
    if not (min_edge<=1<=max_edge and min_area<=1):
        return severe_quality(a,b,e,t,min_edge,max_edge,min_area)
    ok=(length>1e-10)&(changed[e[:,0]]|changed[e[:,1]])
    ix=e[ok];ratio=np.linalg.norm(b[ix[:,1]]-b[ix[:,0]],axis=1)/length[ok]
    ok=(area>1e-16)&(changed[t[:,0]]|changed[t[:,1]]|changed[t[:,2]])
    tri=b[t[ok]];new_area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    return {'short':int(np.sum(ratio<min_edge)),'long':int(np.sum(ratio>max_edge)),'collapsed':int(np.sum(new_area/area[ok]<min_area))}
