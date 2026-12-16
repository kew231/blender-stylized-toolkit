"""Adaptive local surface masks and safe neutral-pivot relocation."""
import numpy as np

def face_radius_percent(base,diag,radius,head_only,head_fraction,bust_fraction=1.):
    if head_only and bust_fraction>=1.:return float(radius)
    a=np.asarray(base,float);span=np.ptp(a[:,2])
    head=a[a[:,2]>=a[:,2].max()-span*float(np.clip(bust_fraction,.4,1.) if head_only else np.clip(head_fraction,.1,.55))]
    if not len(head):return float(radius)
    scale=float(np.clip(np.linalg.norm(np.ptp(head,axis=0))/max(diag,1e-12),.12,1.))
    return max(.1,float(radius)*scale)

def effective_radius(graph,seeds,radius):
    lengths=[d for i in seeds for _,d in graph[int(i)] if d>1e-12]
    if not lengths:return float(radius)
    return max(float(radius),min(float(radius)*3,2.6*float(np.median(lengths))))

def side_cap(base,w,plane,side,feather):
    w=np.clip(np.asarray(w,float),0,1)
    if not side:return w
    d=side*(np.asarray(base,float)[:,0]-plane)
    t=np.clip(d/max(feather,1e-12),0,1)
    return np.minimum(w,t*t*(3-2*t))

def relocate(base_old,base_new,point,weights):
    a=np.asarray(base_old,float);b=np.asarray(base_new,float);w=np.clip(np.asarray(weights,float),0,1)
    if a.shape!=b.shape or w.shape!=(len(a),) or not np.isfinite(b).all():
        raise ValueError('invalid neutral relocation inputs')
    w=w*w
    if w.sum()>1e-12:return np.asarray(point,float)+np.average(b-a,axis=0,weights=w)
    i=int(np.argmin(np.linalg.norm(a-point,axis=1)))
    return np.asarray(point,float)+b[i]-a[i]

def centerline(base,plane,front=-1):
    a=np.asarray(base,float);lo=a.min(0);hi=a.max(0)
    pad=max(np.linalg.norm(hi-lo)*.015,1e-6)
    y=lo[1]-pad if front<0 else hi[1]+pad
    return ((float(plane),float(y),float(lo[2]-pad)),(float(plane),float(y),float(hi[2]+pad)))

# Broader anatomical regions should have longer, smoother support than
# detail controls. Values are editable initial suggestions, not anatomy AI.
FACE_RADIUS_MULTIPLIER={
    'CHIN':1.8,'JAW':2.0,'CHEEK':1.9,'FOREHEAD':1.9,'ORBIT':1.65,
    'EYE_IN':1.2,'EYE_OUT':1.25,'EYE_UP':1.2,'EYE_LOW':1.2,
    'BROW':1.35,'NOSE_ROOT':1.25,'NOSE_BRIDGE':1.35,'NOSE':1.35,
    'NOSE_WING':1.25,'PHILTRUM':1.2,'MOUTH_CENTER':1.45,
    'MOUTH':1.25,'LIP_UP':1.15,'LIP_LOW':1.15,'EAR':1.5,
}
def wizard_radius(base,diag,region,radius,head_only,head_fraction,bust_fraction=1.):
    if region not in FACE_RADIUS_MULTIPLIER:return float(radius)
    return face_radius_percent(base,diag,radius*FACE_RADIUS_MULTIPLIER[region],head_only,head_fraction,bust_fraction)


def seam_pairs(base,faces,tolerance):
    """Match uniquely reversed boundary edges, including sharp creases.
    Spatial neighbor lookup crosses quantization-cell boundaries. Ambiguous
    edges, same-winding overlays and near-opposite face normals stay separate.
    """
    a=np.asarray(base,float)
    if not len(a) or tolerance<=0:return np.empty((0,2),int)
    edges={};normals={}
    # Most faces are interior. Compute normals only for actual matching boundary faces.
    def normal(fi):
        if fi not in normals:
            poly=a[list(faces[fi])]
            n=np.sum(np.cross(poly-poly[0],np.roll(poly,-1,axis=0)-poly[0]),axis=0)
            normals[fi]=n/max(np.linalg.norm(n),1e-30)
        return normals[fi]
    for fi,f in enumerate(faces):
        f=tuple(map(int,f))
        if len(f)<3:continue
        for i,j in zip(f,f[1:]+f[:1]):
            key=(min(i,j),max(i,j))
            edges[key]=None if key in edges else (i,j,fi)
    boundary=[v for v in edges.values() if v is not None]
    q=np.floor((a-a.min(0))/tolerance).astype(np.int64)
    buckets={};outgoing={}
    for i,j,f in boundary:outgoing.setdefault(i,[]).append((i,j,f))
    for i in outgoing:buckets.setdefault(tuple(q[i]),[]).append(i)
    near={}
    for i in outgoing:
        x,y,z=map(int,q[i]);candidates=[]
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for dz in (-1,0,1):
                    candidates.extend(buckets.get((x+dx,y+dy,z+dz),()))
        near[i]=[j for j in candidates if np.linalg.norm(a[i]-a[j])<=tolerance]
    options={}
    for i,j,f in boundary:
        opts=[]
        for v in near.get(j,()):
            for edge in outgoing[v]:
                _,u,g=edge
                if f!=g and (v,u)!=(j,i) and np.linalg.norm(a[u]-a[i])<=tolerance:
                    opts.append(edge)
        options[(i,j,f)]=opts
    pairs=set()
    for (i,j,f),opts in options.items():
        if len(opts)!=1 or len(options.get(opts[0],()))!=1:continue
        v,u,g=opts[0]
        if np.dot(normal(f),normal(g))<=-.95:continue
        for x,y in ((i,u),(j,v)):
            if x!=y:pairs.add((min(x,y),max(x,y)))
    return np.asarray(sorted(pairs),int).reshape(-1,2)


def seam_groups(n,pairs):
    parent=np.arange(n)
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,j in pairs:
        x,y=find(i),find(j)
        if x!=y:parent[y]=x
    out={}
    for i in np.unique(np.asarray(pairs,int).ravel()):
        out.setdefault(find(i),[]).append(int(i))
    return tuple(np.asarray(v,int) for v in out.values() if len(v)>1)

def link_graph(graph,pairs):
    # Zero-length virtual edges allow Dijkstra to reach the other UV island
    # with the same distance. Geometry and actual adjacency stay untouched.
    for i,j in pairs:
        graph[i].append((int(j),0.));graph[j].append((int(i),0.))
    return graph

def support_radius(graph,seeds,radius):
    # Larger transition bands on dense as well as coarse topology. Cap the
    # expansion so a detail control cannot become a whole-body control.
    lengths=[d for i in seeds for _,d in graph[int(i)] if d>1e-12]
    return max(float(radius)*1.25,min(float(radius)*4,4*float(np.median(lengths)))) if lengths else float(radius)*1.25

def synchronize_weights(w,groups):
    out=np.asarray(w,float).copy()
    for ids in groups:out[ids]=np.max(out[ids])
    return out

def synchronize_displacement(base,raw,result,groups,protect,tol):
    """Keep already coherent seams coherent through displacement smoothing.
    Do not override intentionally different painted raw displacements or masks.
    """
    a=np.asarray(base,float);original=np.asarray(raw,float)-a;delta=np.asarray(result,float)-a
    for ids in groups:
        if np.max(np.linalg.norm(original[ids]-original[ids[0]],axis=1))>tol:continue
        if np.ptp(protect[ids])>1e-6:continue
        delta[ids]=delta[ids].mean(0)
    return a+delta


def prepare_seam_batches(groups):
    """Group disjoint seam islands by cardinality for vectorized calculations."""
    by_size={}
    for ids in groups:by_size.setdefault(len(ids),[]).append(ids)
    return tuple(np.asarray(v,dtype=np.intp) for _,v in sorted(by_size.items()))

def synchronize_displacement_batched(base,raw,result,batches,protect,tol):
    a=np.asarray(base,float);original=np.asarray(raw,float)-a;delta=np.asarray(result,float)-a
    for ids in batches:
        # Identical per-group criteria to synchronize_displacement.
        initial=original[ids]
        coherent=np.max(np.linalg.norm(initial-initial[:,:1],axis=2),axis=1)<=tol
        coherent &= np.ptp(protect[ids],axis=1)<=1e-6
        selected=ids[coherent]
        if len(selected):delta[selected]=delta[selected].mean(axis=1)[:,None,:]
    return a+delta
