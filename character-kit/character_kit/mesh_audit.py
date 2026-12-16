"""On-demand overlap-candidate filtering for a triangulated morph mesh.

A BVH overlap query is a diagnostic, not a collision-free certificate.
Adjacent faces (including validated UV seams) are deliberately ignored.
"""
import numpy as np

MAX_TRIANGLES=250000
MAX_PAIRS=2000000

def representatives(n,groups):
    ids=np.arange(n,dtype=np.intp)
    for g in groups:ids[g]=int(np.min(g))
    return ids

def nonadjacent_pairs(pairs,triangles,reps):
    t=np.asarray(triangles,dtype=np.intp).reshape(-1,3)
    r=np.asarray(reps,dtype=np.intp)[t]
    if len(pairs)>MAX_PAIRS:raise ValueError('겹침 후보가 너무 많습니다. 작은 영역 또는 복제 메시에서 검사하세요.')
    out=set()
    for start in range(0,len(pairs),100000):
        a=np.asarray(pairs[start:start+100000],dtype=np.intp).reshape(-1,2)
        if np.any(a<0) or np.any(a>=len(t)):raise ValueError('invalid triangle pair')
        a=a[a[:,0]!=a[:,1]]
        keep=~np.any(r[a[:,0],:,None]==r[a[:,1],None,:],axis=(1,2))
        out.update(map(tuple,np.sort(a[keep],axis=1).tolist()))
    return out


def exclude_exact_translations(base,current,triangles,pairs):
    """Discard only new candidates whose six vertices have identical displacement
    in the stored float32 geometry. Their relative configuration is unchanged.
    No tolerance, near-rigid rotations or genuinely changed pairs are excluded.
    """
    if not pairs:return set(),0
    a=np.asarray(base,dtype=np.float32).astype(np.float64)
    b=np.asarray(current,dtype=np.float32).astype(np.float64)
    delta=b-a;t=np.asarray(triangles,dtype=np.intp).reshape(-1,3)
    keep=set();removed=0
    for i,j in pairs:
        d=delta[t[[i,j]].ravel()]
        if np.isfinite(d).all() and np.all(d==d[0]):removed+=1
        else:keep.add((i,j))
    return keep,removed
