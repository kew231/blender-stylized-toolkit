"""Deterministic mesh operations. No Blender dependency; NumPy only."""
from __future__ import annotations
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import tempfile
import numpy as np

SCHEMA = 1


def topology_hash(n, faces, edges=()):
    h = hashlib.sha256()
    h.update(str(int(n)).encode())
    for collection in (faces, edges):
        h.update(b'|')
        for f in collection:
            h.update(np.asarray([len(f), *f], dtype='<i8').tobytes())
    return h.hexdigest()


def adjacency(verts, edges):
    verts = np.asarray(verts, dtype=float)
    graph = [[] for _ in verts]
    for a, b in edges:
        a, b = int(a), int(b)
        d = float(np.linalg.norm(verts[a]-verts[b]))
        graph[a].append((b, d)); graph[b].append((a, d))
    return graph


def geodesic_weights(graph, seeds, radius, hardness=0.15, allowed=None):
    """Surface-connected falloff, multi-source. Unconnected islands stay zero."""
    if radius <= 0:
        raise ValueError('radius must be positive')
    n = len(graph)
    allowed = np.ones(n, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
    dist = np.full(n, np.inf)
    heap = []
    for s in set(map(int, seeds)):
        if 0 <= s < n and allowed[s]:
            dist[s] = 0; heapq.heappush(heap, (0., s))
    while heap:
        d, i = heapq.heappop(heap)
        if d != dist[i] or d >= radius: continue
        for j, length in graph[i]:
            nd = d + length
            if allowed[j] and nd < radius and nd < dist[j]:
                dist[j] = nd; heapq.heappush(heap, (nd, j))
    x = np.clip((dist/radius-hardness)/max(1-hardness, 1e-6), 0, 1)
    return 1-x*x*(3-2*x)


def reflect_matrix(plane=0.):
    m = np.eye(4); m[0,0] = -1; m[0,3] = 2*plane
    return m


def mirror_delta(matrix, plane=0.):
    s = reflect_matrix(plane)
    return s @ np.asarray(matrix) @ s


def mutual_mirror_map(verts, nearest_indices, distances, tol):
    """Validate nearest reflected-point candidates; reject non-bijective matches."""
    n = len(verts); candidate = np.asarray(nearest_indices, dtype=int)
    dist = np.asarray(distances)
    out = np.full(n, -1, dtype=int)
    for i, j in enumerate(candidate):
        if 0 <= j < n and candidate[j] == i and dist[i] <= tol and dist[j] <= tol:
            out[i] = j
    return out


def mirrored_weights(weights, mapping, original=None):
    weights = np.asarray(weights, dtype=float); mapping = np.asarray(mapping, dtype=int)
    result = np.zeros_like(weights) if original is None else np.asarray(original, dtype=float).copy()
    ok = mapping >= 0
    result[mapping[ok]] = weights[ok]
    return result


def depths(controls):
    """Return parent hierarchy levels; reject cycles and missing parents."""
    levels = {}; active = set()
    def visit(cid):
        if cid in levels: return levels[cid]
        if cid in active: raise ValueError('control hierarchy cycle')
        if cid not in controls: raise ValueError('missing control: '+str(cid))
        active.add(cid)
        p = controls[cid].get('parent')
        levels[cid] = 0 if not p else 1+visit(p)
        active.remove(cid)
        return levels[cid]
    for cid in controls: visit(cid)
    return levels


def inherited_weights(controls, weights, copy=True):
    """A joint/scale parent includes its descendants' affected vertices.
    Preserve raw paint arrays, only modify cached evaluation weights.
    """
    levels=depths(controls)
    result={k:np.asarray(v,dtype=float).copy() for k,v in weights.items()} if copy else weights
    for cid in sorted(levels,key=lambda k:levels[k],reverse=True):
        parent=controls[cid].get('parent')
        if parent in result and cid in result and controls[parent].get('kind') in ('JOINT','SCALE'):
            np.maximum(result[parent],result[cid],out=result[parent])
    return result


def transform_points(points, matrix):
    m = np.asarray(matrix, dtype=float)
    return np.asarray(points) @ m[:3,:3].T + m[:3,3]


def deform(base, controls, currents, weights, protect=None, blend_mode="BALANCED"):
    """Layered linear blend. Transform deltas are evaluated from rest every time.
    Siblings blend with max(1, sum of weights); a child applies its relative delta
    after its parent. Parent weights should include descendant regions for exact
    hierarchical movement. Different roots are blended, not compounded.
    """
    base = np.asarray(base, dtype=float)
    if blend_mode not in ("BALANCED", "DIRECT"):
        raise ValueError("invalid overlap mode")
    # Scale-independent soft activation: avoid jumps as a neutral handle starts moving.
    activation_distance=max(float(np.linalg.norm(np.ptp(base,axis=0)))*.001,1e-9) if len(base) else 1e-9
    out = base.copy()
    levels = depths(controls)
    transforms = {}
    for cid, info in controls.items():
        rest = np.asarray(info['rest'], dtype=float).reshape(4,4)
        current = np.asarray(currents.get(cid, rest), dtype=float).reshape(4,4)
        if not np.isfinite(current).all() or not np.allclose(current[3],[0,0,0,1]) or np.linalg.det(current[:3,:3]) < 1e-8:
            raise ValueError('invalid or singular transform: '+cid)
        transforms[cid] = current @ np.linalg.inv(rest)
    protected = np.zeros(len(base)) if protect is None else np.clip(np.asarray(protect, dtype=float), 0, 1)
    for level in sorted(set(levels.values())):
        displacement = np.zeros_like(out); total = np.zeros(len(out))
        for cid, info in controls.items():
            if levels[cid] != level or not info.get('enabled', True): continue
            if cid not in weights: continue
            w = np.clip(np.asarray(weights[cid], dtype=float),0,1)*float(info.get('strength',1))
            w = np.clip(w,0,1)
            idx = np.flatnonzero(w > 1e-8)
            if not len(idx): continue
            t = transforms[cid]
            parent = info.get('parent')
            if parent: t = t @ np.linalg.inv(transforms[parent])
            # Exact identity is neutral in direct mode; balanced mode still consumes its weight.
            # Preserve the old tolerance/normalization semantics while skipping point transforms.
            if blend_mode == "DIRECT" and np.array_equal(t,np.eye(4)):continue
            if blend_mode == "BALANCED":
                total[idx] += w[idx]
                if np.allclose(t,np.eye(4),atol=1e-9):continue
            delta = transform_points(out[idx],t)-out[idx]
            if blend_mode == "DIRECT":
                # Inactive siblings do not consume overlap budget. A small smooth ramp
                # keeps the transition continuous when another handle begins moving.
                activation=np.clip(np.linalg.norm(delta,axis=1)/activation_distance,0,1)
                activation=activation*activation*(3-2*activation)
                total[idx] += w[idx]*activation
            displacement[idx] += delta*w[idx,None]
        out += displacement/np.maximum(total,1)[:,None]*(1-protected[:,None])
    if not np.isfinite(out).all(): raise ValueError('non-finite deformation')
    return out


def prepare_deform(base, controls, weights, protect=None):
    """Build immutable per-master sparse evaluation data. Rebuild after paint/settings."""
    a=np.asarray(base,dtype=float); ids=list(controls); levels=depths(controls)
    rest=np.array([controls[k]['rest'] for k in ids],dtype=float).reshape(-1,4,4)
    inv=np.linalg.inv(rest) if len(rest) else rest.copy()
    index={k:i for i,k in enumerate(ids)}; parents=[index[controls[k]['parent']] if controls[k].get('parent') else -1 for k in ids]
    groups=[]
    for level in sorted(set(levels.values())):
        total=np.zeros(len(a)); records=[]
        for i,k in enumerate(ids):
            info=controls[k]
            if levels[k]!=level or not info.get('enabled',True) or k not in weights:continue
            w=np.clip(np.clip(np.asarray(weights[k],dtype=float),0,1)*float(info.get('strength',1)),0,1)
            ix=np.flatnonzero(w>1e-8)
            if not len(ix):continue
            val=w[ix].copy();total[ix]+=val;records.append((i,ix,val))
        groups.append((records,np.maximum(total,1)))
    mask=np.ones(len(a)) if protect is None else 1-np.clip(np.asarray(protect,dtype=float),0,1)
    return {'ids':ids,'rest':rest,'inv':inv,'parents':parents,'groups':groups,'mask':mask,'activation':max(float(np.linalg.norm(np.ptp(a,axis=0)))*.001,1e-9) if len(a) else 1e-9}


def deform_prepared(base, currents, prepared, blend_mode='BALANCED'):
    """Same layered deformation as deform(), with cached sparse weights/rest inverses."""
    if blend_mode not in ('BALANCED','DIRECT'):raise ValueError('invalid overlap mode')
    p=prepared; out=np.asarray(base,dtype=float).copy();n=len(p['ids'])
    if not n:return out
    current=np.array([currents.get(k,p['rest'][i]) for i,k in enumerate(p['ids'])],dtype=float).reshape(-1,4,4)
    if not np.isfinite(current).all() or not np.allclose(current[:,3,:],[0,0,0,1]) or np.any(np.linalg.det(current[:,:3,:3])<1e-8):raise ValueError('invalid or singular transform')
    transforms=current @ p['inv'];ident=np.eye(4)
    transforms[np.all(current==p['rest'],axis=(1,2))]=ident
    if np.all(transforms==ident):return out
    inv_parents={}
    neutral=np.all(transforms==ident,axis=(1,2))
    for records,balanced_total in p['groups']:
        delta_sum=np.zeros_like(out); total=np.zeros(len(out)) if blend_mode=='DIRECT' else balanced_total
        for i,ix,w in records:
            t=transforms[i];parent=p['parents'][i]
            if neutral[i] and (parent<0 or neutral[parent]):continue
            if parent>=0:
                if np.array_equal(t,transforms[parent]):continue
                if parent not in inv_parents:inv_parents[parent]=np.linalg.inv(transforms[parent])
                t=t @ inv_parents[parent]
            if blend_mode=='BALANCED':
                if np.allclose(t,ident,atol=1e-9):continue
            elif np.array_equal(t,ident):continue
            delta=transform_points(out[ix],t)-out[ix]
            if blend_mode=='DIRECT':
                act=np.clip(np.linalg.norm(delta,axis=1)/p['activation'],0,1);act=act*act*(3-2*act);total[ix]+=w*act
            delta_sum[ix]+=delta*w[:,None]
        out+=delta_sum/np.maximum(total,1)[:,None]*p['mask'][:,None]
    if not np.isfinite(out).all():raise ValueError('non-finite deformation')
    return out


def smooth_displacement(base, result, edges, influence, iterations=2, strength=.25, protect=None):
    """Smooth displacement (not base geometry), limit to influenced region.
    This is a light regularizer, not an ARAP solver or collision fix.
    """
    base = np.asarray(base, dtype=float); delta = np.asarray(result, dtype=float)-base
    e = np.asarray(edges,dtype=int).reshape(-1,2)
    if not len(e) or not iterations or strength <= 0: return base+delta
    count = np.bincount(e.ravel(), minlength=len(base))
    factor = np.clip(np.asarray(influence,dtype=float),0,1)*strength
    if protect is not None: factor *= 1-np.clip(np.asarray(protect),0,1)
    for _ in range(int(iterations)):
        sums = np.zeros_like(delta)
        np.add.at(sums,e[:,0],delta[e[:,1]]); np.add.at(sums,e[:,1],delta[e[:,0]])
        avg = sums/np.maximum(count,1)[:,None]
        delta += (avg-delta)*factor[:,None]*(count>0)[:,None]
    return base+delta


def socket_frame(points, scale=False, rest_lengths=None):
    """Right-handed frame from ordered, non-collinear triangle; optional uniform
    scale (geometric mean of two independent tangent lengths)."""
    p = np.asarray(points,dtype=float).reshape(3,3)
    if not np.isfinite(p).all(): raise ValueError('non-finite socket coordinates')
    x = p[1]-p[0]; lx = np.linalg.norm(x)
    if lx < 1e-9: raise ValueError('socket edge collapsed')
    x /= lx; y = p[2]-p[0]; y -= x*np.dot(y,x); ly=np.linalg.norm(y)
    if ly < 1e-9: raise ValueError('socket triangle degenerate')
    y /= ly; z = np.cross(x,y)
    factor=1.
    if scale and rest_lengths is not None:
        lengths=np.asarray(rest_lengths,dtype=float)
        if lengths.shape!=(2,) or not np.isfinite(lengths).all() or np.any(lengths<=0): raise ValueError('invalid socket rest lengths')
        factor = float(np.clip(math.sqrt(lx*ly/float(np.prod(lengths))),.1,10.))
    m=np.eye(4); m[:3,:3]=np.column_stack([x,y,z])*factor; m[:3,3]=p.mean(axis=0)
    return m, (float(lx),float(ly))


def quality(base, result, edges, faces=(), min_ratio=.15,max_ratio=4.):
    base=np.asarray(base,dtype=float); result=np.asarray(result,dtype=float)
    e=np.asarray(edges,dtype=int).reshape(-1,2)
    if len(e):
        a=np.linalg.norm(base[e[:,1]]-base[e[:,0]],axis=1)
        b=np.linalg.norm(result[e[:,1]]-result[e[:,0]],axis=1)
        valid=a>1e-9; ratio=b[valid]/a[valid]
        short=int(np.sum(ratio<min_ratio)); long=int(np.sum(ratio>max_ratio))
    else: short=long=0
    degenerate=0
    for f in faces:
        if len(f)<3: continue
        a=base[list(f)]; b=result[list(f)]
        area0=np.linalg.norm(np.cross(a,np.roll(a,-1,axis=0)).sum(axis=0))*.5
        area1=np.linalg.norm(np.cross(b,np.roll(b,-1,axis=0)).sum(axis=0))*.5
        if area0>1e-12 and area1<area0*.015: degenerate+=1
    return {'short_edges':short,'long_edges':long,'collapsed_faces':degenerate,'finite':bool(np.isfinite(result).all())}


def safe_name(name):
    s=''.join(c if c.isalnum() or c in '-_' else '_' for c in str(name)).strip('_-.')[:64]
    return s or 'Kit'


def atomic_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.ck_',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if os.path.exists(temp): os.unlink(temp)


def validate_preset(preset, template, topology, controls, parts):
    if preset.get('schema')!=SCHEMA or preset.get('template')!=template or preset.get('topology')!=topology:
        raise ValueError('preset template/topology mismatch')
    for section, known in [('controls',controls),('parts',parts)]:
        records=preset.get(section,{})
        if not isinstance(records,dict) or set(records)-set(known): raise ValueError('unknown '+section)
        for cid, m in records.items():
            a=np.asarray(m,dtype=float)
            if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]):
                raise ValueError('invalid matrix: '+cid)
            det=float(np.linalg.det(a[:3,:3]))
            if abs(det)<1e-8 or (section=='controls' and det<0):
                raise ValueError('invalid matrix determinant: '+cid)
    return True
