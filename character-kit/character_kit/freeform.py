"""Local, replayable surface edits. Input is the current morph, never the previous preview."""
import numpy as np
from . import core, final_solver, adaptive_engine

MODES=('MOVE','INFLATE','SCALE','TWIST','KEY','PROFILE')

def validate(layers,n):
    if not isinstance(layers,list) or len(layers)>256:
        raise ValueError('자유 변형 레이어는 최대 256개입니다.')
    for r in layers:
        if not isinstance(r,dict) or r.get('mode') not in MODES:
            raise ValueError('알 수 없는 자유 변형 방식')
        if not isinstance(r['label'],str) or not isinstance(r['on'],bool) or not isinstance(r['mirror'],bool):
            raise ValueError('레이어 속성 오류')
        if not 0<=r['gain']<=1:raise ValueError('강도 범위 오류')
        if r['mode']=='PROFILE':
            from . import profile
            profile.checked(r['params'])
            continue
        if r['mode']=='KEY':
            if not isinstance(r['key'],str) or not isinstance(r['hash'],str):raise ValueError('체형 키 정보 오류')
            continue
        seeds=r['seeds']
        if not isinstance(seeds,list) or not 1<=len(seeds)<=n or any(type(i)!=int or not 0<=i<n for i in seeds):
            raise ValueError('선택 정점 정보 오류')
        if not .01<=r['radius']<=100 or not 0<=r['hard']<=.95 or r['axis'] not in ('X','Y','Z'):
            raise ValueError('영향 반경 또는 축 오류')
        for k in ('move','scale'):
            v=np.asarray(r[k],float)
            if v.shape!=(3,) or not np.isfinite(v).all():raise ValueError('변형 벡터 오류')
        if not np.isfinite([r['push'],r['angle']]).all():raise ValueError('변형량 오류')

def weight_field(c,rec,graph,mirror):
    # Stable support on the original surface. A narrow gap between lips, limbs
    # or disconnected accessories cannot shorten the geodesic path.
    seeds=rec['seeds']
    radius=c['diag']*rec['radius']*.01
    key=(tuple(seeds),radius,rec['hard'],rec['mirror'],c['d']['plane'])
    cache=c.setdefault('free_weights',{})
    if key in cache:return cache[key]
    w=core.geodesic_weights(graph,seeds,radius,rec['hard'],c['protect']<1.-1e-8)
    if not np.any(w):raise ValueError('보호 영역 바깥의 정점을 선택하세요.')
    ids=np.flatnonzero(w)
    parts=BrushField([(ids,w[ids],np.asarray(seeds,int),False)])
    if rec['mirror']:
        m=mirror()
        c['free_pairs']=m
        other=m[seeds]
        if (other<0).any():raise ValueError('대칭 정점이 없습니다. 대칭을 끄거나 중앙면을 확인하세요.')
        # Reflect weights exactly on symmetric pairs even if triangulation differs.
        mw=core.mirrored_weights(w,m)
        orphan=m<0
        if orphan.any():
            alt=core.geodesic_weights(graph,other,radius,rec['hard'],c['protect']<1.-1e-8)
            mw[orphan]=alt[orphan]
        ids=np.flatnonzero(mw)
        parts.append((ids,mw[ids],other,True))
    parts.subset=compact_field(c,parts,rec['mirror'])
    if len(cache)>=48:cache.pop(next(iter(cache)))
    cache[key]=parts
    return parts

class BrushField(list):
    subset=None


def compact_field(c,parts,mirror):
    """Precompute a local index map once per cached surface footprint."""
    n=len(c['protect'])
    if sum(len(row[0]) for row in parts)>n*.45:return None
    live=np.zeros(n,bool)
    for ids,_,seeds,_ in parts:
        live[ids]=True
        live[seeds]=True
    if mirror:
        m=c['free_pairs']
        live[m[live & (m>=0)]]=True
    groups=[]
    for batch in c['seam_batches']:
        group=batch[live[batch].any(axis=1)]
        if group.size:
            groups.append(group)
            live[group]=True
    idx=np.flatnonzero(live)
    if len(idx)>n*.5:return None
    lookup=np.full(n,-1,dtype=np.intp)
    lookup[idx]=np.arange(len(idx))
    local=dict(seam_batches=[lookup[b] for b in groups])
    if mirror:
        other=m[idx]
        local['free_pairs']=np.where(other>=0,lookup[other],-1)
    return idx,local,[(lookup[i],w,lookup[j],flag) for i,w,j,flag in parts]


def vertex_normals(x,tri):
    p=x[np.asarray(tri,int)]
    normals=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    v=np.zeros_like(x)
    for ids in np.asarray(tri,int).T:np.add.at(v,ids,normals)
    return v/np.maximum(1e-15,np.linalg.norm(v,axis=1)[:,None])

def edit(c,x,r,parts,normals=None):
    # Use normalized overlap to avoid doubling a drag near the midsagittal plane.
    if r['mode']=='INFLATE' and normals is None:normals=vertex_normals(x,c['triangles'])
    plan=getattr(parts,'subset',None)
    if plan is None:return _edit(c,x,r,parts,normals)
    ids,local,mini=plan
    local['protect']=c['protect'][ids]
    y=x.copy()
    y[ids]=_edit(local,x[ids],r,mini,normals[ids] if normals is not None and r['mode']=='INFLATE' else None)
    return y


def _edit(c,x,r,parts,normals):
    delta=np.zeros_like(x)
    total=np.zeros(len(x));peak=np.zeros(len(x))
    for ids,w,seeds,flipped in parts:
        reflect=np.array([-1.,1.,1.]) if flipped else np.ones(3)
        if r['mode'] in ('SCALE','TWIST'):
            local=(x[ids]-x[seeds].mean(0))*reflect
        if r['mode']=='MOVE':
            motion=np.asarray(r['move'])*reflect
        elif r['mode']=='INFLATE':
            motion=normals[ids]*r['push']
        elif r['mode']=='SCALE':
            motion=local*np.asarray(r['scale'])*.01*reflect
        elif r['mode']=='TWIST':
            axis=np.eye(3)['XYZ'.index(r['axis'])]
            a=r['angle']*w[:,None]*r['gain']
            turn=np.sin(a)*np.cross(axis,local)+(1-np.cos(a))*((local@axis)[:,None]*axis-local)
            motion=turn*reflect/np.maximum(w[:,None]*r['gain'],1e-15)
        else:raise ValueError('잘못된 도구')
        delta[ids]+=motion*w[:,None]
        total[ids]+=w
        peak[ids]=np.maximum(peak[ids],w)
    delta*=((peak/np.maximum(total,1e-15))*r['gain']*(1-np.clip(c['protect'],0,1)))[:,None]
    if r['mirror']:
        # Triangulation-dependent normals can differ even at matched vertices.
        # Project paired offsets onto the reflection constraint. Use the more
        # protected side for both so no mirror stroke bypasses a painted lock.
        m=c['free_pairs']
        ids=np.flatnonzero((m>=0)&(m>=np.arange(len(m))))
        other=m[ids]
        reflect=np.array([-1.,1.,1.])
        pair=.5*(delta[ids]+delta[other]*reflect)
        p=1-c['protect'][ids];q=1-c['protect'][other]
        pair*=(2*np.minimum(p,q)/np.maximum(p+q,1e-15))[:,None]
        delta[ids]=pair
        delta[other]=pair*reflect
    return final_solver.share_correction(x,x+delta,c['protect']<1.-1e-8,c['seam_batches'])

def verify(c,start,end,query=None):
    # Guard the coordinates as actually stored by Blender. Check only the
    # affected star for new folds, but check contacts against the whole body.
    y=np.asarray(end,np.float32).astype(float)
    if not np.isfinite(y).all():raise ValueError('유효하지 않은 좌표')
    a=c['base'];ref=c['geometry_ref']
    if 'distortion_reference' not in ref:
        ref['distortion_reference']=adaptive_engine.distortion_reference(a,c['edges'],c['triangles'])
    changed=np.any(y!=np.asarray(start,np.float32).astype(float),axis=1)
    if not changed.any():return
    active=adaptive_engine.active_reference(ref['distortion_reference'],changed)
    tri=active[2]
    def normal(z):
        p=z[tri]
        return np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    pre=normal(start)
    for z in (y,(start+y)*.5):
        if any(adaptive_engine.distortion_counts(z,active)):
            raise ValueError('과도한 압축 또는 늘어남. 반경을 넓히거나 강도를 줄이세요.')
        if np.any((normal(z)*pre).sum(1)<=0):
            raise ValueError('면 뒤집힘 위험. 이동량을 줄이세요.')
    if query is not None and query(y):
        raise ValueError('새로운 면 겹침 감지. 반경 또는 강도를 조정하세요.')
