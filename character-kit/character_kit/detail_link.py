"""Secondary pivot following and conservative response-based redundancy checks."""
import numpy as np

def eligible(info):
    return bool(info.get('detail_key') and info.get('detail_anchors') and
                not info.get('parent') and info.get('kind')=='SURFACE')

def sample_index(base,point,weights):
    a=np.asarray(base,float);w=np.asarray(weights,float)
    ids=np.flatnonzero(w>1/4096)
    if not len(ids):return None
    return int(ids[np.argmin(np.sum((a[ids]-point)**2,axis=1))])

def response_duplicate(w,v,protect,threshold=.96):
    """A single translated handle produces a response proportional to its
    protected weight mask. Require similar magnitude AND shape; never
    discard merely because the masks overlap."""
    mask=1-np.clip(np.asarray(protect,float),0,1)
    a=np.asarray(w,float)*mask;b=np.asarray(v,float)*mask
    na=float(np.linalg.norm(a));nb=float(np.linalg.norm(b))
    if min(na,nb)<1e-9:return False
    ratio=na/nb
    if not .85<=ratio<=1.18:return False
    cosine=float(np.dot(a,b)/(na*nb))
    residual=float(np.linalg.norm(a-b)/max(na,nb))
    return cosine>=threshold and residual<=.30

def duplicate_of(item,others,protect):
    for other in others:
        if item['group']!=other['group'] or item['side']!=other['side']:continue
        spacing=max(float(item['spacing']),float(other['spacing']))
        if np.linalg.norm(item['point']-other['point'])>1.8*spacing:continue
        if response_duplicate(item['w'],other['w'],protect):return other['id']
    return None

def prune_candidates(items,others,protect):
    """Keep bilateral pairs unless both sides are redundant. Deterministic."""
    kept=[];rejected=[];pool=list(others);bundles={}
    for i in items:bundles.setdefault((i['recipe'],i['fraction']),[]).append(i)
    for bundle in bundles.values():
        hits=[duplicate_of(i,pool,protect) for i in bundle]
        if all(h is not None for h in hits):
            rejected.extend(zip(bundle,hits));continue
        kept.extend(bundle)
        pool.extend(dict(i,id=i['key']) for i in bundle)
    return kept,rejected

def augment(controls,weights,base,plane,strength):
    """Optional coordinated local support. Never mutate persistent paint.
    Only auto secondary face masks add a bounded contribution to their
    registered primary anchors. Manual anchors and opposite side protected."""
    strength=float(np.clip(strength,0,.65))
    if strength==0:return
    a=np.asarray(base,float)
    for cid,info in controls.items():
        if not eligible(info) or info.get('detail_group')!='FACE' or info.get('weight_source')!='AUTO' or not info.get('enabled',True):continue
        if cid not in weights:continue
        anchors=[k for k in info['detail_anchors'] if k in weights and not controls[k].get('detail_key')]
        if not anchors:continue
        point=np.asarray(info['rest'],float)[:3,3]
        dist=np.array([np.linalg.norm(np.asarray(controls[k]['rest'],float)[:3,3]-point) for k in anchors])
        scores=1/np.maximum(dist,1e-8);scores/=scores.max()
        for k,f in zip(anchors,scores):
            v=controls[k]
            if v.get('weight_source') in {'MANUAL','PATCH'} or not v.get('enabled',True):continue
            side=int(v.get('volume_side') or v.get('weight_side') or 0)
            if not side:
                x=float(np.asarray(v['rest']) [0,3])-plane
                # Legacy lateral controls may not have an explicit side flag.
                if v.get('pair') and abs(x)>1e-8:side=1 if x>0 else -1
            support=weights[cid]*(strength*float(f))
            if side:support=np.where(side*(a[:,0]-plane)>0,support,0.)
            np.maximum(weights[k],support,out=weights[k])
