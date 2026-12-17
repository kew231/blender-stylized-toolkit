"""Geometry-based limb support for extended T/A-pose arms.

This is an opt-in adaptive weight method, not a bone rig or anatomical AI.
Only confidently lateral arms are detected. Low-confidence poses use local
weights; existing manual masks are never replaced by the repair operator.
"""
import numpy as np

REGIONS=frozenset(('SHOULDER','ELBOW','WRIST','HAND'))
FRACTIONS={'SHOULDER':0.,'ELBOW':.43,'WRIST':.65,'HAND':.82}

def _detect_legacy(base,plane,side):
    a=np.asarray(base,float)
    if len(a)<32 or side not in (-1,1):return None
    lo=a[:,2].min();height=float(np.ptp(a[:,2]))
    if height<1e-8:return None
    x=side*(a[:,0]-plane);z=(a[:,2]-lo)/height
    upper=(x>0)&(z>.42)&(z<.91)
    if upper.sum()<24:return None
    tip=float(np.max(x[upper]))
    if tip<height*.30:return None
    root=tip*.21
    span=tip-root
    # Trace cross sections from outer arm inward. Continuity rejects isolated
    # outlying geometry and torso/leg slices.
    xs=np.linspace(root,tip*.985,25)
    centers=[];widths=[];previous=None
    for t in xs[::-1]:
        ids=np.flatnonzero(upper&(np.abs(x-t)<=max(span*.035,height*.009)))
        if previous is not None:
            ids=ids[np.abs(a[ids,2]-previous[1])<height*.115]
        if len(ids)<3:return None
        yz=np.median(a[ids,1:3],axis=0)
        radius=np.percentile(np.linalg.norm(a[ids,1:3]-yz,axis=1),95)
        if previous is not None and abs(yz[1]-previous[1])>height*.10:return None
        centers.append(yz);widths.append(radius);previous=yz
    yz=np.asarray(centers[::-1]);widths=np.asarray(widths[::-1])
    if np.median(widths[4:20])>height*.105:return None
    if not .60<((yz[0,1]-lo)/height)<.90:return None
    # In an A-pose the root may be above the hand; reject a steep/reversed path.
    if yz[-1,1]>yz[0,1]+height*.12 or abs(yz[0,1]-yz[-1,1])>span*.95:return None
    return {'side':side,'plane':float(plane),'height':height,'root':root,'tip':tip,'xs':xs,'yz':yz,'widths':widths}

def _finish(profile):
    """Precompute a gently regularized 3D centerline and cumulative length."""
    xs=np.asarray(profile['xs'],float)
    yz=np.asarray(profile['yz'],float).copy()
    # suppress narrow cross-section sampling jitter, preserve endpoints
    for _ in range(2):
        yz[1:-1]=.25*yz[:-2]+.5*yz[1:-1]+.25*yz[2:]
    path=np.column_stack((profile['plane']+profile['side']*xs,yz))
    lengths=np.linalg.norm(np.diff(path,axis=0),axis=1)
    profile['path']=path
    profile['arc']=np.r_[0.,np.cumsum(lengths)]
    profile['length']=float(profile['arc'][-1])
    return profile

def _detect_slices(base,plane,side):
    """Trace lateral arms, including steeper A poses, from distal to proximal."""
    a=np.asarray(base,float)
    old=_detect_legacy(a,plane,side)
    if old is not None and abs(old['yz'][-1,1]-old['yz'][0,1])<.25*(old['tip']-old['root']):return _finish(old)
    if a.ndim!=2 or a.shape[1]!=3 or len(a)<32 or side not in (-1,1) or not np.isfinite(a).all():return None
    lo=float(a[:,2].min());height=float(np.ptp(a[:,2]))
    if height<=1e-8:return None
    x=side*(a[:,0]-plane);z=(a[:,2]-lo)/height
    # Hands may fall below the pelvis in a steep A pose. The outer lateral
    # silhouette, not an upper-body height cutoff, supplies the distal seed.
    upper=(x>0)&(z>.18)&(z<.92)
    if upper.sum()<24:return None
    tip=float(np.max(x[upper]))
    if tip<height*.235:return None
    root=max(tip*.21,height*.09)
    span=tip-root
    if span<height*.14:return None
    xs=np.linspace(root,tip*.985,33);centers=[];widths=[];previous=None
    for t in xs[::-1]:
        ids=np.flatnonzero(upper&(np.abs(x-t)<=max(span*.043,height*.009)))
        if previous is not None:
            ids=ids[np.abs(a[ids,2]-previous[1])<height*.095]
            ids=ids[np.abs(a[ids,1]-previous[0])<height*.09]
        if len(ids)<3:return None
        yz=np.median(a[ids,1:3],axis=0)
        rad=float(np.percentile(np.linalg.norm(a[ids,1:3]-yz,axis=1),95))
        if previous is not None and np.linalg.norm(yz-previous)>height*.085:return None
        centers.append(yz);widths.append(rad);previous=yz
    yz=np.asarray(centers[::-1]);widths=np.asarray(widths[::-1])
    if not .60<(yz[0,1]-lo)/height<.90:return None
    if yz[-1,1]>yz[0,1]+height*.12 or yz[0,1]-yz[-1,1]>span*2.8:return None
    if np.median(widths[5:-5])>height*.085:return None
    # Reject zigzags / jumping to a leg, torso or isolated accessory.
    dz=np.diff(yz[:,1])
    if np.sum(np.maximum(dz,0))>height*.14:return None
    return _finish({'side':side,'plane':float(plane),'height':height,'root':root,'tip':tip,'xs':xs,'yz':yz,'widths':widths})

def detect_oblique(base,plane,side):
    """Conservative diagonal tube fitting for sparse / steep A-pose arms.
    Uses adaptive cross-section slabs in the shoulder-to-hand direction.
    Does not claim to resolve hanging arms touching the torso."""
    a=np.asarray(base,float)
    if a.ndim!=2 or a.shape[1]!=3 or len(a)<32 or side not in (-1,1) or not np.isfinite(a).all():return None
    lo=float(a[:,2].min());h=float(np.ptp(a[:,2]))
    if h<=1e-8:return None
    x=side*(a[:,0]-plane);z=(a[:,2]-lo)/h
    outer=(x>h*.10)&(z>.18)&(z<.91)
    if outer.sum()<24:return None
    tipx=float(x[outer].max())
    if tipx<h*.14:return None
    distal=outer&(x>=tipx-max(h*.022,tipx*.08))
    if distal.sum()<3:return None
    tip=np.median(a[distal],axis=0)
    # The shoulder root is estimated in the upper torso band, excluding
    # outer arm samples. Its lateral coordinate scales with the silhouette.
    rootx=max(h*.075,min(tipx*.35,h*.125))
    candidates=[]
    for rz in (.76,.79,.73,.82):
        ids=np.flatnonzero((np.abs(x-rootx)<h*.035)&(np.abs(z-rz)<.045))
        if len(ids)<4:continue
        root=np.array([plane+side*rootx,np.median(a[ids,1]),lo+rz*h])
        v=tip-root;length=np.linalg.norm(v)
        if not h*.22<length<h*.64 or v[0]*side<h*.035:continue
        axis=v/length;delta=a-root;along=np.sum(delta*axis,axis=1)
        radial=np.linalg.norm(delta-along[:,None]*axis,axis=1)
        path=[];width=[];valid=True
        for t in np.linspace(0,length,19):
            target=root+t*axis
            # Adapt to coarse meshes without selecting distant body islands.
            sel=np.flatnonzero((x>rootx-h*.025)&(np.abs(along-t)<max(length*.055,h*.016))&(radial<h*.095))
            if len(sel)<3:
                sel=np.flatnonzero((x>rootx-h*.025)&(np.abs(along-t)<max(length*.09,h*.025))&(radial<h*.095))
            if len(sel)<3:valid=False;break
            yz=np.median(a[sel],axis=0)
            q=yz+axis*(t-np.dot(yz-root,axis))
            if path and np.linalg.norm(q-path[-1])>h*.095:valid=False;break
            path.append(q);width.append(float(np.percentile(np.linalg.norm(a[sel]-q,axis=1),85)))
        if not valid:continue
        path=np.asarray(path);width=np.asarray(width)
        if np.median(width[3:-3])>h*.065:continue
        if np.max(np.linalg.norm(np.diff(path,axis=0),axis=1))>h*.095:continue
        for _ in range(2):path[1:-1]=.25*path[:-2]+.5*path[1:-1]+.25*path[2:]
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        if arc[-1]<h*.22 or arc[-1]>h*.7:continue
        profile={'side':side,'plane':float(plane),'height':h,'root':rootx,'tip':tipx,
                 'xs':side*(path[:,0]-plane),'yz':path[:,1:],'widths':width,
                 'path':path,'arc':arc,'length':float(arc[-1]),'oblique':True}
        candidates.append((float(np.median(width[3:-3]))+.15*abs(rz-.77)*h,profile))
    return min(candidates,key=lambda v:v[0])[1] if candidates else None

def detect(base,plane,side):
    p=_detect_slices(base,plane,side)
    return p if p is not None else detect_oblique(base,plane,side)


def project(base,profile):
    """Closest longitudinal coordinate on the actual 3D arm centerline.
    Extend the first and last segments so shoulder transition and fingertips
    do not collapse onto the endpoints. Return arc distance and radial distance.
    """
    a=np.asarray(base,float);path=profile['path'];arc=profile['arc']
    best=np.full(len(a),np.inf);along=np.zeros(len(a))
    for i,(u,v) in enumerate(zip(path[:-1],path[1:])):
        delta=v-u;length=float(np.linalg.norm(delta))
        if length<1e-10:continue
        t=((a-u)@delta)/(length*length)
        t=np.clip(t,-np.inf if i==0 else 0.,np.inf if i==len(path)-2 else 1.)
        distance=np.sum((a-(u+t[:,None]*delta))**2,axis=1)
        improve=distance<best
        best[improve]=distance[improve];along[improve]=arc[i]+t[improve]*length
    return along,np.sqrt(best)

def from_landmarks(base,plane,side,anchors):
    """Conservative fallback for user-placed shoulder/elbow/wrist/hand.
    Never infer a hanging/bent arm from a single ambiguous point.
    """
    names=('SHOULDER','ELBOW','WRIST','HAND')
    if any(k not in anchors for k in names):return None
    a=np.asarray(base,float);p=np.array([anchors[k] for k in names],float)
    if p.shape!=(4,3) or not np.isfinite(p).all():return None
    height=float(np.ptp(a[:,2]));lo=a[:,2].min()
    if height<1e-8 or np.any(side*(p[:,0]-plane)<height*.045):return None
    if not .58<(p[0,2]-lo)/height<.94:return None
    lengths=np.linalg.norm(np.diff(p,axis=0),axis=1)
    if np.min(lengths)<height*.025 or np.max(lengths)>height*.36 or not height*.24<lengths.sum()<height*.70:return None
    if np.min(np.sum(np.diff(p,axis=0)[:-1]*np.diff(p,axis=0)[1:],axis=1)/(lengths[:-1]*lengths[1:]))<-.25:return None
    if any(np.min(np.linalg.norm(a-q,axis=1))>height*.065 for q in p):return None
    direction=(p[-1]-p[-2])/lengths[-1]
    tip=p[-1]+direction*min(lengths[-1]*.65,height*.045)
    path=np.vstack([p,tip]);arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    # Estimate widths from cross-section samples; avoid including nearby torso.
    widths=[]
    for q in path:
        dist=np.linalg.norm(a-q,axis=1)
        near=dist[dist<height*.07]
        if len(near)<4:return None
        widths.append(float(np.clip(np.percentile(near,65),height*.015,height*.055)))
    xs=side*(path[:,0]-plane)
    return {'side':side,'plane':float(plane),'height':height,'root':float(xs[0]),'tip':float(max(xs[-1],xs[0]+.01)),
            'xs':xs,'yz':path[:,1:],'widths':np.array(widths),'path':path,'arc':arc,'length':float(arc[-1]),'anchors':{k:p[i] for i,k in enumerate(names)}}

def pivot(profile,region):
    if 'anchors' in profile:return profile['anchors'][region].copy()
    # Arc-length interpolation rather than projected X fractions, so angled
    # arm sections retain proportion. T-pose results stay nearly identical.
    t=FRACTIONS[region]*profile['length'];path=profile['path'];arc=profile['arc']
    return np.array([np.interp(t,arc,path[:,i]) for i in range(3)],float)

def weights(base,graph,profile,region,point,radius):
    a=np.asarray(base,float);length=profile['length'];height=profile['height']
    if region not in REGIONS or length<=1e-8:return None
    q=np.asarray(point,float);expected=pivot(profile,region)
    cuts,rad=project(q.reshape(1,3),profile);cut=float(cuts[0])
    # Accept surface landmarks close to the intended joint, including a
    # user's manually positioned elbow. Do not use arm masks for torso points.
    if rad[0]>max(height*.075,length*.15):return None
    if abs(cut-FRACTIONS[region]*length)>max(length*.25,height*.04) and 'anchors' not in profile:return None
    along,radial=project(a,profile)
    # Full cross-sections move together. Broad transition across a proximal
    # segment; distal segment stays rigidly translated for a single G move.
    extra=float(np.clip(radius*.40,length*.035,length*.12))
    if region=='SHOULDER':
        begin=cut-max(extra,length*.20);end=cut+length*.16
    elif region=='ELBOW':
        begin=max(-extra,cut-length*.46);end=cut+length*.075
    elif region=='WRIST':
        begin=max(0.,cut-length*.36);end=cut+length*.07
    else:
        begin=cut-length*.36;end=cut-length*.055
    if end<=begin:return None
    r=np.interp(along,profile['arc'],profile['widths'])
    limit=np.maximum(r*2.6,height*.072)
    same=profile['side']*(a[:,0]-profile['plane'])>0
    lateral=profile['side']*(a[:,0]-profile['plane'])
    # The extended end of a steep centerline can project onto a hip/leg.
    # Require lateral arm separation, and cap longitudinal extrapolation.
    # User-defined bent paths may approach the body, so apply the lateral
    # bound only to the proximal part of those explicitly supplied paths.
    floor=profile['root']-height*.030 if region=='SHOULDER' else profile['root']
    lateral_ok=lateral>floor
    if 'anchors' in profile or profile.get('oblique'):lateral_ok|=along>length*.35
    allowed=same&lateral_ok&(along>=begin)&(along<=length+height*.10)&(radial<=limit)
    # A projected steep arm may include a connected strip of thigh. The
    # independently validated foot-to-calf component has exclusive ownership
    # of the lower limb. Remove it BEFORE component selection or attachment.
    from . import body_chain
    exclusion=np.ones(len(a))
    body=body_chain.detect(a,profile['plane'])
    if body is not None:
        leg=body_chain.leg_component(a,graph,body,profile['side'])
        if leg is not None:
            exclusion,_=body_chain.arm_exclusion(a,graph,body,profile['side'],profile['path'][0],[pivot(profile,k) for k in ('ELBOW','WRIST','HAND')]+[profile['path'][-1]],leg)
            allowed &= exclusion>0.
    # A connected tube (and small nearby distal islands such as nails), not
    # whatever happens to share a projected X coordinate.
    remaining=allowed.copy();components=[]
    for seed in np.flatnonzero(allowed):
        if not remaining[seed]:continue
        remaining[seed]=False;stack=[int(seed)];ids=[]
        while stack:
            i=stack.pop();ids.append(i)
            for j,_ in graph[i]:
                if remaining[j]:remaining[j]=False;stack.append(j)
        components.append(np.asarray(ids,int))
    if not components:return None
    main=max(components,key=lambda ids:(int(np.count_nonzero(along[ids]>length*.72)),len(ids)))
    if len(main)<4:return None
    if np.min(np.linalg.norm(a[main]-q,axis=1))>max(height*.1,length*.2):return None
    visited=np.zeros(len(a),bool);visited[main]=True
    # Reduced meshes can disconnect fingertip islands and then split their
    # nail overlays. Permit a bounded two-hop attachment to already accepted
    # distal skin, with conservative size, position and separation tests.
    islands=[]
    for ids in components:
        if ids is main or len(ids)>min(256,max(64,int(len(main)*.35))):continue
        if along[ids].min()<length*.45:continue
        if any(not allowed[j] for i in ids for j,_ in graph[i]):continue
        if np.linalg.norm(np.ptp(a[ids],axis=0))>height*.10:continue
        islands.append(ids)
    for _ in range(3):
        anchor=np.flatnonzero(visited & (along>=length*.45))
        if not len(anchor):break
        pending=[]
        for ids in islands:
            dist=min(float(np.min(np.linalg.norm(a[ids,None,:]-a[anchor[k:k+1024]][None,:,:],axis=2))) for k in range(0,len(anchor),1024))
            if dist<=height*.012:visited[ids]=True
            else:pending.append(ids)
        if len(pending)==len(islands):break
        islands=pending
    t=np.clip((along-begin)/(end-begin),0,1)
    w=t*t*(3-2*t)*visited
    # Smoothly vanish at the proximal lateral cut instead of leaving a
    # one-ring step into the torso. Farther down the arm this cap is one.
    gate=np.clip((lateral-floor)/max(length*(.17 if region=='SHOULDER' else .085),height*(.055 if region=='SHOULDER' else .025)),0,1)
    gate=gate*gate*(3-2*gate)
    if 'anchors' in profile or profile.get('oblique'):gate=np.where(along>length*.35,1.,gate)
    w=np.minimum(np.minimum(w,gate),exclusion)
    # Soften shoulder boundary into adjacent torso only; do not taper a
    # distal finger merely because it lies away from the estimated arm axis.
    if region=='SHOULDER':
        radial_fade=np.clip((limit-radial)/np.maximum(limit*.28,1e-12),0,1)
        radial_fade=radial_fade*radial_fade*(3-2*radial_fade)
        proximal=np.clip((end-along)/max(end-begin,1e-12),0,1)
        w*=1-proximal*(1-radial_fade)
    distal=allowed&(along>=end)&(exclusion>=.999)
    if not distal.any() or visited[distal].mean()<.75:return None
    return w if np.max(w)>0 else None
