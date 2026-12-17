"""Conservative topology-aware secondary landmarks from registered anchors.

No anatomy recognition claim: each candidate is supported by two named existing
landmarks, a connected surface path, local spacing and a bounded weight mask.
"""
import heapq
import numpy as np

# key, label, UI group, anchor alternatives A/B, bilateral, priority, long-span
RECIPES = (
 ('jaw_transition','턱선 중간','FACE',('CHIN',),('JAW',),True,0,False),
 ('jaw_cheek','턱·광대 연결','FACE',('JAW',),('CHEEK',),True,0,False),
 ('cheek_mouth','볼·입꼬리 연결','FACE',('CHEEK',),('MOUTH',),True,0,False),
 ('cheek_eye','광대 위쪽','FACE',('CHEEK',),('EYE_OUT','ORBIT'),True,1,False),
 ('temple','관자놀이 연결','FACE',('BROW_OUT','BROW','EYE_OUT'),('EAR',),True,1,False),
 ('forehead_brow','이마·눈썹 연결','FACE',('FOREHEAD',),('BROW',),True,1,False),
 ('chin_lip','턱·아랫입술 연결','MOUTH',('CHIN',),('LIP_LOW','MOUTH_CENTER'),False,0,False),
 ('lid_upper_inner','윗눈꺼풀 안쪽 보조','EYES',('EYE_IN',),('EYE_UP',),True,1,False),
 ('lid_upper_outer','윗눈꺼풀 바깥 보조','EYES',('EYE_UP',),('EYE_OUT',),True,1,False),
 ('lid_lower_inner','아랫눈꺼풀 안쪽 보조','EYES',('EYE_IN',),('EYE_LOW',),True,1,False),
 ('lid_lower_outer','아랫눈꺼풀 바깥 보조','EYES',('EYE_LOW',),('EYE_OUT',),True,1,False),
 ('eye_brow','눈썹 아래 연결','EYES',('EYE_UP','ORBIT'),('BROW',),True,1,False),
 ('eye_inner_brow','미간·눈 안쪽 연결','EYES',('EYE_IN',),('BROW_IN','BROW'),True,0,False),
 ('eye_lower_cheek','눈 밑·광대 연결','EYES',('EYE_LOW',),('CHEEK',),True,0,False),
 ('eye_outer_brow','눈꼬리·눈썹 연결','EYES',('EYE_OUT',),('BROW_OUT','BROW'),True,0,False),
 ('nose_upper','콧대 위쪽 보조','NOSE',('NOSE_ROOT',),('NOSE_BRIDGE',),False,0,False),
 ('nose_lower','콧대 아래쪽 보조','NOSE',('NOSE_BRIDGE',),('NOSE',),False,0,False),
 ('nose_side','코끝·콧볼 연결','NOSE',('NOSE',),('NOSE_WING',),True,1,False),
 ('nose_lip','코·인중 연결','MOUTH',('NOSE',),('PHILTRUM',),False,1,False),
 ('lip_upper','윗입술 중간','MOUTH',('LIP_UP','MOUTH_CENTER'),('MOUTH',),True,0,False),
 ('lip_lower','아랫입술 중간','MOUTH',('LIP_LOW',),('MOUTH',),True,1,False),
 ('head_neck','두상·목 연결','TORSO',('HEAD',),('NECK',),False,0,False),
 ('neck_shoulder','목·어깨 연결','TORSO',('NECK',),('SHOULDER',),True,0,False),
 ('upper_arm','위팔 중간','LIMBS',('SHOULDER',),('ELBOW',),True,0,True),
 ('forearm','아래팔 중간','LIMBS',('ELBOW',),('WRIST',),True,0,True),
 ('wrist_hand','손목·손 연결','LIMBS',('WRIST',),('HAND',),True,0,False),
 ('sternum_rib','흉골·흉곽 연결','TORSO',('STERNUM',),('RIBCAGE',),False,1,False),
 ('rib_waist','흉곽·허리 연결','TORSO',('RIBCAGE','STERNUM'),('WAIST',),False,0,True),
 ('waist_pelvis','허리·골반 연결','TORSO',('WAIST',),('PELVIS_VOLUME','HIP'),False,0,True),
 ('chest_side','가슴 외곽 연결','TORSO',('CHEST_VOLUME',),('SHOULDER',),True,1,False),
 ('flank','옆구리 연결','TORSO',('CHEST_VOLUME',),('HIP_SIDE',),True,0,True),
 ('thigh_upper','허벅지 상부 연결','LIMBS',('HIP_SIDE','PELVIS_VOLUME','HIP'),('THIGH_VOLUME','KNEE'),True,0,True),
 ('thigh_lower','허벅지 하부 연결','LIMBS',('THIGH_VOLUME',),('KNEE',),True,0,True),
 ('calf_upper','종아리 상부 연결','LIMBS',('KNEE',),('CALF_VOLUME','ANKLE'),True,0,True),
 ('calf_lower','종아리 하부 연결','LIMBS',('CALF_VOLUME',),('ANKLE',),True,0,True),
 ('ankle_foot','발목·발 연결','LIMBS',('ANKLE',),('FOOT',),True,1,False),
 ('chest_waist','가슴 아래·허리','TORSO',('CHEST_VOLUME',),('WAIST',),True,0,True),
 ('pelvis_glute','골반·둔부','TORSO',('HIP_SIDE','PELVIS_VOLUME'),('GLUTE',),True,0,False),
 ('abdomen_pelvis','하복부 연결','TORSO',('ABDOMEN','WAIST'),('PELVIS_VOLUME',),False,0,False),
)
# Interior facial patches: unlike edge midpoints, these use three anatomical
# anchors and a constrained surface search. Coefficients sum to one.
# Key, label, anchor regions, target barycentric coefficients, priority,
# radius factor. These are heuristic surface regions, not anatomy recognition.
CONTOUR_PATCHES=(
 ('jaw_front_upper','턱선 위쪽 앞',('CHIN','JAW','MOUTH'),(.36,.38,.26),0,.105),
 ('jaw_middle_upper','턱선 위쪽 중간',('JAW','MOUTH','CHEEK'),(.53,.33,.14),0,.125),
 ('jaw_angle_upper','턱각 위쪽',('JAW','CHEEK','EAR'),(.61,.30,.09),0,.13),
 ('lower_cheek','아랫볼 볼륨',('JAW','CHEEK','MOUTH'),(.26,.40,.34),0,.14),
 ('cheek_front','볼살 앞쪽',('CHEEK','MOUTH','EYE_LOW'),(.32,.40,.28),0,.13),
 ('cheek_upper','광대 아래 볼살',('CHEEK','EYE_LOW','MOUTH'),(.50,.34,.16),0,.12),
 ('cheek_outer','볼살 바깥쪽',('CHEEK','JAW','EAR'),(.52,.24,.24),1,.125),
 ('nasolabial_cheek','코 옆 안쪽 볼',('NOSE_WING','CHEEK','MOUTH'),(.48,.20,.32),1,.095),
 ('temple_lower','관자놀이 아래',('EAR','CHEEK','EYE_OUT'),(.31,.38,.31),1,.105),
 ('temple_upper','관자놀이 위',('EAR','EYE_OUT','BROW'),(.34,.28,.38),1,.105),
 ('chin_side_upper','턱 끝 위쪽 좌우',('CHIN','MOUTH','LIP_LOW'),(.50,.30,.20),1,.09),
)
FACE_GROUPS={'FACE','EYES','NOSE','MOUTH'}
CONTOUR_PATHS={'jaw_transition','jaw_cheek','cheek_mouth','cheek_eye','temple','forehead_brow'}
JAW_DETAIL={'jaw_transition','jaw_cheek','jaw_front_upper','jaw_middle_upper','jaw_angle_upper','chin_side_upper'}
CHEEK_DETAIL={'cheek_mouth','cheek_eye','temple','lower_cheek','cheek_front','cheek_upper','cheek_outer','nasolabial_cheek','temple_lower','temple_upper'}

def scope_allows(scope,key,group):
    if scope=='FACE':return group in FACE_GROUPS
    if scope=='BODY':return group not in FACE_GROUPS
    if scope in {'EYES','TORSO','LIMBS'}:return group==scope
    if scope=='CONTOUR':return group=='FACE'
    if scope=='JAW_DETAIL':return key in JAW_DETAIL
    if scope=='CHEEK_DETAIL':return key in CHEEK_DETAIL
    return scope=='ALL'

def face_scale(index,diag):
    """Scale by registered facial anchors, independent of body height."""
    points=[p for (r,_),(i,p) in index.items() if r in {
        'CHIN','JAW','CHEEK','FOREHEAD','ORBIT','EYE_OUT','BROW','MOUTH','NOSE','EAR'}]
    if len(points)<3:return float(diag)
    spread=float(np.linalg.norm(np.ptp(np.asarray(points),axis=0)))
    return min(float(diag),max(float(diag)*.035,spread*1.25))

def _reachable(graph,seed,allowed,limit):
    dist={int(seed):0.};heap=[(0.,int(seed))]
    while heap:
        d,i=heapq.heappop(heap)
        if d!=dist[i]:continue
        for j,l in graph[i]:
            nd=d+max(0.,float(l))
            if allowed[j] and nd<=limit and nd<dist.get(j,float('inf')):
                dist[j]=nd;heapq.heappush(heap,(nd,j))
    return dist

def _front_sign(index,plane):
    nose=_anchor(index,('NOSE','MOUTH_CENTER'),0)
    ears=[_anchor(index,('EAR',),side) for side in (1,-1)]
    ears=[e[1][1] for e in ears if e is not None]
    if nose is None or not ears:return 0
    d=float(nose[1][1]-np.mean(ears))
    return 1 if d>0 else -1 if d<0 else 0

def contour_patches(a,graph,index,existing,used,plane,diag,scale,density,scope,protect,coverage,stats):
    """Find facial interior patches attached to at least two local anchors.

    A bounded X/Z neighborhood and a depth-aware score keep a proposal on
    the corresponding cheek/jaw region. Disconnected overlays are rejected.
    """
    x=a[:,0]-plane;front=_front_sign(index,plane)
    floor=scale*.004
    out=[]
    for key,label,regions,coeff,tier,radius_factor in CONTOUR_PATCHES:
        if not scope_allows(scope,key,'FACE'):continue
        if density=='LIGHT' and tier:continue
        for side in (1,-1):
            token=f'{key}:{side}:0.50'
            if token in used:continue
            anchors=[_anchor(index,(r,),side) for r in regions]
            if any(v is None for v in anchors):stats['missing']+=1;continue
            ids0=[v[0] for v in anchors]
            if len(set(ids0))<3:stats['missing']+=1;continue
            p=np.array([v[1] for v in anchors])
            target=np.asarray(coeff) @ p
            spread=float(np.max(np.linalg.norm(p[:,None,:]-p[None,:,:],axis=2)))
            if spread<floor*4 or spread>scale*.90:
                stats['spacing']+=1;continue
            # Permit the local surface to be convex relative to the
            # triangle. Keep depth bounded, especially around the mouth.
            pad=max(spread*.23,floor*3)
            allowed=(side*x>=-diag*1e-6)
            allowed &= (a[:,0]>=p[:,0].min()-pad)&(a[:,0]<=p[:,0].max()+pad)
            allowed &= (a[:,2]>=p[:,2].min()-pad)&(a[:,2]<=p[:,2].max()+pad)
            allowed &= (a[:,1]>=p[:,1].min()-spread*.45)&(a[:,1]<=p[:,1].max()+spread*.45)
            ids=np.flatnonzero(allowed)
            if len(ids)<3:stats['disconnected']+=1;continue
            votes=np.zeros(len(a),np.uint8)
            for anchor in p:
                seed=int(ids[np.argmin(np.linalg.norm(a[ids]-anchor,axis=1))])
                if np.linalg.norm(a[seed]-anchor)>max(spread*.28,floor*3):continue
                reachable=_reachable(graph,seed,allowed,spread*1.85)
                votes[np.fromiter(reachable,dtype=np.intp,count=len(reachable))]+=1
            delta=a-target
            dxz=np.linalg.norm(delta[:,[0,2]],axis=1)
            depth=np.abs(delta[:,1])
            local=(votes>=2)&(side*x>diag*.0001)&(dxz<=max(spread*.22,floor*3))&(depth<=spread*.65)&(protect<=.75)
            candidates=np.flatnonzero(local)
            if not len(candidates):stats['disconnected']+=1;continue
            # Favor the forward convex cheek without blindly choosing
            # the outermost point (e.g. lip or unrelated overlapping mesh).
            score=(dxz[candidates]/spread)**2+.30*(depth[candidates]/spread)**2
            if front:score-=.045*front*delta[candidates,1]/spread
            ordered=candidates[np.argsort(score,kind='stable')]
            selected=None
            for seed in ordered:
                pos=a[seed].copy()
                lengths=[d for _,d in graph[seed] if d>diag*1e-8]
                spacing=max(floor,1.2*float(np.median(lengths)) if lengths else floor)
                if len(existing) and np.min(np.linalg.norm(existing-pos,axis=1))<spacing:continue
                selected=int(seed),pos,spacing;break
            if selected is None:stats['spacing']+=1;continue
            seed,pos,spacing=selected
            radius=max(spacing*2.1,min(scale*radius_factor,spread*.43))
            out.append(dict(key=token,recipe=key,label=label,group='FACE',side=side,
                fraction=.5,point=pos,seed=seed,spacing=spacing,radius_pct=100*radius/diag,
                face_scale=scale,anchors=tuple(ids0),priority=(tier,False,float(coverage[seed]),-spread/diag,key),length=spread))
    return out

CAPS={'LIGHT':24,'NORMAL':48,'HIGH':80}
TOTAL_CAP=160

def candidate_limit(nverts,ncontrols,density):
    return max(0,min(CAPS[density],32 if nverts>=50000 else 80,TOTAL_CAP-ncontrols))

def _path(graph,start,end,allowed,limit):
    if start==end or not allowed[start] or not allowed[end]:return None
    dist={start:0.};prev={};heap=[(0.,start)]
    while heap:
        d,i=heapq.heappop(heap)
        if d!=dist.get(i) or d>limit:continue
        if i==end:
            path=[i]
            while i!=start:i=prev[i];path.append(i)
            return path[::-1],d
        for j,l in graph[i]:
            nd=d+max(float(l),0.)
            if allowed[j] and nd<=limit and nd<dist.get(j,float('inf')):
                dist[j]=nd;prev[j]=i;heapq.heappush(heap,(nd,j))
    return None

def _anchor(index,choices,side):
    for region in choices:
        for k in (side,0) if side else (0,):
            if (region,k) in index:return index[(region,k)]
    return None

def plan(base,graph,controls,plane,diag,density='NORMAL',scope='ALL',protect=None,coverage=None,curvature=None,face_coverage=None):
    """Return proposals and rejection counts; no input mutation or Blender objects."""
    a=np.asarray(base,float); n=len(a)
    if a.ndim!=2 or a.shape[1]!=3 or len(graph)!=n or not n or not np.isfinite(a).all() or diag<=0:
        raise ValueError('invalid detail geometry')
    cap=candidate_limit(n,len(controls),density)
    stats={'missing':0,'disconnected':0,'spacing':0,'protected':0,'budget':0}
    if not cap:return [],stats
    x=a[:,0]-plane
    protect=np.zeros(n) if protect is None else np.asarray(protect,float)
    coverage=np.zeros(n) if coverage is None else np.asarray(coverage,float)
    face_coverage=coverage if face_coverage is None else np.asarray(face_coverage,float)
    if protect.shape!=(n,) or coverage.shape!=(n,) or face_coverage.shape!=(n,):raise ValueError('invalid detail masks')
    index={}; existing=[]; generated=[]; used=set()
    for cid,info in controls.items():
        p=np.asarray(info['rest'],float)[:3,3]
        if info.get('detail_key'):
            used.add(info['detail_key']);generated.append((p,float(info.get('detail_spacing',0.))));continue
        existing.append(p)
        r=info.get('region') or info.get('volume_region')
        side=0 if abs(p[0]-plane)<=diag*.0001 else (1 if p[0]>plane else -1)
        if r:index.setdefault((r,side),(cid,p))
    existing=np.array(existing,float).reshape(-1,3)
    scale=face_scale(index,diag)
    proposals=[]
    for key,label,group,ar,br,paired,tier,longspan in RECIPES:
        face=group in FACE_GROUPS
        if not scope_allows(scope,key,group):continue
        if density=='LIGHT' and tier:continue
        for side in (1,-1) if paired else (0,):
            u=_anchor(index,ar,side);v=_anchor(index,br,side)
            if u is None or v is None or u[0]==v[0]:stats['missing']+=1;continue
            p,q=u[1],v[1];delta=q-p;chord=float(np.linalg.norm(delta))
            floor=(scale*.004 if face else diag*.008)
            if chord<floor*2:stats['spacing']+=1;continue
            # A local corridor stops a path from wandering around the back of
            # the head, crossing the torso, or jumping an unrelated island.
            t=np.clip(np.sum((a-p)*delta,axis=1) / (chord*chord),0.,1.)
            offset=np.linalg.norm(a-(p+t[:,None]*delta),axis=1)
            allowed=offset<=max(chord*.65,floor*2.5)
            if side:allowed &= side*x>=-diag*1e-6
            else:allowed &= np.abs(x)<=max(chord*.22,floor*2)
            ids=np.flatnonzero(allowed)
            if not len(ids):stats['disconnected']+=1;continue
            start=int(ids[np.argmin(np.linalg.norm(a[ids]-p,axis=1))])
            end=int(ids[np.argmin(np.linalg.norm(a[ids]-q,axis=1))])
            if max(np.linalg.norm(a[start]-p),np.linalg.norm(a[end]-q))>max(chord*.55,floor*2):
                stats['disconnected']+=1;continue
            result=_path(graph,start,end,allowed,chord*2.2)
            if result is None:stats['disconnected']+=1;continue
            path,length=result
            if len(path)<3 or length<=floor*2:stats['spacing']+=1;continue
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(a[path],axis=0),axis=1))]
            if arc[-1]<=floor*2:stats['spacing']+=1;continue
            fractions=(.5,.25,.75) if density=='HIGH' and (longspan or key in CONTOUR_PATHS) and length>floor*9 else (.5,)
            for frac in fractions:
                token=f'{key}:{side}:{frac:.2f}'
                if token in used:continue
                j=int(np.argmin(np.abs(arc-frac*arc[-1])))
                if j==0 or j==len(path)-1:stats['spacing']+=1;continue
                seed=int(path[j]);pos=a[seed].copy()
                if side and side*x[seed]<=diag*.0001:stats['spacing']+=1;continue
                if not side:
                    if abs(x[seed])>floor:stats['spacing']+=1;continue
                    pos[0]=plane
                lengths=[d for _,d in graph[seed] if d>diag*1e-8]
                spacing=max(floor,1.25*float(np.median(lengths)) if lengths else floor)
                if len(existing) and np.min(np.linalg.norm(existing-pos,axis=1))<spacing:
                    stats['spacing']+=1;continue
                if protect[seed]>.75:stats['protected']+=1;continue
                # Short local mask, not a second whole-limb chain.
                radius=max(spacing*1.65,min(length*.46,(scale*.065 if face else diag*.09)))
                proposals.append(dict(key=token,recipe=key,label=label+(' 25%' if frac==.25 else ' 75%' if frac==.75 else ''),group=group,
                    side=side,fraction=frac,point=pos,seed=seed,spacing=spacing,radius_pct=100*radius/diag,
                    face_scale=scale if face else None,anchors=(u[0],v[0]),priority=(tier,frac!=.5,float((face_coverage if face else coverage)[seed]),-length/diag,key),length=length))
    if scope!='BODY':
        proposals.extend(contour_patches(a,graph,index,existing,used,plane,diag,scale,density,scope,protect,face_coverage,stats))
    # Group corresponding sides, so a tight budget does not arbitrarily drop
    # half of a valid pair. Asymmetric existing data can yield a single point.
    bundles={}
    for item in proposals:bundles.setdefault((item['recipe'],item['fraction']),[]).append(item)
    out=[]
    if curvature is not None:
        curvature=np.asarray(curvature,float)
        if curvature.shape!=(n,) or not np.isfinite(curvature).all():raise ValueError('invalid curvature')
    def rank(bundle):
        key=min(i['priority'] for i in bundle)
        if curvature is None:return key
        # Preserve anatomical priority, then favor under-covered bends.
        return (*key[:2], key[2]-.2*float(np.mean([curvature[i['seed']] for i in bundle])), *key[3:])
    ordered=sorted(bundles.values(),key=rank)
    if scope=='ALL':
        # Reserve up to half of the shared budget for face, including contour
        # before other facial details. Preserve the global memory cap.
        facial=sorted((b for b in ordered if b[0]['group'] in FACE_GROUPS),
                      key=lambda b:(b[0]['group']!='FACE',rank(b)))
        reserved=[];count=0
        for bundle in facial:
            if count+len(bundle)>cap//2:continue
            reserved.append(bundle);count+=len(bundle)
        reserved_ids={id(b) for b in reserved}
        ordered=reserved+[b for b in ordered if id(b) not in reserved_ids]
    for bundle in ordered:
        if len(out)+len(bundle)>cap:stats['budget']+=len(bundle);continue
        accepted=[]
        for item in bundle:
            if (any(np.linalg.norm(item['point']-p)<max(item['spacing'],spacing)*.8 for p,spacing in generated) or
                any(np.linalg.norm(item['point']-o['point'])<max(item['spacing'],o['spacing'])*.8 for o in out+accepted)):
                stats['spacing']+=1;continue
            accepted.append(item)
        if curvature is not None and len(bundle)>1 and len(accepted)!=len(bundle):
            stats['spacing']+=len(accepted);continue
        out.extend(accepted)
    return out,stats
