"""Pure setup workflow: explicit anatomical symmetry, heuristic suggestions and filtering."""
import numpy as np

# Ordered logical regions. X is fraction of half-width in the relevant band;
# face Z is fraction of the estimated head segment, body Z of the entire body.
# These are editable suggestions, not landmark recognition.
FACE = (
 ('CHIN','턱 중심','FACE',False,0,.09,3.,'SURFACE'),
 ('JAW','턱 옆','FACE',True,.76,.19,3.5,'SURFACE'),
 ('CHEEK','광대','FACE',True,.74,.49,3.5,'SURFACE'),
 ('FOREHEAD','이마','FACE',False,0,.76,3.,'SURFACE'),
 ('ORBIT','눈 전체','EYES',True,.49,.58,3.,'SCALE'),
 ('EYE_IN','눈 안쪽','EYES',True,.26,.58,1.1,'SURFACE'),
 ('EYE_OUT','눈꼬리','EYES',True,.74,.59,1.1,'SURFACE'),
 ('EYE_UP','위 눈꺼풀','EYES',True,.49,.63,1.2,'SURFACE'),
 ('EYE_LOW','아래 눈꺼풀','EYES',True,.49,.53,1.2,'SURFACE'),
 ('BROW','눈썹 중심','EYES',True,.49,.72,1.8,'SURFACE'),
 ('NOSE_ROOT','코 시작','NOSE',False,0,.60,1.6,'SURFACE'),
 ('NOSE_BRIDGE','콧대','NOSE',False,0,.49,1.8,'SURFACE'),
 ('NOSE','코끝','NOSE',False,0,.38,1.5,'SURFACE'),
 ('NOSE_WING','콧볼','NOSE',True,.18,.36,1.2,'SURFACE'),
 ('PHILTRUM','인중','MOUTH',False,0,.30,1.1,'SURFACE'),
 ('MOUTH_CENTER','입 중심','MOUTH',False,0,.24,2.5,'SCALE'),
 ('MOUTH','입꼬리','MOUTH',True,.40,.24,1.5,'SURFACE'),
 ('LIP_UP','윗입술','MOUTH',False,0,.27,.9,'SURFACE'),
 ('LIP_LOW','아랫입술','MOUTH',False,0,.21,.9,'SURFACE'),
 ('EAR','귀','FACE',True,.94,.51,2.,'FREE'),
)
BODY = (
 ('HEAD','두상','TORSO',False,0,.94,8.,'SCALE'),
 ('NECK','목','TORSO',False,0,.81,4.,'SCALE'),
 ('SHOULDER','어깨','LIMBS',True,.90,.77,6.,'JOINT'),
 ('CHEST_VOLUME','가슴 볼륨','TORSO',True,.43,.72,5.,'VOLUME'),
 ('STERNUM','가슴 중앙','TORSO',False,0,.72,3.,'VOLUME'),
 ('RIBCAGE','흉곽','TORSO',False,0,.66,8.,'VOLUME'),
 ('WAIST','허리','TORSO',False,0,.57,6.,'VOLUME'),
 ('ABDOMEN','복부','TORSO',False,0,.55,6.,'VOLUME'),
 ('PELVIS_VOLUME','골반','TORSO',False,0,.48,7.,'VOLUME'),
 ('HIP_SIDE','골반 옆','TORSO',True,.86,.47,4.,'VOLUME'),
 ('GLUTE','둔부','TORSO',True,.48,.46,5.,'VOLUME'),
 ('ELBOW','팔꿈치','LIMBS',True,.95,.62,4.,'JOINT'),
 ('WRIST','손목','LIMBS',True,.95,.48,3.,'JOINT'),
 ('HAND','손','LIMBS',True,.95,.43,3.,'SCALE'),
 ('THIGH_VOLUME','허벅지','LIMBS',True,.52,.36,5.,'VOLUME'),
 ('KNEE','무릎','LIMBS',True,.55,.25,4.,'JOINT'),
 ('CALF_VOLUME','종아리','LIMBS',True,.55,.17,4.,'VOLUME'),
 ('ANKLE','발목','LIMBS',True,.55,.07,3.,'JOINT'),
 ('FOOT','발','LIMBS',True,.55,.035,3.,'SCALE'),
)
SPECS={r[0]:r for r in FACE+BODY}
CENTER=frozenset(r[0] for r in FACE+BODY if not r[3])|{'LIP','LIP_BOW','CHIN_CREASE','COLUMELLA','CHEST','HIP','PELVIS_FRONT'}
GROUPS={r[0]:r[2] for r in FACE+BODY}
GROUPS.update({k:'EYES' for k in ('EYE_BAG','BROW_IN','BROW_OUT','BROW_ARCH')})
GROUPS.update({k:'NOSE' for k in ('NOSTRIL','COLUMELLA')})
GROUPS.update({k:'MOUTH' for k in ('LIP','LIP_BOW','LIP_EDGE','CHIN_CREASE','NASOLABIAL')})
GROUPS.update({k:'FACE' for k in ('JAW_HINGE','CHEEK_PAD','TEMPLE')})
GROUPS.update({k:'TORSO' for k in ('CHEST','HIP','CHEST_UPPER','CHEST_LOWER','CHEST_OUTER','CHEST_INNER','FLANK','PELVIS_FRONT')})
GROUPS.update({k:'LIMBS' for k in ('FINGER','INNER_THIGH','UPPER_ARM_VOLUME','FOREARM_VOLUME')})
ESSENTIAL={'CHIN','JAW','ORBIT','EYE_OUT','NOSE','MOUTH_CENTER','MOUTH','HEAD','SHOULDER','CHEST_VOLUME','WAIST','PELVIS_VOLUME','ELBOW','KNEE'}
QUICK_FACE={'CHIN','JAW','CHEEK','ORBIT','EYE_IN','EYE_OUT','EYE_UP','EYE_LOW','BROW','NOSE','NOSE_WING','MOUTH_CENTER','MOUTH','LIP_UP','LIP_LOW'}
QUICK_BODY={'HEAD','NECK','SHOULDER','CHEST_VOLUME','WAIST','PELVIS_VOLUME','ELBOW','WRIST','KNEE','ANKLE'}

def steps(profile):
    if profile=='ESSENTIAL':return tuple(r for r in FACE+BODY if r[0] in ESSENTIAL)
    if profile=='FACE':return FACE
    if profile=='BODY':return BODY
    if profile=='FULL':return FACE+BODY
    if profile=='QUICK_FACE':return tuple(r for r in FACE if r[0] in QUICK_FACE)
    if profile=='QUICK_BODY':return tuple(r for r in BODY if r[0] in QUICK_BODY)
    return tuple(r for r in FACE+BODY if r[0] in QUICK_FACE|QUICK_BODY)

def surface_snap_allowed(region,kind,enabled=True):
    """Interior eye centers are pivots, not skin landmarks."""
    return bool(enabled and region!='ORBIT' and kind not in {'JOINT','VOLUME'})

def centered(region):return region in CENTER

def group(region):return GROUPS.get(region,'OTHER')

def classify(info,labels):
    if info.get('detail_group') in {'FACE','EYES','NOSE','MOUTH','TORSO','LIMBS'}:return info['detail_group']
    region=info.get('region') or info.get('volume_region')
    if region:return group(region)
    label=info.get('label','').removesuffix('.L').removesuffix('.R')
    return group(labels.get(label,''))

def suggest(base,plane,region,head_only=False,front=-1,head_fraction=.23,bust_fraction=1.):
    a=np.asarray(base,float)
    if a.ndim!=2 or a.shape[1]!=3 or not len(a) or not np.isfinite(a).all():raise ValueError('invalid base')
    if front not in (-1,1):raise ValueError('invalid front')
    row=SPECS[region]; _,_,g,paired,xf,zf,_,_=row
    lo=a.min(0);hi=a.max(0);height=hi[2]-lo[2]
    if height<=1e-10:raise ValueError('mesh has no vertical height')
    is_face=region in {r[0] for r in FACE}
    span=height*(float(np.clip(bust_fraction,.4,1.)) if head_only else float(np.clip(head_fraction,.10,.55))) if is_face else height
    bottom=hi[2]-span if is_face else lo[2]
    z=bottom+span*zf
    band=np.abs(a[:,2]-z)<=max(span*.09,height*.008)
    if band.sum()<5:band=np.abs(a[:,2]-z)<=np.partition(np.abs(a[:,2]-z),min(19,len(a)-1))[min(19,len(a)-1)]+1e-12
    ids=np.flatnonzero(band)
    width=max(float(np.percentile(np.abs(a[ids,0]-plane),92)),height*.005)
    # Prefer the positive-X side; negative side remains available by moving the preview.
    x=plane+width*xf if paired else plane
    dist=((a[ids,0]-x)/max(width*.22,height*.008))**2+((a[ids,2]-z)/max(span*.06,height*.004))**2
    # Prefer front-facing points among nearby candidates. Back-facing glute uses opposite direction.
    sign=-front if region=='GLUTE' else front
    near=ids[np.argsort(dist)[:min(16,len(ids))]]
    yn=a[near,1]; yspan=max(np.ptp(yn),height*.005)
    score=((a[near,0]-x)/max(width*.22,height*.008))**2+((a[near,2]-z)/max(span*.06,height*.004))**2-.75*sign*(yn-np.mean(yn))/yspan
    p=a[near[np.argmin(score)]].copy()
    if not paired:p[0]=plane
    return p

def filter_ids(controls,labels,category='ALL',query=''):
    q=query.strip().casefold()
    return [k for k,v in controls.items() if (category=='ALL' or classify(v,labels)==category) and (not q or q in v.get('label','').casefold())]


def display_ids(controls,ids,mode='ALL',active=None):
    """Display filter only, independent of deformation/weights."""
    if mode=='PRIMARY':return [i for i in ids if not controls[i].get('detail_key')]
    if mode!='LINKED':return list(ids)
    # If a detail itself is selected, keep its primary anchors accessible.
    v=controls.get(active,{})
    anchors=set(v.get('detail_anchors',[])) if v.get('detail_key') else {active}
    if not active:return [i for i in ids if not controls[i].get('detail_key')]
    return [i for i in ids if not controls[i].get('detail_key') or i==active or
            bool(anchors.intersection(controls[i].get('detail_anchors',[])))]
