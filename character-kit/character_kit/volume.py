"""Local torso volume controls. Anatomically neutral, topology-preserving masks."""
import numpy as np

REGIONS = (
    ('CHEST_VOLUME','가슴 볼륨 (좌/우)',True,5.0),
    ('CHEST_UPPER','가슴 위쪽 (좌/우)',True,3.0),
    ('CHEST_LOWER','가슴 아래쪽 (좌/우)',True,3.0),
    ('CHEST_OUTER','가슴 바깥쪽 (좌/우)',True,3.0),
    ('CHEST_INNER','가슴 안쪽 (좌/우)',True,2.0),
    ('STERNUM','가슴 중앙 / 흉골',False,3.0),
    ('RIBCAGE','흉곽 전체',False,8.0),
    ('ABDOMEN','복부',False,6.0),
    ('FLANK','옆구리 (좌/우)',True,4.0),
    ('PELVIS_VOLUME','골반 전체',False,7.0),
    ('PELVIS_FRONT','골반 앞쪽 / 하복부 연결부',False,3.0),
    ('INNER_THIGH','허벅지 안쪽 연결부 (좌/우)',True,3.0),
    ('GLUTE','둔부 볼륨 (좌/우)',True,5.0),
    ('HIP_SIDE','골반 옆 (좌/우)',True,4.0),
    ('THIGH_VOLUME','허벅지 (좌/우)',True,5.0),
    ('CALF_VOLUME','종아리 (좌/우)',True,4.0),
    ('UPPER_ARM_VOLUME','위팔 (좌/우)',True,4.0),
    ('FOREARM_VOLUME','아래팔 (좌/우)',True,3.0),
    ('CUSTOM_VOLUME','사용자 지정 볼륨',True,4.0),
)
SPECS = {r[0]:r[1:] for r in REGIONS}

def side_falloff(base,plane,side,feather):
    a=np.asarray(base,float)
    if a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all(): raise ValueError('invalid base coordinates')
    if side not in (-1,0,1) or not np.isfinite([plane,feather]).all() or feather<0: raise ValueError('invalid side restriction')
    if side==0:return np.ones(len(a))
    d=side*(a[:,0]-plane)
    if feather==0:return (d>0).astype(float)
    x=np.clip(d/feather,0,1);return x*x*(3-2*x)

def restrict_weights(base,weights,plane,side,feather):
    w=np.asarray(weights,float)
    if w.shape!=(len(base),) or not np.isfinite(w).all():raise ValueError('invalid weights')
    # Cap instead of multiplying: editing/reloading already limited weights is idempotent.
    return np.minimum(np.clip(w,0,1),side_falloff(base,plane,side,feather))

def selection_patch(base,indices,plane,side,offset_y=0.,offset_z=0.,offset_x=0.):
    a=np.asarray(base,float);ids=np.asarray(indices,int)
    if ids.ndim!=1 or not len(ids) or min(ids)<0 or max(ids)>=len(a):raise ValueError('select a valid mesh patch')
    if side not in (-1,0,1):raise ValueError('invalid side')
    if side:ids=ids[side*(a[ids,0]-plane)>1e-12]
    if len(np.unique(ids))<3:raise ValueError('select at least 3 vertices on the intended side')
    ids=np.unique(ids);w=np.zeros(len(a));w[ids]=1
    p=a[ids].mean(axis=0)+np.array([offset_x,offset_y,offset_z])
    if not np.isfinite(p).all() or (side and side*(p[0]-plane)<=0):raise ValueError('pivot must remain on its designated side')
    return p,w
