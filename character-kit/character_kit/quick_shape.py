"""Numeric controls on confirmed landmarks. Never writes vertex weights."""
import numpy as np
SPECS={
'HEAD_WIDTH':('HEAD','S',0,1,False,'두상 폭'),
'HEAD_HEIGHT':('HEAD','S',2,1,False,'두상 높이'),
'HEAD_DEPTH':('HEAD','S',1,1,False,'두상 깊이'),
'NECK_WIDTH':('NECK','S',0,1,False,'목 폭'),
'RIBCAGE_WIDTH':('RIBCAGE','S',0,1,False,'흉곽 폭'),
'WAIST_WIDTH':('WAIST','S',0,1,False,'허리 폭'),
'WAIST_DEPTH':('WAIST','S',1,1,False,'허리 깊이'),
'PELVIS_WIDTH':('PELVIS_VOLUME','S',0,1,False,'골반 폭'),
'PELVIS_DEPTH':('PELVIS_VOLUME','S',1,1,False,'골반 깊이'),
'SHOULDER_WIDTH':('SHOULDER','PAIR',0,1,False,'어깨 간격'),
'EYE_WIDTH':('ORBIT','S',0,1,True,'눈 영역 폭'),
'EYE_HEIGHT':('ORBIT','S',2,1,True,'눈 영역 높이'),
'EYE_SPACING':('ORBIT','PAIR',0,1,True,'눈 간격'),
'JAW_WIDTH':('JAW','PAIR',0,1,True,'턱 폭'),
'CHEEK_WIDTH':('CHEEK','PAIR',0,1,True,'광대 폭'),
'CHIN_LENGTH':('CHIN','MOVE',2,-1,True,'턱 길이'),
'NOSE_PROJECTION':('NOSE','FRONT',1,1,True,'코끝 돌출'),
'NOSE_WING_WIDTH':('NOSE_WING','PAIR',0,1,True,'콧볼 폭'),
'MOUTH_WIDTH':('MOUTH','PAIR',0,1,True,'입꼬리 간격'),
'UPPER_LIP':('LIP_UP','MOVE',2,1,True,'윗입술 높이'),
'LOWER_LIP':('LIP_LOW','MOVE',2,-1,True,'아랫입술 높이'),
'EYE_OUT_HEIGHT':('EYE_OUT','MOVE',2,1,True,'눈꼬리 높이'),
'BROW_HEIGHT':('BROW','MOVE',2,1,True,'눈썹 높이')}
def eligible(controls,action):
    region,mode,*_=SPECS[action];parents={v.get('parent') for v in controls.values()}
    candidates=[(k,v) for k,v in controls.items() if v.get('region')==region and not v.get('detail_key')]
    ids=[k for k,v in candidates if v.get('enabled',True) and v.get('strength',1)>0 and not v.get('parent') and k not in parents and (mode!='S' or v.get('kind') in {'SCALE','VOLUME','FREE'})]
    if len(ids)!=len(candidates) or not 1<=len(ids)<=2:return ()
    if mode=='PAIR' and len(ids)!=2:return ()
    if len(ids)==2 and any(controls[k].get('pair') not in ids or controls[k].get('pair')==k for k in ids):return ()
    if len(ids)==1 and controls[ids[0]].get('pair'):return ()
    return tuple(ids)
def face_span(base,controls,head_only=False,bust_fraction=1.):
    h=float(np.ptp(np.asarray(base)[:,2]))
    z=[np.asarray(v['rest'],float)[2,3] for v in controls.values() if v.get('region') in {'CHIN','FOREHEAD','ORBIT','NOSE','BROW','MOUTH_CENTER'} and not v.get('detail_key')]
    if head_only:h*=float(np.clip(bust_fraction,.4,1.))
    lo=h*(.55 if head_only else .12)
    return float(np.clip(max(z)-min(z),lo,h)) if len(z)>=2 and max(z)>min(z) else h*(.65 if head_only else .20)
def targets(base,controls,currents,plane,front,action,value,area=False,head_only=False,bust_fraction=1.):
    region,mode,axis,direction,is_face,_=SPECS[action];ids=eligible(controls,action)
    if not ids:raise ValueError('confirmed independent controls required')
    if front not in (-1,1) or not np.isfinite(value):raise ValueError('invalid input')
    limit=40 if mode=='S' else (15 if is_face else 8)
    if abs(value)>limit:raise ValueError('numeric range exceeded')
    span=face_span(base,controls,head_only,bust_fraction) if is_face else float(np.ptp(np.asarray(base)[:,2]))
    if span<=1e-9:raise ValueError('invalid model height')
    out={}
    for k in ids:
        r=np.asarray(controls[k]['rest'],float);m=np.asarray(currents[k],float).copy()
        if mode=='S':
            linear=(m @ np.linalg.inv(r))[:3,:3];diag=np.diag(linear).copy()
            if not np.allclose(linear,np.diag(diag),rtol=0,atol=1e-6) or np.any(diag<=0):raise ValueError('reset rotated axes before numeric scaling')
            diag[axis]=1+value/100
            if area:
                if axis not in (0,1) or region not in {'WAIST','PELVIS_VOLUME','RIBCAGE','NECK'}:raise ValueError('area lock requires torso width/depth')
                diag[1-axis]=1/diag[axis]
            m[:3,:3]=np.diag(diag) @ r[:3,:3]
        else:
            sign=direction
            if mode=='PAIR':
                dx=r[0,3]-plane
                if abs(dx)<span*1e-6:raise ValueError('paired pivot on centerline')
                sign*=np.sign(dx)
            if mode=='FRONT':sign*=front
            m[axis,3]=r[axis,3]+span*value/100*sign
        if not np.isfinite(m).all():raise ValueError('nonfinite transform')
        out[k]=m
    if mode=='PAIR' and np.prod([np.asarray(controls[k]['rest'])[0,3]-plane for k in ids])>=0:raise ValueError('pair must span centerline')
    return out

# Deterministic landmark templates, not AI-generated anatomy. Values are
# deliberately moderate, with explicit strength and per-channel semantics.
PROFILES={
 'ANGULAR':('각진 인상',{'JAW_WIDTH':4,'CHIN_LENGTH':3,'CHEEK_WIDTH':3,'EYE_HEIGHT':-8,'BROW_HEIGHT':-2,'NOSE_PROJECTION':3}),
 'SOFT':('부드러운 인상',{'JAW_WIDTH':-4,'CHIN_LENGTH':-3,'CHEEK_WIDTH':1,'EYE_HEIGHT':10,'MOUTH_WIDTH':2,'NOSE_PROJECTION':-2}),
 'STYLIZED':('만화풍 인상',{'EYE_WIDTH':25,'EYE_HEIGHT':22,'EYE_SPACING':2,'JAW_WIDTH':-5,'CHIN_LENGTH':-3,'NOSE_PROJECTION':-3,'MOUTH_WIDTH':-2}),
}
def profile_targets(base,controls,currents,plane,front,profile,strength,head_only=False,bust_fraction=1.):
    if profile not in PROFILES or not np.isfinite(strength) or not 0<=strength<=1.:raise ValueError('invalid profile')
    result={};m=dict(currents);applied=[]
    for action,value in PROFILES[profile][1].items():
        if not eligible(controls,action):continue
        patch=targets(base,controls,m,plane,front,action,value*strength,False,head_only,bust_fraction)
        m.update(patch);result.update(patch);applied.append(action)
    if len(applied)<3:raise ValueError('confirm at least three eligible facial controls')
    return result,applied
