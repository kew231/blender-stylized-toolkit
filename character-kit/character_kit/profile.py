"""Rest-space facial and segmented arm controls for the validated A-pose base."""
import numpy as np
import hashlib
HASH='0aeb2dc2e92bda1185633c099e6e22705eeca70c57db2ac57082a1a2e52a4991'
def matches(a):
    return a.shape==(8443,3) and hashlib.sha256(np.asarray(a,dtype='<f4').tobytes()).hexdigest()=='0aeb2dc2e92bda1185633c099e6e22705eeca70c57db2ac57082a1a2e52a4991'

def ramp(t,lo,hi):
    u=np.clip((t-lo)/(hi-lo),0.,1.)
    return u*u*(3-2*u)

def offset(a,eye=0,tilt=0,spacing=0,nose=0,mouth=0,smile=0,jaw=0,upper=0,lower=0):
    if not matches(a):raise ValueError('기준 원본 좌표가 다릅니다.')
    x,y,z=a.T
    u=np.abs(x);sign=np.sign(x)
    d=np.zeros_like(a)
    def region(dx,dz,w,h,front):
        return (1-ramp(np.hypot(dx/w,dz/h),.53,1.))*ramp(y,front,front+3)
    ex=u-3.95;ez=z-177.45
    w=region(ex,ez,4.25,4.15,1.5)*ramp(u,0,1.35)
    d[:,0]+=sign*w*(ex*eye*.0016+spacing*.005)
    d[:,2]+=w*(ez*eye*.0029+ex*tilt*.00235)
    w=region(x,z-173.58,2.7,2.42,6.7)
    d[:,1]+=w*nose*.009
    d[:,2]-=w*nose*.0022
    w=region(x,z-171.18,3.85,1.82,5.65)
    d[:,0]+=x*w*mouth*.003
    d[:,2]+=w*(ramp(u,.24,1.62)-.15)*smile*.0036
    w=region(x,z-169.6,8.,5.,5.1)
    d[:,0]+=x*w*jaw*.00145
    d[:,2]-=.005*w*jaw
    # A smooth ramp integral with a constant distal displacement.
    # Exclude the axilla and use a rigid tail before the wrist.
    def segment(start,end,lo,hi):
        axis=np.subtract(end,start)
        t=((np.column_stack((u,y,z))-start)@axis)/(axis@axis)
        p=np.clip((t-lo)/(hi-lo),0.,1.)
        h=.1
        q=np.minimum(p,1-p)
        s=np.where(q<h,q*q/(2*h),q-.5*h)/(1-h)
        f=np.where(p<.5,s,1-s)
        return f[:,None]*axis
    shoulder=[16,-2.5,155];elbow=[29,-2,135];wrist=[45,1.5,117]
    arm=upper*.01*segment(shoulder,elbow,.16,.92)+lower*.01*segment(elbow,wrist,.095,.90)
    arm[:,0]*=sign
    d+=arm*ramp(u,13.5+np.maximum(0,142-z)*.43,18.8+np.maximum(0,142-z)*.43)[:,None]
    return d

PRESETS={
    'SOFT':dict(eye=85,tilt=-48,spacing=32,nose=-55,mouth=-36,smile=65,jaw=-65),
    'SHARP':dict(eye=-50,tilt=82,spacing=-28,nose=70,mouth=64,smile=-38,jaw=68),
    'WIDE':dict(eye=35,tilt=24,spacing=56,nose=25,mouth=82,smile=75,jaw=40)}

FIELDS=('eye','tilt','spacing','nose','mouth','smile','jaw','upper','lower')
def checked(values):
    if not isinstance(values,dict) or set(values)!=set(FIELDS):raise ValueError('얼굴과 팔 설정값 누락')
    for field,val in values.items():
        if type(val) not in (int,float) or not abs(val)<=(30 if field in ('upper','lower') else 100):
            raise ValueError('변형 수치 범위 오류')
    return values

def boundary_pairs(a,faces):
    if not matches(a):return np.empty((0,2),int)
    from collections import Counter
    incidence=Counter(tuple(sorted((i,j))) for f in faces for i,j in zip(f,list(f[1:])+[f[0]]))
    ids=np.unique([i for edge,v in incidence.items() if v==1 for i in edge])
    if not len(ids):return np.empty((0,2),int)
    # Only the narrow split along the sagittal plane, not the open eye or mouth.
    result=[]
    for i in ids:
        if 0<a[i,0]<.01 and a[i,2]>145:
            near=ids[np.linalg.norm(a[ids]-a[i]*[-1,1,1],axis=1)<.0001]
            if len(near)==1 and near[0]!=i:result.append([i,near[0]])
    return np.array(result,int).reshape(-1,2)
