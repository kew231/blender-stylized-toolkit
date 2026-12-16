"""Non-destructive longitudinal shape-key coordinates for upright humanoids.
The input anchors are confirmed landmark heights, not automatic anatomy.
Feet and head remain rigid; arm masks keep the arm linked to its shoulder.
"""
import numpy as np
from . import structure

def landmarks(base,controls,plane):
    a=np.asarray(base,float);h=float(np.ptp(a[:,2]));lo=float(a[:,2].min())
    if h<=1e-8:raise ValueError('invalid height')
    result={}
    for region in ('ANKLE','KNEE','PELVIS_VOLUME','NECK','SHOULDER'):
        group=[v for v in controls.values() if v.get('region')==region and not v.get('detail_key') and not v.get('parent') and v.get('enabled',True)]
        expected=2 if region in {'ANKLE','KNEE','SHOULDER'} else 1
        if len(group)!=expected:raise ValueError('confirm '+region+' landmark(s)')
        p=np.array([np.asarray(v['rest'],float)[:3,3] for v in group])
        if expected==2 and (np.prod(p[:,0]-plane)>=0 or np.ptp(p[:,2])>h*.03):raise ValueError('confirm symmetrical '+region+' landmarks')
        result[region]=float(p[:,2].mean())
    z=np.array([result[k] for k in ('ANKLE','KNEE','PELVIS_VOLUME','NECK')])
    n=(z-lo)/h
    if not (.015<n[0]<.17 and .15<n[1]<.40 and .35<n[2]<.63 and .68<n[3]<.94 and np.min(np.diff(n))>.07):raise ValueError('unsupported vertical landmark order')
    if not z[2]<result['SHOULDER']<z[3]+h*.025:raise ValueError('shoulder height outside torso')
    return z,result['SHOULDER']

def axial_offset(z,knots,scales):
    z=np.asarray(z,float);k=np.asarray(knots,float);s=np.asarray(scales,float)
    if k.shape!=(4,) or s.shape!=(3,) or not np.isfinite(k).all() or not np.isfinite(s).all() or np.any(np.diff(k)<=0) or np.any((s<.8)|(s>1.2)):raise ValueError('unsupported segment scale')
    out=np.zeros_like(z)
    for i in range(3):out+=(k[i+1]-k[i])*(s[i]-1)*structure.smooth((z-k[i])/(k[i+1]-k[i]))
    return out

def deform(base,knots,shoulder,scales,arm_mask,protect,seams):
    from . import final_solver
    a=np.asarray(base,float);w=np.clip(np.asarray(arm_mask,float),0,1);p=np.asarray(protect,float)
    if w.shape!=(len(a),) or p.shape!=w.shape:raise ValueError('invalid masks')
    if np.all(np.asarray(scales)==1):return a.copy()
    dz=axial_offset(a[:,2],knots,scales)
    # Arms follow the torso at their confirmed shoulder height, retaining
    # limb shape instead of stretching with a coincident torso slice.
    dz=(1-w)*dz+w*axial_offset(np.array([shoulder]),knots,scales)[0]
    out=a.copy();out[:,2]+=dz*(1-np.clip(p,0,1))
    return final_solver.share_correction(a,out,p<=1e-8,seams) if np.any(p>1e-8) else final_solver.share_correction(a,out,np.ones(len(a),bool),seams)

def solve(base,raw,knots,arm,protect,seams,ref,graph,query,triangles):
    from . import final_solver,adaptive_engine
    a=np.asarray(base,float);raw=np.asarray(raw,float)
    h=float(np.ptp(a[:,2]));pinned=(np.asarray(protect)>1e-8)|(a[:,2]<=a[:,2].min()+.012*h)|(a[:,2]>=a[:,2].max()-.012*h)
    mask=pinned.astype(float)
    def valid(x):
        return np.isfinite(x).all() and not any(adaptive_engine.distortion_counts(x,ref)) and np.array_equal(x[pinned],raw[pinned])
    x=raw
    counts=adaptive_engine.distortion_counts(raw,ref)
    input_pairs=query(raw)
    stats={'input_strain':list(counts),'input_pairs':len(input_pairs)}
    if any(counts):
        x,_,_=final_solver.constrained_strain(a,raw,ref,graph,mask,seams,adaptive_engine.distortion_counts,(a.copy(),0.,False))
        if not valid(x):raise ValueError(f'길이 국소 왜곡 보정 실패: {counts}')
    contacts=query(x)
    if contacts:
        initial=x.copy();t=np.asarray(triangles,int)
        for i,j in sorted(contacts)[:4]:
            ids=np.unique(t[[i,j]])
            print('CK_LENGTH_INPUT_CONTACT',{'pairs':[int(i),int(j)],'base':a[ids].tolist(),'delta':(initial-a)[ids].tolist(),'pinned':pinned[ids].tolist(),'arm':np.asarray(arm)[ids].tolist()},flush=True)
        x,left=final_solver.coherent_contact_repair(a,initial,triangles,contacts,query,graph,mask,seams,valid,limit=h*.008)
        method='coherent'
        if left:
            x,left=final_solver.separate_contact_candidates(x,triangles,query(x),query,graph,mask,seams,valid,limit=h*.004);method='axis'
        if left:
            x,left,f=final_solver.resolve_collisions_regional(a,x,triangles,query(x),query,graph,mask,seams,valid);method='rollback'
        stats['contact_method']=method
        if left or query(x) or not valid(x):
            t=np.asarray(triangles,int);diagnostic=[]
            for i,j in sorted(query(x))[:4]:
                ids=np.unique(t[[i,j]])
                diagnostic.append({'pairs':[int(i),int(j)],'base_z':a[ids,2].tolist(),'pinned':pinned[ids].tolist(),'arm':np.asarray(arm)[ids].tolist()})
            print('CK_LENGTH_CONTACT_DIAGNOSTIC',diagnostic,flush=True)
            raise ValueError(f'길이 국소 교차 보정 실패: {len(contacts)}→{left}')
    rms=float(np.sqrt(np.mean(np.sum((x-raw)**2,axis=1))))
    requested=float(np.sqrt(np.mean(np.sum((raw-a)**2,axis=1))))
    stats.update(rms_mm=rms*1000,remaining_pairs=len(query(x)))
    stats['requested_rms_mm']=requested*1000
    if not valid(x) or stats['remaining_pairs'] or rms>max(requested*.12,1e-7):
        print('CK_LENGTH_ERROR_STATS',stats,flush=True)
        raise ValueError('길이 보정의 목표 좌표 오차가 허용 범위를 초과합니다.')
    return x,stats
