"""Broad facial silhouette Shape Key. Confirmed landmarks, not face recognition."""
import numpy as np
from . import structure,adaptive_engine,final_solver
def prepare(base,controls,plane,front):
    a=np.asarray(base,float);p={}
    for region in ('CHIN','JAW','CHEEK','ORBIT'):
        v=[np.asarray(c['rest'],float)[:3,3] for c in controls.values() if c.get('region')==region and not c.get('detail_key') and not c.get('parent') and c.get('enabled',True)]
        count=1 if region=='CHIN' else 2
        if len(v)!=count:raise ValueError('confirm '+region+' landmarks')
        v=np.asarray(v);p[region]=v.mean(axis=0)
        if count==2:
            if np.prod(v[:,0]-plane)>=0:raise ValueError('face landmarks must straddle centerline')
            p[region+'_half']=float(np.mean(np.abs(v[:,0]-plane)))
    chin,jaw,cheek,orbit=[p[k][2] for k in ('CHIN','JAW','CHEEK','ORBIT')]
    span=orbit-chin
    if not (span>np.ptp(a[:,2])*.025 and chin<jaw<cheek<orbit and (jaw-chin)/span<.55 and (cheek-chin)/span>.35):raise ValueError('face landmark height order invalid')
    return p,span

def _legacy_deform(base,controls,plane,front,values,protect,seams):
    a=np.asarray(base,float);p,span=prepare(a,controls,plane,front)
    values=np.asarray(values,float)
    if values.shape!=(4,) or not np.isfinite(values).all() or np.any(np.abs(values)>.30):raise ValueError('invalid silhouette range')
    jaw,cheek,upper,length=values;z=a[:,2];x=np.abs(a[:,0]-plane);out=a.copy()
    j=p['JAW'][2];c=p['CHEEK'][2];o=p['ORBIT'][2];ch=p['CHIN'][2]
    mid=(j+c)*.5
    # Side-of-face weight: preserve center lip/nose detail; fade backward and
    # toward the neck. Distinct cores do not add competing jaw/cheek scale.
    wj=structure.smooth((z-(ch-span*.26))/(j-(ch-span*.26)))*(1-structure.smooth((z-j)/(mid-j)))
    wc=structure.smooth((z-mid)/(c-mid))*(1-structure.smooth((z-c)/(o+span*.15-c)))
    for w,k in ((wj,'JAW'),(wc,'CHEEK')):
        w*=structure.smooth(x/max(p[k+'_half']*.6,span*.08))
        w*=structure.smooth((front*(a[:,1]-p[k][1])+span*.35)/(span*.24))
    wu=structure.smooth((z-o)/(span*.35))
    out[:,0]+=(a[:,0]-plane)*(jaw*wj+cheek*wc+upper*wu)
    wl=structure.smooth((z-(ch-span*.30))/(span*.30))*(1-structure.smooth((z-ch)/(o-ch)))
    wl*=structure.smooth((front*(a[:,1]-p['CHIN'][1])+span*.45)/(span*.25))
    out[:,2]-=span*length*wl
    freedom=np.asarray(protect)<=1e-8
    return final_solver.share_correction(a,out,freedom,seams)

def section_scale(z,chin,jaw,cheek,orbit,jaw_value,cheek_value):
    span=orbit-chin;lower=chin-span*.20
    s0=jaw_value*structure.smooth((z-lower)/(jaw-lower))
    s1=jaw_value+(cheek_value-jaw_value)*structure.smooth((z-jaw)/(cheek-jaw))
    s2=cheek_value*(1-structure.smooth((z-cheek)/(orbit+span*.18-cheek)))
    return np.where(z<=jaw,s0,np.where(z<=cheek,s1,s2))

def deform(base,controls,plane,front,values,protect,seams):
    a=np.asarray(base,float);p,span=prepare(a,controls,plane,front)
    values=np.asarray(values,float)
    if values.shape!=(4,) or not np.isfinite(values).all() or np.any(np.abs(values)>.30):raise ValueError('invalid silhouette range')
    jaw,cheek,upper,length=values;z=a[:,2];x=np.abs(a[:,0]-plane);out=a.copy()
    ch,j,c,o=[p[k][2] for k in ('CHIN','JAW','CHEEK','ORBIT')]
    scale=section_scale(z,ch,j,c,o,jaw,cheek)
    half=np.interp(z,[ch,j,c,o],[p['JAW_half'],p['JAW_half'],p['CHEEK_half'],p['ORBIT_half']])
    yref=np.interp(z,[ch,j,c,o],[p[k][1] for k in ('CHIN','JAW','CHEEK','ORBIT')])
    lateral=structure.smooth(x/np.maximum(half*.6,span*.08))
    frontgate=structure.smooth((front*(a[:,1]-yref)+span*.40)/(span*.30))
    wu=structure.smooth((z-o)/(span*.65))
    out[:,0]+=(a[:,0]-plane)*(scale*lateral*frontgate+upper*wu)
    wl=structure.smooth((z-(ch-span*.18))/(span*.18))*(1-structure.smooth((z-ch)/(o-ch)))
    wl*=structure.smooth((front*(a[:,1]-p['CHIN'][1])+span*.25)/(span*.22))
    out[:,2]-=span*length*wl
    return final_solver.share_correction(a,out,np.asarray(protect)<=1e-8,seams)

def solve(base,raw,ref,graph,protect,seams,query,triangles):
    a=np.asarray(base,float);r=np.asarray(raw,float)
    def valid(x):return np.isfinite(x).all() and not any(adaptive_engine.distortion_counts(x,ref))
    x=r;counts=adaptive_engine.distortion_counts(x,ref)
    if any(counts):
        x,_,_=final_solver.constrained_strain(a,x,ref,graph,protect,seams,adaptive_engine.distortion_counts,(a.copy(),0.,False))
    if not valid(x):raise ValueError('silhouette strain correction failed')
    pairs=query(x);initial=len(pairs)
    if pairs:
        x,left=final_solver.separate_contact_candidates(x,triangles,pairs,query,graph,protect,seams,valid)
        if left:x,left,_=final_solver.resolve_collisions_regional(a,x,triangles,query(x),query,graph,protect,seams,valid)
    rms=float(np.sqrt(np.mean(np.sum((x-r)**2,axis=1))))
    target=float(np.sqrt(np.mean(np.sum((r-a)**2,axis=1))))
    if not valid(x) or query(x) or rms>max(target*.15,1e-7):raise ValueError('silhouette correction exceeded target tolerance')
    return x,{'initial_pairs':initial,'remaining_pairs':len(query(x)),'target_rms_mm':rms*1000,'target_relative_error':rms/max(target,1e-12)}
