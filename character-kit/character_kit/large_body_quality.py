"""Compare independently verified body fields; never replace a safe result
with a lower-retention or rougher alternative. All acceptance is discrete.
"""
import numpy as np
from . import large_body as modern,large_body_reference as legacy,adaptive_engine,final_solver,surface_smooth
NAMES=modern.NAMES
SAMPLES=(.125,.25,.375,.5,.625,.75,.875,1.)
GROUPS=((0,1,2,3,4),(5,6),(7,8),(9,10,11,12))

def prepare(base,controls,plane,weights,graph):
    old=legacy.prepare(base,controls,plane,weights,graph)
    new=modern.prepare(base,controls,plane,weights,graph)
    return old,new

def choose(baseline,candidate,active):
    if baseline is None:return candidate
    if candidate is None:return baseline
    a,b=baseline[1],candidate[1]
    fa=np.array([a['channel_factors'][k] for k in NAMES])[active]
    fb=np.array([b['channel_factors'][k] for k in NAMES])[active]
    # No unrequested regression in any active channel.
    if np.any(fb<fa-1e-9):return baseline
    transition_a=a.get('normalized_transition_p95',a['normalized_roughness'])
    transition_b=b.get('normalized_transition_p95',b['normalized_roughness'])
    if transition_b>transition_a*1.12+1e-12:return baseline
    if np.mean(fb)>np.mean(fa)+1e-9:
        return candidate if b['normalized_roughness']<=a['normalized_roughness']*1.15+1e-12 else baseline
    if b['normalized_roughness']<a['normalized_roughness']*.995:return candidate
    return baseline

def solve(base,plans,values,protect,seams,reference,graph,query,triangles,full_query=None):
    a=np.asarray(base,float);values=np.asarray(values,float);fixed=np.asarray(protect)>1e-8
    active=np.abs(values)>1e-8
    if not active.any():raise ValueError('neutral request')
    old,new=plans;full_query=full_query or query
    z=a[:,2];h=old['h'];transition=(z>old['k'][2]-.09*h)&(z<old['levels'][1]+.015*h)
    for sh,el,wr,mask in old['arms']:
        transition|=(mask>.05)&((np.linalg.norm(a-el,axis=1)<h*.085)|(np.linalg.norm(a-sh,axis=1)<h*.09))
    transition&=~fixed
    dense=len(a)>=40000;calls=0;attempts=0;diagnostics=[]
    def counted(x):
        nonlocal calls
        calls+=1;return query(x)
    def valid(x):
        return np.isfinite(x).all() and np.array_equal(x[fixed],a[fixed]) and not any(adaptive_engine.distortion_counts(x,reference))
    def audit(x,checker):
        for u in SAMPLES:
            y=a+(x-a)*u
            st=adaptive_engine.distortion_counts(y,reference)
            if any(st):return False,(u,'strain',list(st))
            hit=checker(y)
            if hit:return False,(u,'contacts',len(hit))
        return True,None
    def metrics(x,r,f,method):
        delta=x-a;err=float(np.sqrt(np.mean(np.sum((x-r)**2,axis=1))))
        request=float(np.sqrt(np.mean(np.sum((r-a)**2,axis=1))))
        if request<=1e-8 or err>request*.12:return None
        moving=(~fixed)&(graph[3]>0)&(np.any(delta!=0,axis=1)|np.any(r!=a,axis=1))
        rough=surface_smooth.roughness(a,x,moving,graph)
        rms=float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
        if rms<=1e-8:return None
        residual=np.linalg.norm(delta-surface_smooth.average(delta,graph),axis=1)
        p95=float(np.percentile(residual[transition],95)) if transition.any() else rough
        # Same source-vertex bands, so width measurement doesn't drift with height.
        sections={}
        for name,z in zip(('hip','waist','chest','shoulder'),old['levels'][:4]):
            ids=(np.abs(a[:,2]-z)<old['h']*.025)&(np.abs(a[:,0]-old['plane'])<old['h']*.14)&(old['arm']<.35)
            if ids.sum()<6:continue
            width=lambda y:float(np.percentile(y[ids,0],95)-np.percentile(y[ids,0],5))
            sections[name]={'base_mm':width(a)*1000,'target_mm':width(r)*1000,'actual_mm':width(x)*1000}
        return dict(method=method,factor=float(np.min(f[active])),mean_factor=float(np.mean(f[active])),channel_factors={k:float(v) for k,v in zip(NAMES,f)},target_error_mm=err*1000,target_rms_mm=request*1000,roughness_mm=rough*1000,normalized_roughness=rough/rms,transition_p95_mm=p95*1000,normalized_transition_p95=p95/rms,max_mm=float(np.max(np.linalg.norm(delta,axis=1))*1000),height_mm=float(np.ptp(x[:,2])*1000),sections=sections)
    def accept(x,r,f,method):
        x=np.asarray(x,np.float32).astype(float)
        if not valid(x):return None
        m=metrics(x,r,f,method)
        if m is None:return None
        ok,reason=audit(x,counted)
        if not ok:diagnostics.append({'method':method,'failure':reason});return None
        return x,m
    def attempt(r,f,method,polish=False):
        nonlocal attempts
        attempts+=1
        x=modern.polish_field(a,r,new,graph,protect,seams)[0] if polish else r
        # At most one local endpoint repair; avoid hundreds of full audits.
        if not valid(x):
            x,_,_=final_solver.constrained_strain(a,x,reference,graph,protect,seams,adaptive_engine.distortion_counts,(a.copy(),0.,False))
        if valid(x):
            pairs=counted(x)
            if pairs and len(pairs)<=8:
                x,_=final_solver.coherent_contact_repair(a,x,triangles,pairs,counted,graph,protect,seams,valid,limit=old['h']*.008,max_queries=8 if dense else 18)
        return accept(x,r,f,method)
    def reference_candidate():
        try:
            x,m=legacy.solve(a,old,values,protect,seams,reference,graph,counted,triangles,max_repair_queries=6 if dense else None)
            f=np.array([m['channel_factors'][k] for k in NAMES])
            r=legacy.deform(a,old,values*f,protect,seams)
            return accept(x,r,f,'reference')
        except ValueError as ex:diagnostics.append({'method':'reference','failure':str(ex)})
        return None
    # The previously verified second iteration is the reference on ordinary
    # meshes. Dense meshes first try full raw fields and use bounded repairs.
    baseline=reference_candidate() if not dense else None
    full=np.ones(len(values));best=baseline
    factors=[full]
    if baseline is not None:
        f=np.array([baseline[1]['channel_factors'][k] for k in NAMES])
        if not np.array_equal(f,full):factors.append(f)
    for f in factors:
        r=modern.deform(a,new,values*f,protect,seams)
        for polish in (False,True):
            best=choose(best,attempt(r,f,'continuous_polished' if polish else 'continuous',polish),active)
        clearance=modern.deform_clearance(a,new,values*f,protect,seams)
        for polish in (False,True):
            best=choose(best,attempt(clearance,f,'clearance_polished' if polish else 'clearance',polish),active)
    if baseline is not None:
        # Polish the proven field too; its own requested geometry remains
        # the error reference. This is the safe alternative when the newer
        # radial field introduces collisions.
        f=np.array([baseline[1]['channel_factors'][k] for k in NAMES])
        r=legacy.deform(a,old,values*f,protect,seams)
        polished=modern.polish_field(a,baseline[0],new,graph,protect,seams)[0]
        best=choose(best,accept(polished,r,f,'reference_polished'),active)
    if dense:
        r=legacy.deform(a,old,values,protect,seams)
        baseline=attempt(r,full,'reference_fast')
        # Only use the more expensive reference search when no full-strength
        # result is available. Dense input has not been reference-certified.
        if baseline is None and (best is None or best[1]['factor']<.999):baseline=reference_candidate()
        best=choose(baseline,best,active)
    if best is None:
        # Eight-sample acceptance can reject the former four-sample solution.
        # Try only finite reduced requests, retaining the full validation.
        for f in (.85,.70,.50,.35,.25):
            fv=np.full(len(values),f)
            for field,plan,method in ((legacy,old,'reference_reduced'),(modern,new,'continuous_reduced')):
                r=field.deform(a,plan,values*fv,protect,seams)
                best=choose(best,attempt(r,fv,method),active)
            if best is not None:break
    if best is None:raise ValueError('대폭 체형: 8개 중간 검사 통과 후보 없음 '+str(diagnostics[-3:]))
    x,m=best
    ok,reason=audit(x,full_query)
    if not ok:
        if baseline is None or not audit(baseline[0],full_query)[0]:raise ValueError('대폭 체형 최종 전체 BVH 실패 '+str(reason))
        x,m=baseline
    m=dict(m,reference=None if baseline is None else baseline[1],attempts=attempts,query_calls=calls,checked_weights=list(SAMPLES),rejected=diagnostics)
    return x,m
