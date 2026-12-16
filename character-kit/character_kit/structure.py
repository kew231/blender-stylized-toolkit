"""Opt-in broad anatomical scale layer for upright humanoids. No weight writes.
Regions use confirmed landmarks; cross sections are geometric heuristics, not anatomy recognition.
"""
import numpy as np

REGIONS={'HEAD','WAIST','PELVIS_VOLUME','RIBCAGE','ABDOMEN','NECK'}

def smooth(x):
    t=np.clip(x,0.,1.);return t*t*t*(t*(6.*t-15.)+10.)

def prepare(base,controls,plane,protect):
    a=np.asarray(base,float); h=float(np.ptp(a[:,2])); plans={}
    if h<1e-8:return plans
    z=(a[:,2]-a[:,2].min())/h; x=np.abs(a[:,0]-plane)/h
    anchors={v.get('region'):np.asarray(v['rest'],float)[:3,3] for v in controls.values() if not v.get('parent')}
    if not {'HEAD','WAIST','PELVIS_VOLUME'}<=anchors.keys():return plans
    zz={k:(v[2]-a[:,2].min())/h for k,v in anchors.items()}
    if not (.83<zz['HEAD']<=1.02 and .36<zz['PELVIS_VOLUME']<zz['WAIST']<.72 and zz['WAIST']-zz['PELVIS_VOLUME']>.025):return plans
    parents={v.get('parent') for v in controls.values()}
    counts={r:sum(v.get('region')==r for v in controls.values()) for r in REGIONS}
    for k,v in controls.items():
        r=v.get('region');p=np.asarray(v['rest'],float)[:3,3].copy()
        if r not in REGIONS or counts[r]!=1 or v.get('weight_source')!='AUTO' or v.get('parent') or k in parents or v.get('detail_key') or v.get('pair') or v.get('kind') not in {'SCALE','VOLUME'}:continue
        q=zz[r]
        if abs(p[0]-plane)>h*.015:continue
        if r=='HEAD':
            bottom=max(.80,min(q-.035,zz.get('NECK',.82)+.027))
            w=smooth((z-bottom)/max(.035,q-.035-bottom));band=(z>=q-.035)&(x<.13)
        else:
            if r=='NECK':
                if not .72<q<.9:continue
                width,fade,cap=.018,.045,.065
            else:
                if not .37<q<.76:continue
                width,fade,cap=.025,.105,.14
                nearby=[abs(q-zj) for rj,zj in zz.items() if rj in REGIONS-{'HEAD','NECK',r} and abs(q-zj)>1e-5]
                if nearby:width=min(width,.40*min(nearby))
            band=(np.abs(z-q)<=width)&(x<cap)
            w=(1-smooth((np.abs(z-q)-width)/fade))*(1-smooth((x-cap)/.045))
        if np.count_nonzero(band)<8:continue
        p[0]=plane;p[1]=.5*(np.percentile(a[band,1],5)+np.percentile(a[band,1],95))
        w*=1-np.clip(protect,0,1)
        plans[k]=(p,w,band)
    return plans

def separate(base,controls,currents,plans):
    """Consume only positive body-axis diagonal scaling; preserve translations,
    manual groups and arbitrary rotated transforms in the legacy path."""
    a=np.asarray(base,float);out=a.copy();legacy=dict(currents);active=[];scales={}
    for k,(p,w,band) in plans.items():
        if k not in controls or k not in currents:continue
        v=controls[k];rest=np.asarray(v['rest'],float);m=np.asarray(currents[k],float)
        if not v.get('enabled',True) or not v.get('strength',1.):continue
        t=m @ np.linalg.inv(rest);linear=t[:3,:3];diag=np.diag(linear)
        if not np.allclose(linear,np.diag(diag),atol=1e-7,rtol=0) or np.any(diag<=0) or np.allclose(diag,1.,atol=1e-8,rtol=0):continue
        plain=m.copy();plain[:3,:3]=rest[:3,:3];legacy[k]=plain
        scales[k]=diag;active.append(k)
    # Interpolate between active torso sections without diluting either core.
    torso=REGIONS-{'HEAD','NECK'};z=a[:,2]
    for k in active:
        p,w,band=plans[k];v=controls[k];w=w.copy()
        if v.get('region') in torso:
            own=float(np.max(np.abs(z[band]-p[2])))
            for j in active:
                if j==k or controls[j].get('region') not in torso:continue
                pj,_,bj=plans[j];other=float(np.max(np.abs(z[bj]-pj[2])))
                gap=abs(p[2]-pj[2])-own-other
                if gap>1e-9:
                    w*=smooth(((z-pj[2])*np.sign(p[2]-pj[2])-other)/gap)
        out+=(a-p)*(scales[k]-1.)*w[:,None]*float(np.clip(v.get('strength',1.),0,1))
    return out,legacy,active
