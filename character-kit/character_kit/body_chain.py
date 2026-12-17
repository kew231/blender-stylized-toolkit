"""Conservative upright body-chain support for neck and distal legs.
Not anatomical recognition: only enable after lower limb separation validation.
"""
import numpy as np

REGIONS=frozenset(('NECK','KNEE','ANKLE','FOOT'))

def smooth(x):
    x=np.clip(x,0.,1.)
    return x*x*(3-2*x)

def detect(base,plane):
    a=np.asarray(base,float)
    if a.ndim!=2 or a.shape[1]!=3 or len(a)<100 or not np.isfinite(a).all():return None
    lo=float(a[:,2].min());h=float(np.ptp(a[:,2]))
    if h<=1e-8:return None
    z=(a[:,2]-lo)/h;x=(a[:,0]-plane)/h
    # Need separated, plausible left and right lower limbs at several heights.
    for level in (.10,.22,.34):
        band=np.abs(z-level)<.045
        if band.sum()<12 or np.mean(np.abs(x[band])<.008)>.15:return None
        for side in (-1,1):
            ids=band&(side*x>0)
            if ids.sum()<5:return None
            v=side*x[ids]
            if np.median(v)<.018 or np.percentile(v,90)>.18:return None
    upper=(z>.88)&(np.abs(x)<.16)
    if upper.sum()<20:return None
    return dict(lo=lo,height=h,plane=float(plane))

def weights(base,profile,region,point):
    if profile is None or region not in REGIONS:return None
    a=np.asarray(base,float);p=np.asarray(point,float);h=profile['height'];lo=profile['lo']
    z=(a[:,2]-lo)/h;x=(a[:,0]-profile['plane'])/h
    cut=(p[2]-lo)/h
    if region=='NECK':
        if not .70<cut<.91 or abs(p[0]-profile['plane'])>.04*h:return None
        # Head moves coherently; a broad, smooth blend toward the upper chest.
        # Exclude arm silhouettes and distant parts below the head.
        begin=max(.68,cut-.10);end=min(.845,cut+.045)
        lateral=1-smooth((np.abs(x)-.055)/.07)
        gate=np.maximum(lateral,smooth((z-.815)/.030)*(1-smooth((np.abs(x)-.10)/.055)))
        w=smooth((z-begin)/(end-begin))*gate
    else:
        side=np.sign(p[0]-profile['plane'])
        if side==0 or abs(p[0]-profile['plane'])>.20*h:return None
        bounds={'KNEE':(.17,.39,.16,.035),'ANKLE':(.035,.17,.105,.022),'FOOT':(-.01,.10,.07,.008)}
        low,high,above,below=bounds[region]
        if not low<=cut<=high:return None
        begin=min(.49,cut+above);end=max(0.,cut-below)
        if begin<=end:return None
        # Independent sides; full distal weight when the local leg is separated.
        w=smooth((begin-z)/(begin-end))*smooth(side*x/.012)
    if np.count_nonzero(w>.95)<4:return None
    return w

def leg_component(base,graph,profile,side):
    """Restrict lower-limb support to the connected foot/calf chain.
    Avoid unrelated dangling arms or disconnected body islands in the same Z band.
    The supplied graph may include validated virtual seam edges.
    """
    if profile is None or side not in (-1,1):return None
    a=np.asarray(base,float);h=profile['height'];lo=profile['lo']
    z=(a[:,2]-lo)/h;x=side*(a[:,0]-profile['plane'])/h
    allowed=(z<.495)&(x>0)&(x<.22)
    left=allowed.copy();components=[]
    for seed in np.flatnonzero(allowed):
        if not left[seed]:continue
        stack=[int(seed)];left[seed]=False;ids=[]
        while stack:
            i=stack.pop();ids.append(i)
            for j,_ in graph[i]:
                if left[j]:left[j]=False;stack.append(j)
        components.append(np.asarray(ids,int))
    plausible=[ids for ids in components if len(ids)>=8 and z[ids].min()<.085 and z[ids].max()>.24]
    if not plausible:return None
    main=max(plausible,key=lambda ids:len(ids))
    accepted=np.zeros(len(a),bool);accepted[main]=True
    # Tiny detached toe/nail islands are permitted only near distal skin.
    anchor=main[z[main]<.12]
    # Decimation and split UV boundaries may separate an entire foot from
    # the calf. Attach only a distal-only component that meets the ankle
    # within a narrow tolerance; do not treat it as a small nail island.
    def gap(ids,near):
        if not len(near):return float('inf')
        return min(float(np.min(np.linalg.norm(a[ids[i:i+256],None,:]-a[near[j:j+512]][None,:,:],axis=2)))
                   for i in range(0,len(ids),256) for j in range(0,len(near),512))
    feet=sorted((ids for ids in components if ids is not main and len(ids)>=8 and
                z[ids].min()<.035 and z[ids].max()<.15),key=len,reverse=True)
    for ids in feet[:2]:
        if gap(ids,anchor)<=h*.009:
            accepted[ids]=True
    anchor=np.flatnonzero(accepted&(z<.12))
    if len(anchor):
        for ids in components:
            if accepted[ids].all() or len(ids)>min(256,max(32,len(main)//4)):continue
            if z[ids].max()>.12 or np.linalg.norm(np.ptp(a[ids],axis=0))>h*.065:continue
            # Require spatial proximity; don't weld or include unrelated islands.
            if gap(ids,anchor)<=h*.012:
                accepted[ids]=True
    return accepted

def exclusion_gate(graph,owned,width):
    """Geodesic C2 fade from an exclusively owned anatomical component.
    A separated hand close in Euclidean space is unaffected unless a short
    actual surface path (including validated seams) connects it to the leg.
    """
    import heapq
    owned=np.asarray(owned,bool)
    if width<=0 or len(graph)!=len(owned):raise ValueError('invalid ownership fade')
    dist=np.full(len(owned),np.inf);dist[owned]=0.
    heap=[]
    # Start only on boundary edges, not every interior leg vertex.
    for i in np.flatnonzero(owned):
        for j,length in graph[i]:
            if not owned[j] and length<width and length<dist[j]:
                dist[j]=length;heapq.heappush(heap,(length,j))
    while heap:
        d,i=heapq.heappop(heap)
        if d!=dist[i]:continue
        for j,l in graph[i]:
            nd=d+l
            if nd<width and nd<dist[j]:
                dist[j]=nd;heapq.heappush(heap,(nd,j))
    t=np.clip(dist/width,0.,1.)
    return t*t*t*(10+t*(-15+6*t))

def trunk_component(base,graph,profile,side,shoulder,distal,leg=None):
    """Identify torso/pelvis ownership by a verified anatomical separation.

    Flood from the independently connected lower limb below a sequence of
    armpit planes. Accept a plane only if all confirmed distal arm landmark
    surface seeds remain outside that body component. This avoids treating
    a wide pelvis near a hanging hand as part of the arm merely because its
    Euclidean distance to an extended arm centerline is small.
    """
    a=np.asarray(base,float)
    if profile is None:return None
    if leg is None:leg=leg_component(a,graph,profile,side)
    if leg is None:return None
    h=profile['height'];points=np.asarray(distal,float);shoulder=np.asarray(shoulder,float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<2:return None
    eligible=(side*(a[:,0]-profile['plane'])>0)&~leg
    if not eligible.any():return None
    seeds=[]
    for p in points:
        d=np.linalg.norm(a-p,axis=1);d[~eligible]=np.inf
        i=int(np.argmin(d))
        if d[i]>.075*h:return None
        seeds.append(i)
    # A plane at or immediately below the shoulder may include the arm
    # junction itself; descend until the anatomical components separate.
    for offset in (.035,.05,.065,.08,.10,.13):
        cut=shoulder[2]-offset*h;allowed=a[:,2]<cut
        visited=leg&allowed;stack=list(map(int,np.flatnonzero(visited)))
        while stack:
            i=stack.pop()
            for j,_ in graph[i]:
                if allowed[j] and not visited[j]:
                    visited[j]=True;stack.append(j)
        if np.any(visited[seeds]):continue
        visited|=leg
        return visited
    return None

def arm_exclusion(base,graph,profile,side,shoulder,distal,leg=None):
    """Zero on validated body-owned surface, C2 fade into shoulder.
    The independent leg remains excluded even if the upper separation is
    ambiguous. The caller can inspect the ownership status.
    """
    a=np.asarray(base,float)
    if profile is None:return np.ones(len(a)),None
    if leg is None:leg=leg_component(a,graph,profile,side)
    if leg is None:return np.ones(len(a)),None
    h=profile['height'];gate=exclusion_gate(graph,leg,h*.065)
    body=trunk_component(a,graph,profile,side,shoulder,distal,leg)
    if body is not None:gate=np.minimum(gate,exclusion_gate(graph,body,h*.045))
    return gate,body
