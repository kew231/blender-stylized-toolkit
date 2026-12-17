"""Source-aware thickness profiles for continuous body fields.

A soft-mass profile adds a more nearly constant layer of thickness, unlike
uniform multiplicative scaling which exaggerates already large muscles.
This is a style-specific geometric model, not a tissue or anatomy simulator.
"""
import numpy as np

def sample_sections(a,t,mask,axes):
    a=np.asarray(a,float);t=np.asarray(t,float);mask=np.asarray(mask,float)
    positions=[];radii=[]
    for c in np.linspace(.10,.90,13):
        ids=(mask>.8)&(np.abs(t-c)<.065)
        if ids.sum()<12:continue
        spans=[]
        for axis in axes:
            q=np.percentile(a[ids]@axis,[5,95]);spans.append(float(q[1]-q[0]))
        if min(spans)<1e-8:continue
        positions.append(c);radii.append(.5*np.sqrt(spans[0]*spans[1]))
    return np.asarray(positions),np.asarray(radii)

def mass_gain(a,t,mask,axes,softness=.75):
    """Smooth section-dependent radius gain, without modifying rest mesh.
    Smaller cross-sections receive more of the requested thickness while
    already broad sections receive less. Preserve the endpoint fade imposed
    by the caller and bound gains to avoid uncontrolled local expansion.
    """
    pos,rad=sample_sections(a,t,mask,axes)
    if len(rad)<5:return np.ones(len(a))
    reference=float(np.percentile(rad,60))
    gains=np.clip((1-softness)+softness*reference/np.maximum(rad,1e-12),.78,1.65)
    t=np.clip(np.asarray(t,float),pos[0],pos[-1])
    weights=np.exp(-.5*((t[:,None]-pos[None,:])/.085)**2)
    return (weights@gains)/np.maximum(weights.sum(axis=1),1e-15)

def soft_mass_request(values):
    """Only propose this interpretation for an unambiguously thick, short
    compound request; ordinary custom and athletic sliders stay unchanged.
    """
    v=np.asarray(values,float)
    return bool(v[2]>=.15 and v[3]>=.10 and (v[5]>=.15 or v[6]>=.15) and np.min(v[7:11])<=-.10)

def balanced_gain(a,t,mask,axes,amount):
    """Redistribute added thickness from broad bulges toward narrow sections.
    Directional measurements are combined using the geometric mean. The
    source is untouched at zero request. Preserve mean requested added radius
    over the sampled sections before the final interpolation and end fade.
    """
    pos,rad=sample_sections(a,t,mask,axes)
    if amount<=0 or len(rad)<7:return np.ones(len(a))
    # Broad local-linear trend avoids flattening the normal endpoint taper.
    distance=pos[:,None]-pos[None,:]
    w=np.exp(-.5*(distance/.14)**2)
    sw=w.sum(axis=1);sx=(w*distance).sum(axis=1);sxx=(w*distance**2).sum(axis=1)
    sy=w @ rad;sxy=(w*distance) @ rad
    trend=(sxx*sy-sx*sxy)/np.maximum(sw*sxx-sx*sx,1e-15)
    reference=float(np.percentile(rad,60))
    desired=.30*rad+.70*reference+2.2*(trend-rad)
    target=rad.sum()
    lo=.42*rad;hi=1.85*rad
    left=-2*reference;right=2*reference
    for _ in range(32):
        mid=.5*(left+right)
        if np.clip(desired+mid,lo,hi).sum()<target:left=mid
        else:right=mid
    gain=np.clip(desired+.5*(left+right),lo,hi)/rad
    tt=np.clip(np.asarray(t,float),pos[0],pos[-1]);w=np.exp(-.5*((tt[:,None]-pos[None,:])/.055)**2)
    return (w @ gain)/np.maximum(w.sum(axis=1),1e-15)
