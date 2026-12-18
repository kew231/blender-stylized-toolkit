"""Standalone numpy checks. No Blender or model downloads."""
import sys,types,pathlib,numpy as np
ck=types.ModuleType('character_kit');ck.__path__=[str(pathlib.Path(__file__).resolve().parents[1]/'character_kit')];sys.modules[ck.__name__]=ck
from character_kit import core,freeform as f
x=np.asarray([[i,j,k] for k in (0.,.01) for j in range(-6,7) for i in range(-6,7)],float)
t=[]
for offset in (0,169):
    for j in range(12):
        for i in range(12):
            a=offset+13*j+i;t.extend([[a,a+1,a+14],[a,a+14,a+13]])
t=np.array(t);e=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[0,2]],t[:,[1,2]]]),axis=1),axis=0)
c=dict(base=x,diag=17.,triangles=t,edges=e,geometry_ref={},d=dict(plane=0.),seam_batches=[],protect=np.zeros(len(x)))
g=core.adjacency(x,e)
def mirror():return np.arange(len(x)).reshape(-1,13)[:,::-1].ravel()
r=dict(label='tip',on=True,mode='MOVE',seeds=[86],mirror=True,radius=25.,hard=.15,gain=1.,move=[.1,.2,-.2],angle=.24,push=-.3,scale=[15,-8,10],axis='Z')
for mode in ('MOVE','TWIST','SCALE','INFLATE'):
    r['mode']=mode
    f.validate([r],len(x))
    parts=f.weight_field(c,r,g,mirror)
    y=f.edit(c,x,r,parts)
    assert np.max(np.abs(y-x))>.05
    np.testing.assert_allclose(y[mirror()],y*[-1,1,1],atol=1e-10)
    assert np.array_equal(y[169:],x[169:])
    np.testing.assert_allclose(f.edit(c,x,r,parts),y,atol=0)
    f.verify(c,x,y)
    print('PASS',mode,'symmetry, determinism, disconnected layers')
r.update(mode='MOVE',seeds=[84])
y=f.edit(c,x,r,f.weight_field(c,r,g,mirror))
np.testing.assert_allclose(y[84]-x[84],[0,.2,-.2],atol=1e-10)
for invalid in (dict(radius=0),dict(seeds=[len(x)]),dict(push=float('nan')),dict(move=[1,2]),dict(mode='UNKNOWN')):
    try:f.validate([dict(r,**invalid)],len(x))
    except ValueError:continue
    raise AssertionError(invalid)
try:f.verify(c,x,y,lambda z:{(1,2)})
except ValueError:pass
else:raise AssertionError('missed collision')
print('PASS center, rejection, malformed inputs')
