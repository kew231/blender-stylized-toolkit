"""Actual Blender UV-split seam test with a generated two-island quad mesh."""
import bpy,numpy as np,sys,pathlib
from mathutils import Matrix, Vector
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.hide_source=False
# Two connected surfaces with separate index ranges on their shared boundary.
verts=[];faces=[];n=15
for lo,hi in ((-1.,0.),(0.,1.)):
 off=len(verts)
 for j in range(n):
  for i in range(n):verts.append((lo+(hi-lo)*i/(n-1),0.,-1+2*j/(n-1)))
 for j in range(n-1):
  for i in range(n-1):
   k=off+j*n+i;faces.append((k,k+1,k+n+1,k+n))
m=bpy.data.meshes.new('split_grid');m.from_pydata(verts,[],faces);m.update()
o=bpy.data.objects.new('split_grid',m);ctx.scene.collection.objects.link(o);ck.activate(ctx,o)
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;c=ck.get_cache(b);a=c['base'];original=ck.basis(o).copy()
s.region='CUSTOM';s.custom_name='Seam test';s.make_pair=False;s.guided=False;s.radius=24;s.hardness=.1
point=np.array([-.1,0.,.0]);seed=int(np.argmin(np.linalg.norm(a-point,axis=1)))
cid=ck.register_point(ctx,b,point,[seed])
d=ck.meta(b);c=ck.get_cache(b);groups=ck.weight_seams(c)
assert len(groups)==n
w=ck.weight_array(b,d['controls'][cid]['group'])
assert np.count_nonzero(w[n*n:])>0
for ids in groups:np.testing.assert_allclose(w[ids],w[ids[0]],atol=1/4096)
h=c['handles'][cid];rest=Matrix(d['controls'][cid]['rest']);mat=rest.copy();mat.translation+=Vector((0,.15,.03));ck.set_local(h,b,mat)
r=ck.evaluate(b,ctx,True,False);delta=r-a
for ids in groups:np.testing.assert_allclose(delta[ids],np.broadcast_to(delta[ids[0]],(len(ids),3)),atol=1e-7)
assert np.max(np.linalg.norm(delta,axis=1))>.05
ck.set_local(h,b,rest);np.testing.assert_allclose(ck.evaluate(b,ctx,True,False),a,atol=1e-8)
np.testing.assert_array_equal(ck.basis(o),original);np.testing.assert_array_equal(ck.basis(b),a)
print('WEIGHT_SEAM_REAL_BLENDER_PASS',len(groups),int((w>0).sum()))
character_kit.unregister()
