"""Run in Blender: blender -b --factory-startup --python-exit-code 1 --python tests/blender_final_solver_smoke.py.
Uses synthetic geometry; no external models. This script was not executed in the packaging environment.
"""
import bpy,sys,pathlib,numpy as np
from mathutils import Matrix,Vector
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register()
ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.hide_source=False
# Confirm actual BVH detects a new crossing and the repair eliminates it.
a=np.array([[0.,0,0],[1,0,0],[0,1,0],[.25,.25,1],[.25,.25,2],[.75,.25,1],[4,0,0],[5,0,0],[4,1,0]])
t=np.arange(9).reshape(-1,3);e=np.array([[i,j] for x,y,z in t for i,j in ((x,y),(y,z),(z,x))])
c={'base':a,'triangles':t,'edges':e,'faces':t.tolist(),'diag':np.linalg.norm(np.ptp(a,axis=0)),'smooth_graph':ck.surface_smooth.prepare(a,e),'protect':np.zeros(len(a))}
c['geometry_ref']=dict(c);raw=a.copy();raw[3:6,2]-=1.5;raw[6:]+=np.array([1.,0,0]);query=ck.overlap_query(c)
assert query(raw)=={(0,1)}
result,left,_=ck.final_solver.resolve_collisions(a,raw,t,query(raw),query,c['smooth_graph'],c['protect'],c['seam_batches'])
assert left==0 and not query(result);np.testing.assert_allclose(result[6:],raw[6:])
# Test real registered Blender master and physical volume operator.
a=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1.]])
t=[[0,2,1],[0,1,3],[1,2,3],[2,0,3]]
mesh=bpy.data.meshes.new('CKFinalFixture');mesh.from_pydata(a.tolist(),[],t);mesh.update()
obj=bpy.data.objects.new('CKFinalFixture',mesh);ctx.scene.collection.objects.link(obj);ck.activate(ctx,obj)
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_index=-1
assert bpy.ops.ck.final_solver(feature='VOLUME')=={'FINISHED'}
assert ck.meta(b)['physical_volume']
# Test display-only delta rotation isolation on a genuine Blender object.
h=bpy.data.objects.new('CKFrameFixture',None);ctx.scene.collection.objects.link(h);h.parent=b;h.matrix_parent_inverse=Matrix.Identity(4)
h.location=(.3,.4,.5);h.rotation_euler=(.1,.2,.3);h.scale=(1.1,.9,1.)
rest=ck.arr(ck.local_matrix(h,b));frame=np.array(Matrix.Rotation(.5,3,'Z'))
cache={'handles':{'h':h},'adaptive_field':(None,None,{},1.,False,{'h':frame}),'d':{'detail_follow':True}}
ck.apply_detail_follow(b,cache,{'h':np.array([.1,.2,.3])});ctx.view_layer.update()
np.testing.assert_allclose(ck.arr(ck.local_matrix(h,b)),rest,atol=1e-6)
ck.set_local(h,b,rest);ctx.view_layer.update();np.testing.assert_allclose(ck.arr(ck.local_matrix(h,b)),rest,atol=1e-6)
ck.clear_detail_offset(h);ctx.view_layer.update();np.testing.assert_allclose(ck.arr(ck.local_matrix(h,b)),rest,atol=1e-6)
character_kit.unregister();print('CK_FINAL_SOLVER_SMOKE_PASS')
