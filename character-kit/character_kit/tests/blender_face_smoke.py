"""Full addon integration smoke test, supplied for execution in Blender.
Not executed in the local build container. Uses synthetic skin and a brow strip.
blender -b --factory-startup --python-exit-code 1 --python blender_face_smoke.py
"""
import pathlib, sys, tempfile
import bpy, numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register(); ctx=bpy.context; s=ctx.scene.ck; s.live=False
bpy.ops.mesh.primitive_grid_add(x_subdivisions=16,y_subdivisions=16,size=2)
source=ctx.object; s.hide_source=False
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body; a=ck.basis(b); assert len(a)>100
# Register a master controller and socket anchors.
s.region='BROW'; s.kind='SURFACE'; s.radius=30; s.make_pair=False; s.guided=False
seed=int(np.argmin(np.linalg.norm(a-[0,0,0],axis=1)))
ck.register_point(ctx,b,a[seed].tolist(),[seed]); d=ck.meta(b); cid=next(iter(d['controls']))
def select(ids):
    ck.activate(ctx,b)
    for v in b.data.vertices:v.select=v.index in ids
root_ids=np.argsort(np.linalg.norm(a,axis=1))[:16].tolist();select(root_ids)
s.socket_name='Root';s.socket_mode='SCALE';s.socket_child=False
assert bpy.ops.ck.add_socket()=={'FINISHED'};root=s.socket_id
child_ids=np.argsort(np.linalg.norm(a-[.4,0,0],axis=1))[:12].tolist();select(child_ids)
s.socket_name='Child';s.socket_mode='EYE';s.socket_child=True
assert bpy.ops.ck.add_socket()=={'FINISHED'};child=s.socket_id
assert ck.meta(b)['sockets'][child]['parent']==root
assert bpy.ops.ck.socket_guide()=={'FINISHED'};assert ck.guide_object(b)
# Standalone part; keep its current position when linking and unlinking.
bpy.ops.mesh.primitive_cube_add(size=.04,location=(.05,.05,.02));part=ctx.object
s.part_source=part;s.part_name='Test part';s.part_mode='RIGID';ck.select_control(ctx,b,cid)
assert bpy.ops.ck.attach()=={'FINISHED'};pid=s.part_id
assert bpy.ops.ck.link_socket()=={'FINISHED'};assert ck.meta(b)['parts'][pid]['socket']==child
assert bpy.ops.ck.unlink_socket()=={'FINISHED'};assert not ck.meta(b)['parts'][pid].get('socket')
# Project a planar mesh to the registered patch, using actual operators.
bpy.ops.mesh.primitive_grid_add(x_subdivisions=4,y_subdivisions=3,size=.12,location=(0,0,.01));brow=ctx.object
s.part_source=brow;s.part_name='Brow';s.part_mode='RIGID';ck.select_control(ctx,b,cid)
assert bpy.ops.ck.attach()=={'FINISHED'};brow_id=s.part_id
select(list(range(len(a))));s.curve_range=5;s.curve_gap=.04;s.curve_strength=1
assert bpy.ops.ck.fit_curve()=={'FINISHED'};assert ck.meta(b)['parts'][brow_id]['mode']=='CURVE_FIT'
# Shape capture, then activate the standard key to exercise visible-shape follow.
h=ck.objects_for(b,ck.CID)[cid];ck.activate(ctx,h);h.location.z+=.04
r=ck.evaluate(b,ctx,True,False);s.shape_name='BrowUp';s.shape_reset=True;s.shape_delta=False
assert bpy.ops.ck.capture_shape()=={'FINISHED'}
k=b.data.shape_keys.key_blocks['BrowUp'];assert k.value==0
k.value=1;ck.evaluate(b,ctx,True,False)
np.testing.assert_allclose(ck.get_cache(b)['visible'],r,atol=1e-6)
k.value=0;ck.evaluate(b,ctx,True,False)
with tempfile.TemporaryDirectory() as td:
    s.library=td;s.kit_name='FaceSmoke';folder=ck.write_kit(ctx,b,'Masters')
    assert bpy.ops.ck.load_kit(filepath=str(folder/'kit.blend'),reset=True)=={'FINISHED'}
    restored=s.body;assert len(ck.meta(restored)['sockets'])==2
    assert bpy.ops.ck.bake(keep_keys=True)=={'FINISHED'}
    assert ctx.object.data.shape_keys.key_blocks.get('BrowUp')
print('CHARACTER KIT FACE INTEGRATION SMOKE: PASS')
character_kit.unregister()
