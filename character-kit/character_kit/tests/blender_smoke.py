"""Optional Blender-side smoke test. NOT executed in the build environment.
Usage: blender --background --factory-startup --python blender_smoke.py -- /path/to/addon_parent
The parent must contain character_kit/__init__.py (extract the ZIP first).
"""
import bpy, sys, tempfile, pathlib, numpy as np
from mathutils import Vector
if '--' in sys.argv:
    sys.path.insert(0,sys.argv[sys.argv.index('--')+1])
else:
    sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register()
ctx=bpy.context
ctx.scene.ck.live=False
bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=16,radius=1)
source=ctx.object; source.name='Smoke_Body'; original=ck.basis(source).copy()
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=ctx.scene.ck.body; assert b!=source and b.data!=source.data
ctx.scene.ck.make_pair=True; ctx.scene.ck.guided=False; ctx.scene.ck.region='CHEEK'; ctx.scene.ck.radius=20
c=ck.get_cache(b); seed=int(np.argmax(c['base'][:,0])); ck.register_point(ctx,b,c['base'][seed].tolist(),[seed]); d=ck.meta(b)
assert len(d['controls'])==2
assert ck.get_cache(b)['locals'] is not None
# Test selected control settings / weight-group isolation and restoration.
cid=ck.active_id(ctx,b,d)
ck.select_control(ctx,b,cid)
assert ctx.scene.ck.kind==d['controls'][cid]['kind']
other=b.vertex_groups.new(name='OriginalSkinWeight'); other.add([0],.4,'REPLACE')
ck.select_control(ctx,b,cid)
assert bpy.ops.ck.paint()=={'FINISHED'}
assert b.mode=='WEIGHT_PAINT' and other.lock_weight
assert bpy.ops.ck.finish_paint()=={'FINISHED'}
assert b.mode=='OBJECT' and not other.lock_weight
assert abs(other.weight(0)-.4)<1e-5
ck.select_control(ctx,b,cid)
cid=ck.active_id(ctx,b,d); handles=ck.objects_for(b,ck.CID)
h=handles[cid]; h.location.x+=.10; result=ck.evaluate(b,ctx,True,True)
assert np.max(np.abs(result-original))>.001
assert np.isfinite(result).all()
# First move after cache build should mirror to partner, including local axes.
ck.invalidate(b); ck.get_cache(b)
h.location.x+=.03
ck.evaluate(b,ctx,True,True)
pair=d['controls'][cid]['pair']
expected=ck.core.mirror_delta(ck.arr(ck.local_matrix(h,b)) @ np.linalg.inv(np.array(d['controls'][cid]['rest'])), d['plane']) @ np.array(d['controls'][pair]['rest'])
np.testing.assert_allclose(ck.arr(ck.local_matrix(handles[pair],b)),expected,atol=1e-5)
np.testing.assert_allclose(ck.basis(source),original)
# Test rigid socket attachment and its manually captured offset.
bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=8,radius=.08,location=(.5,-.5,0))
part=ctx.object; ctx.scene.ck.part_source=part; ctx.scene.ck.part_name='Eye'
ck.select_control(ctx,b,cid)
assert bpy.ops.ck.attach()=={'FINISHED'}
pid=ctx.scene.ck.part_id; p=ck.objects_for(b,ck.PID)[pid]; p.location.y+=.02
assert bpy.ops.ck.capture_offset()=={'FINISHED'}
assert np.isfinite(np.array(ck.meta(b)['parts'][pid]['offset'])).all()
# Exercise new multi-anchor eye attachment and a saved manual offset.
# This is a synthetic API test, not an anatomically validated eye.
anchor_ids=[int(i) for i in np.argsort(np.linalg.norm(ck.basis(b)-[.5,-.5,0],axis=1))[:16]]
ck.activate(ctx,b)
for v in b.data.vertices: v.select=v.index in anchor_ids
ctx.scene.ck.part_mode='EYE'
ctx.scene.ck.part_id=pid
assert bpy.ops.ck.refit_eye()=={'FINISHED'}
assert ck.meta(b)['parts'][pid]['fit']=='MULTI'
assert len(ck.meta(b)['parts'][pid]['indices'])==16
assert bpy.ops.ck.eye_clearance()=={'FINISHED'}
# Check actual part replacement retains socket ID.
bpy.ops.mesh.primitive_uv_sphere_add(segments=10,ring_count=6,radius=.09)
ctx.scene.ck.part_source=ctx.object
ck.activate(ctx,ck.objects_for(b,ck.PID)[pid])
assert bpy.ops.ck.replace_part()=={'FINISHED'}
assert pid in ck.objects_for(b,ck.PID)
with tempfile.TemporaryDirectory() as directory:
    ctx.scene.ck.library=directory; ctx.scene.ck.kit_name='Smoke'
    folder=ck.write_kit(ctx,b,'Masters'); assert (folder/'kit.blend').exists()
    assert bpy.ops.ck.load_kit(filepath=str(folder/'kit.blend'),reset=True)=={'FINISHED'}
    restored=ctx.scene.ck.body; assert restored!=b and len(ck.meta(restored)['parts'])==1
    assert bpy.ops.ck.bake(keep_keys=False)=={'FINISHED'}
    assert ck.META not in ctx.object
print('CHARACTER KIT BLENDER SMOKE: PASS')
character_kit.unregister()
