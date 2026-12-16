"""Full add-on smoke script, run in Blender 5.3.1 or compatible version.
blender -b --factory-startup --python-exit-code 1 --python tests/blender_smoothing_smoke.py -- /path/to/extracted/parent
"""
import bpy, numpy as np, sys, pathlib
sys.path.insert(0,sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register()
s=bpy.context.scene.ck;s.live=False;s.wizard_auto_focus=False
bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16)
source=bpy.context.object;original=ck.basis(source).copy()
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_profile='QUICK_FACE';s.wizard_head_only=True
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
assert bpy.ops.ck.wizard_next()=={'FINISHED'}
assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
assert s.wizard_index==-1 and not s.wizard_marker
s.smooth_mode='LOCAL';s.smooth=.65;s.iterations=6
assert bpy.ops.ck.smooth_settings()=={'FINISHED'}
assert ck.meta(b)['smooth_mode']=='LOCAL'
assert bpy.ops.ck.shade_smooth()=={'FINISHED'}
assert all(p.use_smooth for p in b.data.polygons)
s.preview_subdiv=1
assert bpy.ops.ck.preview_subdiv()=={'FINISHED'}
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
assert len(b.evaluated_get(dg).data.vertices)>len(original)
assert len(b.data.vertices)==len(original)
s.preview_subdiv=0
assert bpy.ops.ck.preview_subdiv()=={'FINISHED'}
assert not b.get('ck_preview_subdiv_name')
np.testing.assert_array_equal(ck.basis(source),original)
np.testing.assert_array_equal(ck.basis(b),original)
character_kit.unregister()
print('CHARACTER KIT FULL SMOOTHING SMOKE: PASS')
