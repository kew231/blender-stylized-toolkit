"""Run actual add-on operators in Blender background mode, isolated factory scene.
No external assets or existing project files are changed.
"""
import bpy, sys, pathlib, tempfile, json, numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck
s.live=False;s.hide_source=False;s.wizard_auto_focus=False
bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=32)
source=ctx.object;original=ck.basis(source).copy()
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_head_only=True;s.wizard_profile='QUICK_FACE'
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
assert bpy.ops.ck.wizard_next()=={'FINISHED'}
assert bpy.ops.ck.wizard_next()=={'FINISHED'}
assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
assert len(ck.meta(b)['controls'])==3 and s.wizard_index==-1
s.section='MORPH';s.control_filter='FACE';s.control_search='';s.control_page=5;s.control_search='턱';assert s.control_page==1
s.control_search='';s.control_filter='ALL'
d=ck.meta(b);cid=next(iter(d['controls']));h=ck.objects_for(b,ck.CID)[cid];ck.select_control(ctx,b,cid)
h.location.z-=.02;result=ck.evaluate(b,ctx,True,False);assert result is not None and np.isfinite(result).all()
assert np.max(np.abs(result-original))>.0001
s.smooth_mode='LOCAL';s.smooth=.65;s.iterations=6
assert bpy.ops.ck.smooth_settings()=={'FINISHED'}
assert bpy.ops.ck.shade_smooth()=={'FINISHED'}
s.preview_subdiv=1;assert bpy.ops.ck.preview_subdiv()=={'FINISHED'}
assert len(b.data.vertices)==len(original)
with tempfile.TemporaryDirectory(prefix='ck_release_') as td:
    s.library=td;s.kit_name='ReleaseSmoke';folder=ck.write_kit(ctx,b,'Masters')
    assert (folder/'manifest.json').exists() and (folder/'settings.json').exists()
    assert bpy.ops.ck.save_preset()=={'FINISHED'}
    preset=next(pathlib.Path(td).rglob('preset.json'))
    assert bpy.ops.ck.reset('EXEC_DEFAULT',all=True)=={'FINISHED'}
    assert bpy.ops.ck.load_preset(filepath=str(preset))=={'FINISHED'}
    np.testing.assert_allclose(ck.get_cache(b)['result'],result,atol=1e-6)
    s.shape_name='ReleaseExpression';s.shape_reset=True;s.shape_delta=False
    assert bpy.ops.ck.capture_shape()=={'FINISHED'}
    assert b.data.shape_keys.key_blocks.get('ReleaseExpression') is not None
    assert bpy.ops.ck.load_kit(filepath=str(folder/'kit.blend'),reset=True)=={'FINISHED'}
    restored=s.body;assert restored!=b and len(ck.meta(restored)['controls'])==3
    assert bpy.ops.ck.bake(keep_keys=False)=={'FINISHED'}
    assert ck.META not in ctx.object
np.testing.assert_array_equal(ck.basis(source),original)
character_kit.unregister()
print('CHARACTER KIT RELEASE INTEGRATION SMOKE PASS',flush=True)
