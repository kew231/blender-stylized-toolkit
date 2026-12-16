"""Full add-on wizard smoke test; requires Blender. No UI automation claims.
blender -b --factory-startup --python-exit-code 1 --python tests/blender_wizard_smoke.py -- /path/to/extracted/parent
"""
import bpy,numpy as np,sys,pathlib
sys.path.insert(0,sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck
s.live=False
bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=32)
source=ctx.object;original=ck.basis(source).copy()
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_profile='QUICK_FACE';s.wizard_head_only=True;s.wizard_auto_focus=False
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
assert s.region=='CHIN' and s.wizard_marker.show_in_front and s.wizard_marker.lock_location[0]
assert not s.make_pair
assert ck.wizard_marker_ready(s,ck.wizard_step(s))
s.wizard_marker.location.x=.01 # deliberate off-axis data; central policy overrides it
s.make_pair=True # deliberately wrong setting
# Fail only the next recommendation after the Chin has been committed.
original_suggest=ck.wizard.suggest
def fail_suggest(*args,**kwargs):raise RuntimeError('INJECTED_NEXT_RECOMMENDATION_FAILURE')
ck.wizard.suggest=fail_suggest
try:
    assert bpy.ops.ck.wizard_next()=={'FINISHED'}
    assert s.wizard_index==1 and s.wizard_marker is None
    assert not ck.wizard_marker_ready(s,ck.wizard_step(s))
    assert len(ck.meta(b)['controls'])==1
    try:
        rejected=bpy.ops.ck.wizard_next()
        assert rejected=={'CANCELLED'}
    except RuntimeError as exc:assert '다시 추천' in str(exc)
    assert len(ck.meta(b)['controls'])==1
    assert s.wizard_index==1
finally:ck.wizard.suggest=original_suggest
assert bpy.ops.ck.wizard_resuggest()=={'FINISHED'}
assert ck.wizard_marker_ready(s,ck.wizard_step(s))
d=ck.meta(b);assert len(d['controls'])==1
cid=next(iter(d['controls']));assert d['controls'][cid]['pair'] is None and d['controls'][cid]['rest'][0][3]==0
chin=ck.objects_for(b,ck.CID)[cid]
assert not chin.hide_get() and chin.hide_select
assert s.wizard_marker!=chin and ctx.view_layer.objects.active==s.wizard_marker
assert not s.wizard_marker.hide_select
s.wizard_show_confirmed=False
assert chin.hide_get() and chin.hide_select and not s.wizard_marker.hide_get()
s.wizard_show_confirmed=True
assert not chin.hide_get()
assert s.region=='JAW'
# The current preview must be larger even when normal controls are enlarged.
s.handle_size=3
ck.apply_visibility(ctx,b)
assert chin.empty_display_size<s.wizard_marker.empty_display_size
s.handle_size=1
assert bpy.ops.ck.wizard_next()=={'FINISHED'}
d=ck.meta(b);assert len(d['controls'])==3
assert sum(v.get('pair') is not None for v in d['controls'].values())==2
assert all(not o.hide_get() and o.hide_select for o in ck.objects_for(b,ck.CID).values())
assert ctx.view_layer.objects.active==s.wizard_marker
assert all(not o.select_get() for o in ck.objects_for(b,ck.CID).values())
assert bpy.ops.ck.wizard_next(skip=True)=={'FINISHED'}
assert len(ck.meta(b)['controls'])==3
assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
assert s.wizard_index==-1 and not s.wizard_marker and not s.live
assert all(not o.hide_select and ck.WIZ_SELECT not in o for o in ck.objects_for(b,ck.CID).values())
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
assert s.region=='CHEEK' # previously confirmed Chin/Jaw automatically skipped
assert all(not o.hide_get() and o.hide_select for o in ck.objects_for(b,ck.CID).values())
# Recovery must preserve a user's preexisting selection lock.
assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
chin.hide_select=True
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
assert chin.hide_select
assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
assert chin.hide_select and ck.WIZ_SELECT not in chin
chin.hide_select=False
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
bpy.data.objects.remove(s.wizard_marker,do_unlink=True)
assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
s.control_filter='FACE';s.control_search='턱 중심';s.show_only_selected=False
assert bpy.ops.ck.filter_controls()=={'FINISHED'}
assert sum(not o.hide_get() for o in ck.objects_for(b,ck.CID).values())==1
np.testing.assert_array_equal(ck.basis(source),original)
np.testing.assert_array_equal(ck.basis(b),original)
# Verify source-less, bare mesh registration and no accidental marker in library collection.
assert not any(o.get(ck.WIZ_MARK) for o in ck.coll_for(b).objects)
character_kit.unregister()
print('CHARACTER KIT WIZARD FULL SMOKE: PASS')
