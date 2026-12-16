import bpy,bmesh,numpy as np,sys,pathlib,tempfile
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.wizard_auto_focus=False
bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=24)
assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body
# Before landmarks exist, topology edits can be accepted.
assert bpy.ops.ck.edit_master()=={'FINISHED'}
bm=bmesh.from_edit_mesh(b.data);bm.edges.ensure_lookup_table();bmesh.ops.subdivide_edges(bm,edges=[bm.edges[0]],cuts=1);bmesh.update_edit_mesh(b.data)
assert bpy.ops.ck.rebase_master('EXEC_DEFAULT')=={'FINISHED'}
assert ck.topo(b)==ck.meta(b)['topology'] and not ck.meta(b)['controls']
# Use a fresh symmetric mesh for the bilateral creation failure fixture.
bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=32)
assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body;s.wizard_head_only=True;s.wizard_profile='QUICK_FACE'
assert bpy.ops.ck.wizard_start()=={'FINISHED'};assert bpy.ops.ck.wizard_next()=={'FINISHED'}
orig=ck.new_control;calls=[0]
def injected(*args,**kwargs):
    calls[0]+=1
    if calls[0]==2:raise RuntimeError('INJECTED_SECOND_PIVOT_FAILURE')
    return orig(*args,**kwargs)
groups={g.name for g in b.vertex_groups};objs=set(ck.objects_for(b,ck.CID))
ck.new_control=injected
try:
    try:assert bpy.ops.ck.wizard_next()=={'CANCELLED'}
    except RuntimeError as exc:assert 'INJECTED_SECOND_PIVOT_FAILURE' in str(exc)
    assert {g.name for g in b.vertex_groups}==groups and set(ck.objects_for(b,ck.CID))==objs
    assert set(ck.meta(b)['controls'])==objs and s.region=='JAW'
finally:ck.new_control=orig
# Inject the next suggestion failure after the jaw is confirmed. Old preview must not be reused.
orig_suggest=ck.wizard.suggest
def fail_suggest(*args,**kwargs):raise RuntimeError('INJECTED_NEXT_RECOMMENDATION_FAILURE')
ck.wizard.suggest=fail_suggest
try:
    assert bpy.ops.ck.wizard_next()=={'FINISHED'}
    assert s.wizard_marker is None and len(ck.meta(b)['controls'])==3
    try:assert bpy.ops.ck.wizard_next()=={'CANCELLED'}
    except RuntimeError as exc:assert '다시 추천' in str(exc)
    assert len(ck.meta(b)['controls'])==3
finally:ck.wizard.suggest=orig_suggest
assert bpy.ops.ck.wizard_resuggest()=={'FINISHED'};assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
# External Basis edit without a planned snapshot is explicitly supported
# when connectivity is unchanged; prior coordinates may require manual checks.
d=ck.meta(b);prior={i:ck.weight_array(b,v['group']).copy() for i,v in d['controls'].items()}
ck.activate(ctx,b);b.active_shape_key_index=0
bpy.ops.object.mode_set(mode='EDIT');bm=bmesh.from_edit_mesh(b.data)
for v in bm.verts:v.co.z+=.01
bmesh.update_edit_mesh(b.data);bpy.ops.object.mode_set(mode='OBJECT');ck.invalidate(b)
assert bpy.ops.ck.rebase_master('EXEC_DEFAULT')=={'FINISHED'}
for i,v in ck.meta(b)['controls'].items():np.testing.assert_array_equal(ck.weight_array(b,v['group']),prior[i])
# Save and reload a snapshot mid-edit. Use Object Mode to save safely.
assert bpy.ops.ck.edit_master()=={'FINISHED'}
bm=bmesh.from_edit_mesh(b.data)
for v in bm.verts:v.co.y+=.01
bmesh.update_edit_mesh(b.data);bpy.ops.object.mode_set(mode='OBJECT')
path=str(pathlib.Path(tempfile.mkdtemp(prefix='ck023_edit_'))/'working.blend')
bpy.ops.wm.save_as_mainfile(filepath=path);bpy.ops.wm.open_mainfile(filepath=path)
ctx=bpy.context;s=ctx.scene.ck;b=s.edit_owner
assert b and ck.edit_snapshot(b) is not None
assert bpy.ops.ck.rebase_master('EXEC_DEFAULT')=={'FINISHED'}
assert s.edit_owner is None and b.data.attributes.get(ck.EDIT_SNAPSHOT) is None
print('CK023_SNAPSHOT_SAVE_RELOAD_AND_ROLLBACK_PASS')
character_kit.unregister()
