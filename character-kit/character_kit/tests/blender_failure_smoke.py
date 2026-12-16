"""Actual Blender failure/recovery checks, with deliberately injected errors."""
import bpy,numpy as np,pathlib,sys,tempfile,json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.hide_source=False;s.wizard_auto_focus=False
def failed(fn):
    try:
        ret=fn()
        assert ret=={'CANCELLED'},ret
    except RuntimeError:
        pass
bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16);src=ctx.object
assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body;s.wizard_head_only=True;s.wizard_profile='QUICK_FACE'
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
assert bpy.ops.ck.wizard_next()=={'FINISHED'}
bpy.data.objects.remove(s.wizard_marker,do_unlink=True)
assert bpy.ops.ck.wizard_stop()=={'FINISHED'} and s.wizard_index==-1
assert len(ck.meta(b)['controls'])==1
# Failed model clone: existing kit and source remain.
bpy.ops.mesh.primitive_cube_add();candidate=ctx.object;objs=set(o.name for o in bpy.data.objects);colls=set(c.name for c in bpy.data.collections)
old_setup=ck.setup_key
def throw(*args):raise RuntimeError('INJECTED_SETUP_FAILURE')
ck.setup_key=throw
try:failed(lambda:bpy.ops.ck.register_model())
finally:ck.setup_key=old_setup
assert s.body==b and set(o.name for o in bpy.data.objects)==objs and set(c.name for c in bpy.data.collections)==colls
assert candidate.name in bpy.data.objects
ck.activate(ctx,b);s.section='MORPH';s.control_filter='ALL';cid=next(iter(ck.meta(b)['controls']));ck.select_control(ctx,b,cid)
h=ck.objects_for(b,ck.CID)[cid];before=ck.arr(ck.local_matrix(h,b));d=ck.meta(b)
with tempfile.TemporaryDirectory() as td:
    s.library=td;s.kit_name='FailureTest'
    # Save one valid master, then simulate a failed write. Existing version untouched.
    valid=ck.write_kit(ctx,b,'Masters');old_atomic=ck.core.atomic_json
    def fail_write(path,data):
        if pathlib.Path(path).name=='settings.json':raise OSError('INJECTED_DISK_FAILURE')
        return old_atomic(path,data)
    ck.core.atomic_json=fail_write
    try:
        try:ck.write_kit(ctx,b,'Masters');raise AssertionError('save should fail')
        except OSError:pass
    finally:ck.core.atomic_json=old_atomic
    assert valid.exists() and len(list(pathlib.Path(td).rglob('manifest.json')))==1
    # Apply a valid preset, inject a solve failure once; ensure complete rollback.
    moved=before.copy();moved[2,3]+=.02
    p=pathlib.Path(td)/'preset.json';p.write_text(json.dumps({'schema':ck.core.SCHEMA,'template':d['template'],'topology':d['topology'],'controls':{cid:moved.tolist()},'parts':{}}))
    old_evaluate=ck.evaluate;count=[0]
    def fail_solve(*args,**kw):
        count[0]+=1
        if count[0]==1:raise ValueError('INJECTED_DEFORMATION_FAILURE')
        return old_evaluate(*args,**kw)
    ck.evaluate=fail_solve
    try:failed(lambda:bpy.ops.ck.load_preset(filepath=str(p)))
    finally:ck.evaluate=old_evaluate
    assert count[0]==2
    np.testing.assert_allclose(ck.arr(ck.local_matrix(h,b)),before,atol=1e-7)
    assert ck.meta(b)==d
assert np.isfinite(ck.evaluate(b,ctx,True,False)).all()
print('FULL_ADDON_FAILURE_RECOVERY_PASS',flush=True)
character_kit.unregister()
