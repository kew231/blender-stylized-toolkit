"""Test automatic secondary pivots in actual Blender; optional Face/Body fixture."""
import bpy,numpy as np,sys,pathlib,json,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.wizard_auto_focus=False
verts=[];faces=[]
face_only='--face-only' in sys.argv
for name in (('Face',) if face_only else ('Face','Body')):
    o=bpy.data.objects.get(name)
    if o:
        offset=len(verts);verts.extend(tuple(o.matrix_world @ v.co) for v in o.data.vertices)
        faces.extend(tuple(offset+i for i in f.vertices) for f in o.data.polygons)
if verts:
    m=bpy.data.meshes.new('CombinedFixture');m.from_pydata(verts,[],faces);m.update()
    source=bpy.data.objects.new('CombinedFixture',m);ctx.scene.collection.objects.link(source);ck.activate(ctx,source)
else:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64,ring_count=48);source=ctx.object
original=ck.basis(source).copy()
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_head_only=face_only or not bool(verts);s.wizard_profile='FULL' if verts and not face_only else 'FACE'
assert bpy.ops.ck.center_plane('EXEC_DEFAULT',automatic=True)=={'FINISHED'}
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
while s.wizard_index>=0:
    try:result=bpy.ops.ck.wizard_next()
    except RuntimeError as exc:
        if s.make_pair and ('반대쪽' in str(exc) or '대칭' in str(exc) or '중앙선' in str(exc)):
            s.make_pair=False;result=bpy.ops.ck.wizard_next()
        else:raise
    assert result=={'FINISHED'}
d=ck.meta(b);base=ck.basis(b).copy();before=json.dumps(d['controls'],sort_keys=True)
old=ck.weight_arrays(b,[v['group'] for v in d['controls'].values()])
diag=ck.get_cache(b)['diag'];s.mirror_move=False
# Compare existing transforms before and after adding neutral secondary controls.
ids=list(d['controls'])[:6];baseline={}
for cid in ids:
    h=ck.objects_for(b,ck.CID)[cid];h.location.z+=diag*.0007
    baseline[cid]=ck.evaluate(b,ctx,True,False).copy()
    assert bpy.ops.ck.reset('EXEC_DEFAULT',all=True)=={'FINISHED'}
t=time.perf_counter()
assert bpy.ops.ck.analyze_detail()=={'FINISHED'}
analysis_time=time.perf_counter()-t
assert json.dumps(ck.meta(b)['controls'],sort_keys=True)==before
s.detail_density='NORMAL';t=time.perf_counter()
assert bpy.ops.ck.generate_detail('EXEC_DEFAULT')=={'FINISHED'}
generation_time=time.perf_counter()-t
d2=ck.meta(b);added={i:v for i,v in d2['controls'].items() if v.get('detail_key')}
assert added and len(added)<=48
assert json.dumps({i:d2['controls'][i] for i in d['controls']},sort_keys=True)==before
for group,w in old.items():np.testing.assert_array_equal(ck.weight_array(b,group),w)
np.testing.assert_array_equal(ck.basis(b),base)
np.testing.assert_array_equal(ck.key_coords(b.data.shape_keys.key_blocks[ck.KEY]),base)
for cid,expected in baseline.items():
    ck.objects_for(b,ck.CID)[cid].location.z+=diag*.0007
    np.testing.assert_allclose(ck.evaluate(b,ctx,True,False),expected,rtol=0,atol=1e-8)
    assert bpy.ops.ck.reset('EXEC_DEFAULT',all=True)=={'FINISHED'}
# Every added control is actually moved, not just registered.
moves=0;fails=[];support=[];seams=0
for cid,v in added.items():
    w=ck.weight_array(b,v['group']);assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1
    support.append(int(np.count_nonzero(w)))
    side=v['weight_side']
    if side:assert not np.any(w[side*(base[:,0]-d2['plane'])<=0])
    if v.get('pair'):assert added[v['pair']]['pair']==cid
    h=ck.objects_for(b,ck.CID)[cid]
    for axis in (0,2):
        h.location[axis]+=diag*.0007
        try:
            out=ck.evaluate(b,ctx,True,False)
            assert np.isfinite(out).all() and np.max(np.abs(out-base))>1e-8
            moves+=1
        except Exception as e:fails.append((v['label'],axis,str(e)))
        assert bpy.ops.ck.reset('EXEC_DEFAULT',all=True)=={'FINISHED'}
# Repeating the same settings cannot create the same keys.
old_keys={v['detail_key'] for v in added.values()}
assert bpy.ops.ck.generate_detail('EXEC_DEFAULT')=={'FINISHED'}
current=ck.meta(b)['controls'];keys=[v['detail_key'] for v in current.values() if v.get('detail_key')]
assert len(keys)==len(set(keys)) and old_keys<=set(keys)
assert bpy.ops.ck.remove_detail('EXEC_DEFAULT')=={'FINISHED'}
assert json.dumps(ck.meta(b)['controls'],sort_keys=True)==before
for group,w in old.items():np.testing.assert_array_equal(ck.weight_array(b,group),w)
np.testing.assert_array_equal(ck.basis(source),original)
groups={}
for v in added.values():groups[v['detail_group']]=groups.get(v['detail_group'],0)+1
print('AUTO_DETAIL_RESULT',json.dumps(dict(vertices=len(base),original=len(d['controls']),added=len(added),groups=groups,moves=moves,failures=fails,support=[min(support),max(support)],analysis_s=analysis_time,generation_s=generation_time,repeated_extra=len(keys)-len(added),original_motion_max_error=0.0)),flush=True)
assert not fails
character_kit.unregister()
print('AUTO_DETAIL_SMOKE_PASS',flush=True)
