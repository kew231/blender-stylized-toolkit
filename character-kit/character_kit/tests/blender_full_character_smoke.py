"""Actual Blender full 39-stage registration on combined public fixture geometry.
This verifies the pipeline, not anatomical accuracy of automatically suggested locations.
"""
import bpy,numpy as np,sys,pathlib,json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.wizard_auto_focus=False
verts=[];faces=[]
for name in ('Face','Body'):
    o=bpy.data.objects.get(name)
    if not o:raise RuntimeError('compatible comparison model required')
    offset=len(verts);verts.extend(tuple(o.matrix_world @ v.co) for v in o.data.vertices)
    faces.extend(tuple(offset+i for i in p.vertices) for p in o.data.polygons)
m=bpy.data.meshes.new('combined_fixture');m.from_pydata(verts,[],faces);m.update()
o=bpy.data.objects.new('combined_fixture',m);ctx.scene.collection.objects.link(o);ck.activate(ctx,o)
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_profile='FULL';s.wizard_head_only=False
assert bpy.ops.ck.center_plane('EXEC_DEFAULT',automatic=True)=={'FINISHED'}
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
registered=[];fallback=[]
for _ in range(39):
    r=s.region
    try:
        result=bpy.ops.ck.wizard_next()
    except RuntimeError as exc:
        if s.make_pair and ('반대쪽' in str(exc) or '대칭' in str(exc) or '중앙선' in str(exc)):
            s.make_pair=False
            result=bpy.ops.ck.wizard_next();fallback.append(r)
        else:raise
    assert result=={'FINISHED'};registered.append(r)
assert len(registered)==39 and s.wizard_index==-1
d=ck.meta(b);base=ck.basis(b);support=[]
for cid,v in d['controls'].items():
    w=ck.weight_array(b,v['group'])
    assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1 and np.count_nonzero(w)>0
    side=v.get('weight_side',0)
    if side:assert np.all(w[side*(base[:,0]-d['plane'])<=0]==0)
    support.append(int(np.count_nonzero(w)))
assert bpy.ops.ck.rebuild_weights('EXEC_DEFAULT')=={'FINISHED'}
print('FULL_CHARACTER_023_PASS',json.dumps({'steps':len(registered),'controls':len(d['controls']),'single_side_fallback':fallback,'weight_support':[min(support),max(support)]}))
character_kit.unregister()
