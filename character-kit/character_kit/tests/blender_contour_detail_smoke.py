"""Real Blender contour regression; optional separate stylized Face/Body fixtures.
Run with -- --face-only for a standalone head; -- --full for a combined body.
No test asset is bundled.
"""
import bpy,numpy as np,sys,pathlib,json,time
from collections import Counter
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck
s.live=False;s.wizard_auto_focus=False;s.hide_source=False
full='--full' in sys.argv
verts=[];faces=[]
for name in ('Face','Body') if full else ('Face',):
    o=bpy.data.objects.get(name)
    if o:
        off=len(verts);verts.extend(tuple(o.matrix_world @ v.co) for v in o.data.vertices)
        faces.extend(tuple(off+i for i in p.vertices) for p in o.data.polygons)
if verts:
    mesh=bpy.data.meshes.new('ContourFixture');mesh.from_pydata(verts,[],faces);mesh.update()
    source=bpy.data.objects.new('ContourFixture',mesh);ctx.scene.collection.objects.link(source);ck.activate(ctx,source)
else:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64,ring_count=48);source=ctx.object;full=False
original=ck.basis(source).copy()
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_head_only=not full;s.wizard_profile='FULL' if full else 'FACE'
# Same heuristic registration on baseline and candidate, no manual correction.
assert bpy.ops.ck.center_plane('EXEC_DEFAULT',automatic=True)=={'FINISHED'}
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
while s.wizard_index>=0:
    try:r=bpy.ops.ck.wizard_next()
    except RuntimeError as exc:
        if not s.make_pair or not any(k in str(exc) for k in ('반대쪽','대칭','중앙선')):raise
        s.make_pair=False;r=bpy.ops.ck.wizard_next()
    assert r=={'FINISHED'}
c=ck.get_cache(b);d=ck.meta(b);base=c['base'].copy();diag=c['diag'];plane=d['plane']
old_meta=json.dumps(d['controls'],sort_keys=True)
old_weights=ck.weight_arrays(b,[v['group'] for v in d['controls'].values()])
p=np.array([np.array(v['rest'])[:3,3] for v in d['controls'].values() if ck.wizard.group(v.get('region')) in {'FACE','EYES','NOSE','MOUTH'}])
scale=float(np.linalg.norm(np.ptp(p,axis=0)))
s.mirror_move=False
# Existing controls must not change after adding neutral details.
def reset():
    assert bpy.ops.ck.reset('EXEC_DEFAULT',all=True)=={'FINISHED'}
orig_ids=[k for k,v in d['controls'].items() if v.get('region') in ('JAW','CHEEK','CHIN')]
baseline={}
for k in orig_ids:
    ck.objects_for(b,ck.CID)[k].location.x+=scale*.005
    baseline[k]=ck.evaluate(b,ctx,True,False).copy();reset()
s.detail_scope='FACE';s.detail_density='HIGH'
assert bpy.ops.ck.generate_detail('EXEC_DEFAULT')=={'FINISHED'}
d2=ck.meta(b);added={k:v for k,v in d2['controls'].items() if v.get('detail_key')}
assert added
assert json.dumps({i:d2['controls'][i] for i in d['controls']},sort_keys=True)==old_meta
for g,w in old_weights.items():np.testing.assert_array_equal(ck.weight_array(b,g),w)
for k,expected in baseline.items():
    ck.objects_for(b,ck.CID)[k].location.x+=scale*.005
    np.testing.assert_allclose(ck.evaluate(b,ctx,True,False),expected,atol=1e-8,rtol=0);reset()
contours={k:v for k,v in added.items() if v['detail_group']=='FACE'}
edges=np.array(c['edges'],int);length=np.linalg.norm(base[edges[:,0]]-base[edges[:,1]],axis=1)
valid=length>scale*1e-5
edges=edges[valid];length=length[valid]
seam_groups=ck.weight_seams(c)
rows=[];failures=[]
for k,info in contours.items():
    w=ck.weight_array(b,info['group']);side=info['weight_side'];support=np.count_nonzero(w>1/4096)
    assert support>=3 and np.isfinite(w).all() and np.max(w)<=1
    opposite=side*(base[:,0]-plane)<=0
    if side:assert np.max(w[opposite],initial=0)==0
    # The face controls must not affect the neck/torso in a full body.
    if full:
        assert np.max(w[base[:,2]<p[:,2].min()-scale*.24],initial=0)==0
    h=ck.objects_for(b,ck.CID)[k]
    for axis in range(3):
        for factor in (.005,.015):
            h.location[axis]+=scale*factor
            try:
                out=ck.evaluate(b,ctx,True,False)
                disp=out-base;assert np.isfinite(out).all() and np.max(np.abs(disp))>1e-8
                affected=np.max(w[edges],axis=1)>1e-5
                ratio=np.abs(np.linalg.norm(out[edges[:,0]]-out[edges[:,1]],axis=1)/length-1)
                seam_error=max((float(np.max(np.linalg.norm(disp[g]-disp[g[0]],axis=1))) for g in seam_groups),default=0.)
                leak=float(np.max(np.linalg.norm(disp[opposite],axis=1),initial=0.)) if side else 0.
                rows.append(dict(recipe=info['detail_recipe'],label=info['label'],axis=axis,factor=factor,support=int(support),
                    strain95=float(np.percentile(ratio[affected],95)) if np.any(affected) else 0.,
                    strain_max=float(np.max(ratio)),seam=seam_error,opposite=leak))
            except Exception as exc:failures.append((info['label'],axis,factor,str(exc)))
            reset()
# Combined bilateral jaw and cheek moves, realistic small displacement.
multi=0
for recipes in (('jaw_cheek','jaw_middle_upper'),('cheek_mouth','lower_cheek','cheek_front'),('jaw_front_upper','chin_side_upper')):
    group=[(k,v) for k,v in contours.items() if v['detail_recipe'] in recipes]
    if not group:continue
    for k,info in group:
        ck.objects_for(b,ck.CID)[k].location.x+=info['weight_side']*scale*.008
    try:
        out=ck.evaluate(b,ctx,True,False);assert np.isfinite(out).all();multi+=1
    except Exception as exc:failures.append(('combined',recipes,str(exc)))
    reset()
keys=set(v['detail_key'] for v in added.values())
assert bpy.ops.ck.generate_detail('EXEC_DEFAULT')=={'FINISHED'}
newkeys=[v['detail_key'] for v in ck.meta(b)['controls'].values() if v.get('detail_key')]
assert len(newkeys)==len(set(newkeys)) and keys<=set(newkeys)
# Focused contour mode is supported in 0.3.1; old baseline uses face scope.
if hasattr(ck.auto_detail,'CONTOUR_PATCHES'):
    s.detail_scope='CONTOUR'
    _,plans,_=ck.detail_plans(ctx,b)
    assert all(item['group']=='FACE' for item in plans)
    for scope,keys_allowed in [('JAW_DETAIL',ck.auto_detail.JAW_DETAIL),('CHEEK_DETAIL',ck.auto_detail.CHEEK_DETAIL)]:
        s.detail_scope=scope;_,plans,_=ck.detail_plans(ctx,b)
        assert all(item['recipe'] in keys_allowed for item in plans)
assert bpy.ops.ck.remove_detail('EXEC_DEFAULT')=={'FINISHED'}
assert json.dumps(ck.meta(b)['controls'],sort_keys=True)==old_meta
for g,w in old_weights.items():np.testing.assert_array_equal(ck.weight_array(b,g),w)
if hasattr(ck.auto_detail,'CONTOUR_PATCHES'):
    for scope,keys_allowed in [('JAW_DETAIL',ck.auto_detail.JAW_DETAIL),('CHEEK_DETAIL',ck.auto_detail.CHEEK_DETAIL)]:
        s.detail_scope=scope;_,plans,_=ck.detail_plans(ctx,b)
        assert plans and all(item['recipe'] in keys_allowed for item in plans)
        assert bpy.ops.ck.generate_detail('EXEC_DEFAULT')=={'FINISHED'}
        assert all(v['detail_recipe'] in keys_allowed for v in ck.meta(b)['controls'].values() if v.get('detail_key'))
        assert bpy.ops.ck.remove_detail('EXEC_DEFAULT')=={'FINISHED'}
        assert json.dumps(ck.meta(b)['controls'],sort_keys=True)==old_meta
np.testing.assert_array_equal(ck.basis(source),original)
np.testing.assert_array_equal(ck.basis(b),base)
print('CONTOUR_RESULT',json.dumps(dict(version=ck.VERSION,vertices=len(base),full=full,added=len(added),contour=len(contours),
    recipes=dict(Counter(v['detail_recipe'] for v in contours.values())),moves=len(rows),combined=multi,failures=failures,
    repeated_extra=len(newkeys)-len(keys),rows=rows)),flush=True)
assert not failures
character_kit.unregister()
print('CONTOUR_DETAIL_PASS',flush=True)
