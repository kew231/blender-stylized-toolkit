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
s.mirror_move=False
orig={k:v.copy() for k,v in d['controls'].items()}
raw=ck.weight_arrays(b,[v['group'] for v in orig.values()])
def reset():
    assert bpy.ops.ck.reset('EXEC_DEFAULT',all=True)=={'FINISHED'}
s.detail_scope='CONTOUR';s.detail_density='HIGH'
assert bpy.ops.ck.detail_link(mode='ADAPTIVE')=={'FINISHED'}
_,plans,stats=ck.detail_plans(ctx,b)
assert plans
assert bpy.ops.ck.generate_detail('EXEC_DEFAULT')=={'FINISHED'}
d=ck.meta(b);details={i:v for i,v in d['controls'].items() if v.get('detail_key')}
assert details
h=ck.objects_for(b,ck.CID);c=ck.get_cache(b)
scale=ck.auto_detail.face_scale({(v.get('region'),int(np.sign(np.asarray(v['rest'])[0,3]-plane))):(i,np.asarray(v['rest'])[:3,3]) for i,v in orig.items()},diag)
primary=[i for i,v in orig.items() if v.get('region') in {'CHIN','JAW','CHEEK','MOUTH','ORBIT','BROW','EAR','HEAD'}]

# Compare primary-only against legacy, then inspect transported detail frames,
# joint changes, region protection, raw weights and cache reuse.
rest={k:np.asarray(v['rest'],float) for k,v in d['controls'].items()}

assert bpy.ops.ck.detail_link(mode='ADAPTIVE')=={'FINISHED'}
c=ck.get_cache(b)
n=0; residual_count=0; max_primary_error=0.; max_seam=0.; max_other=0.; eye_before=0.; eye_after=0.; cache_reuses=0; failures=[]
metrics=[]
for i in primary:
    related=[k for k,v in details.items() if i in v.get('detail_anchors',[])]
    if not related:continue
    for axis in range(3):
        cur={k:v.copy() for k,v in rest.items()}
        cur[i][axis,3]+=scale*.008
        # Include a scale at an eye center where available.
        if orig[i]['kind']=='SCALE':
            cur[i][:3,:3]*=1.035
        if orig[i]['kind']=='FREE':
            from mathutils import Matrix
            cur[i][:3,:3]=np.array(Matrix.Rotation(.08,3,'Y')) @ cur[i][:3,:3]
        legacy=ck.legacy_deform_geometry(c,cur)
        out=ck.deform_geometry(c,cur)
        max_primary_error=max(max_primary_error,float(np.max(np.abs(legacy-out))))
        np.testing.assert_allclose(out,legacy,rtol=0,atol=1e-8)
        n+=1
        field=c['adaptive_field']
        for k in related[:2]:
            # actual operator path: pivot movement after parent deformation
            ck.set_local(h[i],b,cur[i])
            p=ck.evaluate(b,ctx,True,False)
            np.testing.assert_allclose(p,out,rtol=0,atol=2e-6)
            expected=ck.adaptive_engine.follow(c['base'],p,c['adaptive']['bindings'][k])
            np.testing.assert_allclose(np.asarray(h[k].delta_location),expected,rtol=0,atol=2e-6)
            cached=c['adaptive_field']
            h[k].location[(axis+1)%3]+=scale*.003
            rr=ck.evaluate(b,ctx,True,False)
            assert np.max(np.abs(rr-p))>1e-9
            assert c['adaptive_field'] is cached
            cache_reuses+=1
            residual=rr-p
            side=int(details[k].get('weight_side',0))
            if side:
                mask=side*(base[:,0]-plane)<=0
                max_other=max(max_other,float(np.max(np.linalg.norm(residual[mask],axis=1),initial=0.)))
            max_seam=max(max_seam,max((float(np.max(np.linalg.norm(residual[g]-residual[g[0]],axis=1))) for g in ck.weight_seams(c)),default=0.))
            residual_count+=1
            reset()
            assert np.max(np.abs(ck.evaluate(b,ctx,True,False)-base))<1e-7
# compare effective protected weight, stored paint remains the same
p=c['adaptive']
for k,v in p['secondary'].items():
    if v.get('detail_group')=='FACE':
        eye_before+=float(np.sum(c['weights'][k]))
        eye_after+=float(np.sum(p['weights'][k]))
        assert np.all(p['weights'][k]<=c['weights'][k]+1e-7)
for g,w in raw.items():np.testing.assert_array_equal(ck.weight_array(b,g),w)
# Reversible mode changes in neutral pose
_,again,_=ck.detail_plans(ctx,b)
assert not again
assert bpy.ops.ck.detail_link(mode='LEGACY')=={'FINISHED'}
np.testing.assert_allclose(ck.evaluate(b,ctx,True,False),base,atol=1e-7)
print('ADAPTIVE_RESULT',json.dumps(dict(vertices=len(base),generated=len(details),main=n,residual=residual_count,main_error=max_primary_error,cache_reuses=cache_reuses,opposite=max_other,seam=max_seam,contour_weight_before=eye_before,contour_weight_after=eye_after)),flush=True)
character_kit.unregister()
print('ADAPTIVE_ENGINE_PASS',flush=True)
