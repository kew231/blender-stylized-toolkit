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
_,plans,stats=ck.detail_plans(ctx,b)
assert plans
assert bpy.ops.ck.generate_detail('EXEC_DEFAULT')=={'FINISHED'}
d=ck.meta(b);details={i:v for i,v in d['controls'].items() if v.get('detail_key')}
assert details
h=ck.objects_for(b,ck.CID);c=ck.get_cache(b)
scale=ck.auto_detail.face_scale({(v.get('region'),int(np.sign(np.asarray(v['rest'])[0,3]-plane))):(i,np.asarray(v['rest'])[:3,3]) for i,v in orig.items()},diag)
primary=[i for i,v in orig.items() if v.get('region') in {'CHIN','JAW','CHEEK','MOUTH','ORBIT','BROW'}]
rows=[]; maxerror=0.;moved=set();max_follow=0.; max_seam=0.; max_leak=0.
for i in primary:
    v=orig[i];side=int(v.get('weight_side',0))
    for axis in (0,1,2):
        h[i].location[axis]+=scale*.008
        r=ck.evaluate(b,ctx,True,False).copy();c=ck.get_cache(b)
        field=c.get('detail_samples',{})
        assert field
        for k,ix in field.items():
            expect=r[ix]-base[ix]
            got=np.asarray(h[k].delta_location)
            err=float(np.max(np.abs(got-expect)))
            maxerror=max(maxerror,err);max_follow=max(max_follow,float(np.linalg.norm(got)))
            if np.linalg.norm(got)>1e-7:moved.add(k)
            assert err<2e-7,(k,err)
            np.testing.assert_allclose(ck.arr(ck.local_matrix(h[k],b)),np.array(details[k]['rest']),rtol=0,atol=1e-7)
        # independent movement of one detail while main stays moved:
        related=[k for k in field if i in details[k].get('detail_anchors',[]) and np.linalg.norm(h[k].delta_location)>1e-8]
        if related:
            k=related[0];before=np.array(h[k].delta_location);h[k].location[axis]+=scale*.004
            out=ck.evaluate(b,ctx,True,False).copy()
            assert np.max(np.abs(out-r))>1e-8
            np.testing.assert_allclose(np.asarray(h[k].delta_location),before,rtol=0,atol=2e-7)
            # toggle through metadata to compare identical raw control transforms.
            dm=ck.meta(b);dm['detail_follow']=False;ck.put(b,dm)
            off=ck.evaluate(b,ctx,True,False)
            np.testing.assert_allclose(out,off,rtol=0,atol=1e-8)
            dm['detail_follow']=True;ck.put(b,dm)
            ck.evaluate(b,ctx,True,False)
        rows.append((i,axis,len(related)))
        reset()
        assert all(np.max(np.abs(np.asarray(o.delta_location)))<1e-8 for k,o in h.items() if k in details)
assert moved
# Display-only filters: primary points stay accessible, unrelated details hide.
s.control_filter='ALL';s.control_search='';s.show_only_selected=False
s.detail_display='PRIMARY';ck.apply_visibility(ctx,b)
assert all(h[k].hide_get() for k in details)
assert all(not h[k].hide_get() for k in orig)
s.detail_display='LINKED'
anchor=next(i for i in orig if any(i in v.get('detail_anchors',[]) for v in details.values()))
assert bpy.ops.ck.select_control(control=anchor)=={'FINISHED'}
assert all(h[k].hide_get() == (anchor not in v.get('detail_anchors',[])) for k,v in details.items())
s.detail_display='ALL';ck.apply_visibility(ctx,b)
assert all(not h[k].hide_get() for k in details)
# Mirrored main and detail movement: passive tracking must not count as input.
paired=next(i for i in primary if orig[i].get('pair') and any(i in v.get('detail_anchors',[]) and v.get('pair') for v in details.values()))
s.mirror_move=True
ck.select_control(ctx,b,paired);h[paired].location.x+=scale*.005
ck.evaluate(b,ctx,True,True)
pair=orig[paired]['pair'];np.testing.assert_allclose(h[paired].location.x-np.asarray(orig[paired]['rest'])[0,3],-(h[pair].location.x-np.asarray(orig[pair]['rest'])[0,3]),rtol=0,atol=2e-7)
for k,v in details.items():np.testing.assert_allclose(ck.arr(ck.local_matrix(h[k],b)),np.asarray(v['rest']),rtol=0,atol=1e-7)
linked=next(k for k,v in details.items() if paired in v.get('detail_anchors',[]) and v.get('pair'))
ck.select_control(ctx,b,linked);h[linked].location.z+=scale*.004
ck.evaluate(b,ctx,True,True)
other=details[linked]['pair']
np.testing.assert_allclose(h[linked].location.z-np.asarray(details[linked]['rest'])[2,3],h[other].location.z-np.asarray(details[other]['rest'])[2,3],rtol=0,atol=2e-7)
reset();s.mirror_move=False
# A bounded main-support expansion should extend the movement field without
# rewriting stored paint. Examine each main move with and without expansion.
before_fields={};before_peak={}
edges=np.asarray(c['edges'],int);length=np.linalg.norm(base[edges[:,1]]-base[edges[:,0]],axis=1);ok=length>scale*1e-6
edges=edges[ok];length=length[ok]
def peak(r):
    return float(np.max(np.abs(np.linalg.norm(r[edges[:,1]]-r[edges[:,0]],axis=1)/length-1)))
for i in primary:
    h[i].location.z+=scale*.008
    r=ck.evaluate(b,ctx,True,False);before_fields[i]=r.copy();before_peak[i]=peak(r);reset()
s.detail_support=.45
assert bpy.ops.ck.detail_link(mode='SUPPORT')=={'FINISHED'}
c=ck.get_cache(b)
expanded=sum(int(np.count_nonzero(c['weights'][i]>raw[v['group']]+1e-6)) for i,v in orig.items())
assert expanded>0
changes=0;peaks=[];main_improved=0
for i in primary:
    h[i].location.z+=scale*.008
    r=ck.evaluate(b,ctx,True,False)
    if np.max(np.abs(r-before_fields[i]))>1e-8:changes+=1
    # check seam displacement and other-side movement of lateral controls.
    disp=r-base
    max_seam=max(max_seam,max((float(np.max(np.linalg.norm(disp[g]-disp[g[0]],axis=1))) for g in ck.weight_seams(c)),default=0.))
    side=int(orig[i].get('weight_side',0))
    if side:
        mask=side*(base[:,0]-plane)<=0
        max_leak=max(max_leak,float(np.max(np.linalg.norm(disp[mask],axis=1),initial=0.)))
    peaks.append((before_peak[i],peak(r)));reset()
assert changes>0
assert bpy.ops.ck.detail_link(mode='CLEAR')=={'FINISHED'}
for g,w in raw.items():np.testing.assert_array_equal(ck.weight_array(b,g),w)
# Inject exact redundant bilateral auto controls plus a manually edited
# duplicate: exercise actual prune, not just the classifier.
d=ck.meta(b);h=ck.objects_for(b,ck.CID)
target=next((k for k,v in details.items() if v.get('pair')),None)
assert target
targets=[target,details[target]['pair']]
newids=[]
for k in targets:
    v=d['controls'][k];point=np.asarray(v['rest'])[:3,3]
    j=ck.new_control(b,d,'Test duplicate',point,ck.weight_array(b,v['group']),kind='SURFACE',diag=diag)
    vnew=d['controls'][j];group=vnew['group']
    vnew.update(v);vnew['group']=group;vnew['label']='Test duplicate';vnew['detail_key']='testdup:'+k
    vnew['pair']=None;newids.append(j)
d['controls'][newids[0]]['pair']=newids[1];d['controls'][newids[1]]['pair']=newids[0]
v=d['controls'][target];j=ck.new_control(b,d,'Manual preserve',np.asarray(v['rest'])[:3,3],ck.weight_array(b,v['group']),kind='SURFACE',diag=diag)
group=d['controls'][j]['group'];d['controls'][j].update(v);d['controls'][j].update(group=group,label='Manual preserve',detail_key='manual-test',pair=None,weight_source='MANUAL')
ck.put(b,d);ck.evaluate(b,ctx,True,False)
before_ids=set(ck.meta(b)['controls'])
assert bpy.ops.ck.prune_detail()=={'FINISHED'}
assert set(ck.meta(b)['controls'])==before_ids
assert bpy.ops.ck.prune_detail('EXEC_DEFAULT',apply=True)=={'FINISHED'}
after=ck.meta(b)['controls']
assert j in after and set(orig)<=set(after)
# If a duplicate is interchangeable with a preserved manually painted mask,
# either automatic pair can be retained; both duplicate pairs cannot remain.
assert not (set(newids)<=set(after) and set(targets)<=set(after))
assert len(after)<len(before_ids)
assert np.max(np.abs(ck.key_coords(b.data.shape_keys.key_blocks[ck.KEY])-base))<1e-7
print('DETAIL_LINK_RESULT',json.dumps(dict(vertices=len(base),full=full,generated=len(details),new_redundant=stats.get('redundant',0),main_moves=len(rows),independent_moves=sum(x[2]>0 for x in rows),followed=len(moved),follow_error=maxerror,max_follow=max_follow,expanded=expanded,changed_main=changes,seam=max_seam,opposite=max_leak,peak_before=max(x[0] for x in peaks),peak_after=max(x[1] for x in peaks),removed=len(before_ids)-len(after))),flush=True)
character_kit.unregister()
print('DETAIL_LINK_PASS',flush=True)
