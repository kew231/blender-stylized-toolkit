"""Full 20-step guided registration on supplied public VRoid face model."""
import bpy,numpy as np,sys,pathlib,json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.wizard_auto_focus=False
source=bpy.data.objects.get('Face')
if source is None:raise RuntimeError('Compatible Face mesh required')
ck.activate(ctx,source);original=ck.basis(source).copy()
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_head_only=True;s.wizard_profile='FACE'
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
registered=[]
for _ in range(20):
    region=s.region
    assert bpy.ops.ck.wizard_next()=={'FINISHED'}
    registered.append(region)
assert s.wizard_index==-1 and len(registered)==20
d=ck.meta(b);assert len(d['controls'])==31
a=ck.basis(b);support=[]
for cid,v in d['controls'].items():
    w=ck.weight_array(b,v['group']);assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1 and np.count_nonzero(w)>0
    side=v.get('weight_side',0)
    if side:assert np.all(w[side*(a[:,0]-d['plane'])<=0]==0)
    support.append(int(np.count_nonzero(w)))
assert bpy.ops.ck.rebuild_weights('EXEC_DEFAULT')=={'FINISHED'}
s.mirror_move=False
d=ck.meta(b);h=ck.objects_for(b,ck.CID);results=[]
for region in ('CHIN','JAW','CHEEK','NOSE','MOUTH','EYE_OUT'):
    cid=next(i for i,v in d['controls'].items() if v['region']==region)
    ck.select_control(ctx,b,cid);h[cid].location.z+=ck.get_cache(b)['diag']*.0015
    out=ck.evaluate(b,ctx,True,False)
    assert np.isfinite(out).all()
    q=ck.face.severe_quality(a,out,ck.get_cache(b)['edges'],ck.get_cache(b)['triangles'])
    assert not sum(q.values())
    results.append({'region':region,'affected':int(np.count_nonzero(np.linalg.norm(out-a,axis=1)>1e-7))})
    assert bpy.ops.ck.reset('EXEC_DEFAULT',all=True)=={'FINISHED'}
np.testing.assert_array_equal(ck.basis(source),original)
print('FULL_FACE_023_PASS',json.dumps({'steps':len(registered),'controls':len(d['controls']),'min_affected_weights':min(support),'max_affected_weights':max(support),'deformations':results}))
character_kit.unregister()
