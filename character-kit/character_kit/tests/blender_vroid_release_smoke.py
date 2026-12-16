"""Full add-on integration on a public VRoid comparison .blend file."""
import bpy, numpy as np, pathlib, sys, tempfile, json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register()
ctx=bpy.context;s=ctx.scene.ck
s.live=False;s.hide_source=False;s.wizard_auto_focus=False
source=bpy.data.objects.get('Face');assert source and source.type=='MESH'
body=bpy.data.objects.get('Body');assert body and body.type=='MESH'
report={}
ck.activate(ctx,source);original=ck.basis(source).copy();original_keys=len(source.data.shape_keys.key_blocks)
s.wizard_head_only=True;s.wizard_profile='QUICK_FACE';s.blend_mode='DIRECT'
assert bpy.ops.ck.register_model()=={'FINISHED'};face=s.body
assert len(face.data.shape_keys.key_blocks)==original_keys+1
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
assert s.region=='CHIN';assert bpy.ops.ck.wizard_next()=={'FINISHED'}
assert s.region=='JAW'
try:
    pair_registered=(bpy.ops.ck.wizard_next()=={'FINISHED'})
except RuntimeError as exc:
    print('BILATERAL_AUTO_REJECT',str(exc),flush=True);pair_registered=False
if not pair_registered:
    s.make_pair=False;assert bpy.ops.ck.wizard_next()=={'FINISHED'}
assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
d=ck.meta(face);central=[(cid,info) for cid,info in d['controls'].items() if info['region']=='CHIN'];assert len(central)==1 and central[0][1]['pair'] is None
s.section='MORPH';s.control_filter='FACE';s.control_search=''
cid=central[0][0];ck.select_control(ctx,face,cid);h=ck.objects_for(face,ck.CID)[cid]
h.location.z-=ck.get_cache(face)['diag']*.006
result=ck.evaluate(face,ctx,True,False);assert result is not None and np.isfinite(result).all() and np.max(np.abs(result-original))>1e-7
s.shape_name='ReleaseUserExpression';s.shape_reset=True;s.shape_delta=False
assert bpy.ops.ck.capture_shape()=={'FINISHED'};assert face.data.shape_keys.key_blocks.get(s.shape_name)
np.testing.assert_array_equal(ck.basis(source),original);assert len(source.data.shape_keys.key_blocks)==original_keys
report['face']={'vertices':len(original),'original_keys':original_keys-1,'controls':len(d['controls']),'bilateral_auto_registered':pair_registered,'shape_capture':True}
ck.activate(ctx,body);b0=ck.basis(body).copy();s.wizard_head_only=False;s.blend_mode='DIRECT'
assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body
world=np.array([tuple(b.matrix_world @ v.co) for v in b.data.vertices]);z=(world[:,2]-world[:,2].min())/np.ptp(world[:,2]);x=world[:,0]
ids=np.flatnonzero((z>.67)&(z<.84)&(x>np.median(x))&(b0[:,0]>0))
assert len(ids)>10
for v in b.data.vertices:v.select=v.index in ids
s.volume_region='CHEST_VOLUME';s.volume_side='POS';s.volume_pair=False
assert bpy.ops.ck.volume_patch()=={'FINISHED'}
d=ck.meta(b);cid=next(iter(d['controls']));h=ck.objects_for(b,ck.CID)[cid];ck.select_control(ctx,b,cid)
h.scale.y*=1.04;result=ck.evaluate(b,ctx,True,False);assert result is not None and np.isfinite(result).all()
np.testing.assert_array_equal(result[b0[:,0]<=d['plane']],b0[b0[:,0]<=d['plane']])
np.testing.assert_array_equal(ck.basis(body),b0)
report['body']={'vertices':len(b0),'affected':int(np.sum(np.linalg.norm(result-b0,axis=1)>1e-9)),'opposite_drift':0.0}
with tempfile.TemporaryDirectory() as td:
    s.library=td;s.kit_name='VRoidRelease';folder=ck.write_kit(ctx,b,'Masters')
    assert bpy.ops.ck.load_kit(filepath=str(folder/'kit.blend'),reset=True)=={'FINISHED'}
    assert len(ck.meta(s.body)['controls'])==1
report['save_load']=True
print('VROID_RELEASE_REPORT '+json.dumps(report),flush=True)
character_kit.unregister()
print('VROID_RELEASE_FULL_PASS',flush=True)
