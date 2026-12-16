"""Full add-on regional-volume integration smoke (run with Blender, not plain Python)."""
import bpy, pathlib, sys, numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.hide_source=False;s.smooth=0;s.blend_mode='DIRECT'
bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=24)
source=ctx.object;original=ck.basis(source).copy()
assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body
ck.activate(ctx,b)
for v in b.data.vertices:v.select=bool(v.co.x>.15 and v.co.z>.05 and v.co.z<.8)
s.volume_region='CHEST_VOLUME';s.volume_side='POS';s.volume_pair=True;s.volume_independent=True;s.volume_feather=1.;s.volume_midline=1.;s.volume_pivot_y=.5
assert bpy.ops.ck.volume_patch()=={'FINISHED'};d=ck.meta(b);assert len(d['controls'])==2
pos=next(cid for cid,info in d['controls'].items() if info['volume_side']==1);neg=d['controls'][pos]['pair'];assert d['controls'][neg]['volume_side']==-1
assert not s.mirror_move and not s.mirror_paint
ck.select_control(ctx,b,pos);h=ck.objects_for(b,ck.CID)[pos];h.scale=(1.05,1.1,1.03);h.location.y+=.02
result=ck.evaluate(b,ctx,True,True);a=ck.basis(b);np.testing.assert_array_equal(result[a[:,0]<=0],a[a[:,0]<=0]);assert np.max(np.abs(result-a))>1e-4
np.testing.assert_array_equal(ck.basis(source),original)
# Capture the volume deformation as a normal shape key.
s.shape_name='VolumeSmoke';s.shape_reset=True;s.shape_delta=False
assert bpy.ops.ck.capture_shape()=={'FINISHED'}
k=b.data.shape_keys.key_blocks['VolumeSmoke'];k.value=1;ck.evaluate(b,ctx,True,False)
np.testing.assert_allclose(ck.get_cache(b)['visible'],result,atol=1e-6)
character_kit.unregister();print('CHARACTER KIT VOLUME INTEGRATION PASS')
