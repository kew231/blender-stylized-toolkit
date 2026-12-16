import bpy,sys,pathlib,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.hide_source=False;s.guided=False;s.mirror_move=False
bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=24,radius=1)
assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body
s.region='JAW';s.kind='SURFACE';s.make_pair=True;s.radius=15
c=ck.get_cache(b);p=np.array([.6,-.6,-.35]);seed=int(np.argmin(np.linalg.norm(c['base']-p,axis=1)));ck.register_point(ctx,b,p,[seed])
c=ck.get_cache(b);a=c['base'].copy();weights={k:v.copy() for k,v in c['weights'].items()}
assert bpy.ops.ck.quick_shape('EXEC_DEFAULT',action='JAW_WIDTH',value=3)=={'FINISHED'}
r=ck.get_cache(b)['result'].copy();assert np.max(np.abs(r-a))>1e-6
assert bpy.ops.ck.quick_shape('EXEC_DEFAULT',action='JAW_WIDTH',value=3)=={'FINISHED'}
np.testing.assert_allclose(ck.get_cache(b)['result'],r,atol=1e-7)
assert bpy.ops.ck.quick_shape('EXEC_DEFAULT',action='JAW_WIDTH',value=0)=={'FINISHED'}
np.testing.assert_allclose(ck.get_cache(b)['result'],a,atol=1e-7)
for k,v in weights.items():np.testing.assert_array_equal(ck.get_cache(b)['weights'][k],v)
character_kit.unregister();print('CK_QUICK_NUMERIC_SMOKE_PASS')
