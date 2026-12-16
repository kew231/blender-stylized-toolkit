import bpy,numpy as np,sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.wizard_auto_focus=False
source=bpy.data.objects.get('Face')
if source is None:
    bpy.ops.mesh.primitive_uv_sphere_add();source=ctx.object;source.shape_key_add(name='Basis');k=source.shape_key_add(name='Smile');k.data[0].co.z+=.01
ck.activate(ctx,source)
assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body
coords={k.name:ck.key_coords(k) for k in b.data.shape_keys.key_blocks if k.name not in {ck.KEY,ck.REF_KEY}}
materials=[m.name if m else '' for m in b.data.materials];uv=[u.name for u in b.data.uv_layers]
assert bpy.ops.ck.clean_copy()=={'FINISHED'}
n=ctx.object;assert n!=b and ck.META not in n and n.data.shape_keys is not b.data.shape_keys
assert list(n.data.shape_keys.key_blocks.keys())==list(coords)
for k in n.data.shape_keys.key_blocks:np.testing.assert_array_equal(ck.key_coords(k),coords[k.name])
assert [m.name if m else '' for m in n.data.materials]==materials
assert [u.name for u in n.data.uv_layers]==uv
assert ck.KEY in b.data.shape_keys.key_blocks
print('CLEAN_COPY_ORDINARY_KEYS_PASS',len(coords),len(materials),len(uv))
character_kit.unregister()
