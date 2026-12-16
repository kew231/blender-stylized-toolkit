import bpy,sys,pathlib,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.wizard_auto_focus=False
masters=[]
for i in range(4):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16)
    assert bpy.ops.ck.register_model()=={'FINISHED'}
    b=s.body;masters.append(b);c=ck.get_cache(b);ck.weight_seams(c)
    ref=c['geometry_ref'];ck.invalidate(b);c=ck.get_cache(b)
    assert c['geometry_ref'] is ref
    ck.weight_seams(c);assert c['seam_pairs'] is ref['seam_pairs']
    assert len(ck.CACHE)<=2 and len(ck.GEOMETRY_CACHE)<=2
b=masters[-1];ck.activate(ctx,b);s.body=b
s.wizard_head_only=True;s.wizard_profile='QUICK_FACE'
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
assert bpy.ops.ck.wizard_next()=={'FINISHED'}
assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
c=ck.get_cache(b);d=c['d'];cid=next(iter(d['controls']));h=c['handles'][cid]
h.location.z+=.005;result=ck.evaluate(b,ctx,True,False).copy()
s.live=True
assert bpy.ops.ck.release_cache()=={'FINISHED'}
assert not s.live and not ck.CACHE and not ck.GEOMETRY_CACHE and not ck.WIZ_GEOM
np.testing.assert_array_equal(ck.evaluate(b,ctx,True,False),result)
# A same-count basis edit must never be accepted by cached geometry.
c=ck.get_cache(b);basis_key=b.data.shape_keys.reference_key
basis_key.data[0].co.x+=.01;ck.invalidate(b)
try:ck.get_cache(b)
except ValueError as exc:assert 'Basis' in str(exc)
else:raise AssertionError('modified Basis accepted')
# A large master may retain only one geometry/evaluation entry.
bpy.ops.mesh.primitive_grid_add(x_subdivisions=225,y_subdivisions=225,size=2)
assert len(ctx.object.data.vertices)>=50000
assert bpy.ops.ck.register_model()=={'FINISHED'}
large=s.body;lc=ck.get_cache(large)
assert len(ck.CACHE)==1 and len(ck.GEOMETRY_CACHE)==1
assert ck.get_cache(large) is lc
ck.invalidate(large);assert ck.get_cache(large)['geometry_ref'] is lc['geometry_ref']
# Switching back to a small master must not keep the huge cache as a second entry.
small=masters[0];ck.get_cache(small)
assert len(ck.CACHE)==1 and len(ck.GEOMETRY_CACHE)==1
assert large.as_pointer() not in ck.CACHE
character_kit.unregister()
print('PERFORMANCE CACHE LIFECYCLE PASS')
