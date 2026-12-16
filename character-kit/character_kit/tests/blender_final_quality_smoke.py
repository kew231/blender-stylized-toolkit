import bpy,sys,pathlib,numpy as np,math
from mathutils import Matrix,Vector
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.hide_source=False;s.guided=False;s.mirror_move=False
# Native annular lid fixture with actual eye part and disjoint socket anchors.
angles=np.linspace(0,2*np.pi,24,endpoint=False)
a=np.array([(r*np.cos(t),-.02,r*np.sin(t)) for r in (.10,.12,.15,.18) for t in angles])
faces=[(i*24+j,i*24+(j+1)%24,(i+1)*24+(j+1)%24,(i+1)*24+j) for i in range(3) for j in range(24)]
me=bpy.data.meshes.new('lid');me.from_pydata(a.tolist(),[],faces);me.update()
ob=bpy.data.objects.new('lid',me);ctx.scene.collection.objects.link(ob);ck.activate(ctx,ob)
assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body
bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16,radius=.1);source=ctx.object
pid=ck.add_part(ctx,b,source,list(range(72,96,2)),'globe','EYE_SCALE')
for v in b.data.vertices:v.select=v.index<24
assert bpy.ops.ck.eye_rim('EXEC_DEFAULT',surface=True)=={'FINISHED'}
c=ck.get_cache(b);a=c['base'];raw=a.copy();raw[:24,[0,2]]*=.92
out,notes=ck.correct_eye_rims(c,raw)
used,before,after=c['rim_metrics'][pid]
assert used and after<before*.75,(before,after,notes)
np.testing.assert_array_equal(out[72:],raw[72:])
np.testing.assert_array_equal(ck.correct_eye_rims(c,a)[0],a)
# Both actual socket transforms remain identical after the correction.
np.testing.assert_allclose(ck.socket_pose(c,raw,c['d']['parts'][pid]),ck.socket_pose(c,out,c['d']['parts'][pid]),atol=1e-10)
assert not ck.overlap_query(c)(out)
print('CK_NATIVE_RIM_CORRECTION_PASS',before,after,flush=True)
# Cache must return independent sets and distinguish changed geometry.
q=ck.overlap_query(c);first=q(raw);first.add((999,1000));assert (999,1000) not in q(raw)
assert q(out)==q(out.copy())==ck.overlap_query(c,True)(out)
print('CK_NATIVE_BVH_CACHE_PASS',flush=True)
character_kit.unregister()
