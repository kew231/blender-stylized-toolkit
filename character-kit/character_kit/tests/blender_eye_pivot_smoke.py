"""Eye center confirmation must preserve the placed pivot, even when surface snapping is on."""
import pathlib,sys,bpy,numpy as np
from mathutils import Vector, Matrix
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register()
ctx=bpy.context;s=ctx.scene.ck
s.live=False;s.hide_source=False;s.wizard_auto_focus=False
source=bpy.data.objects.get('Face')
synthetic=source is None
if synthetic:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=32)
    source=ctx.object
    source.matrix_world=Matrix.Translation(Vector((2.,-1.,3.))) @ Matrix.Rotation(.4,4,'Z')
original=ck.basis(source).copy()
for pair,sign in ((True,1),(False,-1)):
    ck.activate(ctx,source)
    assert bpy.ops.ck.register_model()=={'FINISHED'}
    b=s.body;s.wizard_profile='QUICK_FACE';s.wizard_head_only=True;s.wizard_snap=True
    assert bpy.ops.ck.wizard_start()=={'FINISHED'}
    while s.region!='ORBIT':
        assert bpy.ops.ck.wizard_next(skip=True)=={'FINISHED'}
    s.make_pair=pair
    g=ck.wizard_geometry(b);plane=ck.meta(b)['plane']
    if synthetic:p=np.array([plane+sign*.36,-.40,.55])
    else:
        p=np.array(ck.local_matrix(s.wizard_marker,b).translation)
        p[0]=plane+sign*abs(p[0]-plane)
        p[1]+=.002*g['diag'];p[2]-=.003*g['diag']
    ck.set_local(s.wizard_marker,b,Matrix.Translation(Vector(p)))
    before=np.array(ck.local_matrix(s.wizard_marker,b).translation)
    assert bpy.ops.ck.wizard_next()=={'FINISHED'}
    d=ck.meta(b);h=ck.objects_for(b,ck.CID)
    ids=[k for k,v in d['controls'].items() if v['region']=='ORBIT']
    assert len(ids)==(2 if pair else 1)
    primary=next(k for k in ids if sign*(d['controls'][k]['rest'][0][3]-plane)>0)
    for k in ids:
        expected=before.copy()
        if k!=primary:expected[0]=2*plane-before[0]
        np.testing.assert_allclose(np.array(d['controls'][k]['rest'])[:3,3],expected,rtol=0,atol=1e-7)
        np.testing.assert_allclose(np.array(ck.local_matrix(h[k],b).translation),expected,rtol=0,atol=1e-7)
        assert np.max(ck.weight_array(b,d['controls'][k]['group']))>0
    assert s.region!='ORBIT'
    assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
    np.testing.assert_array_equal(ck.basis(b),original)
    np.testing.assert_allclose(ck.key_coords(b.data.shape_keys.key_blocks[ck.KEY]),original,rtol=0,atol=1e-7)
    np.testing.assert_array_equal(ck.basis(source),original)
    print('EYE_CENTER_POSITION_PASS',len(original),'pair',pair,'error',float(np.max(np.abs(np.array(d['controls'][primary]['rest'])[:3,3]-before))),flush=True)
character_kit.unregister()
print('CHARACTER KIT EYE PIVOT SMOKE: PASS')
