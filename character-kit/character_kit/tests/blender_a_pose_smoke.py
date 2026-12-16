"""Actual Blender synthetic A-pose wizard and landmark fallback regression."""
import bpy,sys,pathlib,numpy as np
from mathutils import Matrix,Vector
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.wizard_auto_focus=False;s.mirror_move=False
def fixture(angle):
    for o in list(bpy.data.objects):bpy.data.objects.remove(o,do_unlink=True)
    ck.invalidate();s.body=None;s.control_group='';s.control_filter='ALL';s.section='SETUP'
    a=[];faces=[];ang=np.radians(angle);rings=85;segments=16
    for side in (-1,1):
        off=len(a)
        for i,t in enumerate(np.linspace(0,.63,rings)):
            for j,u in enumerate(np.linspace(0,2*np.pi,segments,endpoint=False)):
                z=.027*np.sin(u)
                a.append((side*(.145+t*np.cos(ang)+z*np.sin(ang)),.027*np.cos(u),1.40-t*np.sin(ang)+z*np.cos(ang)))
                if i:
                    k=off+i*segments+j;kk=off+i*segments+(j+1)%segments
                    faces.append((k-segments,kk-segments,kk,k))
    # Make body-height reference vertices, separate from arms.
    a.extend([(0.,0.,0.),(0.,0.,1.75)])
    mesh=bpy.data.meshes.new('A-pose fixture');mesh.from_pydata(a,[],faces);mesh.update()
    ob=bpy.data.objects.new('A-pose fixture',mesh);ctx.scene.collection.objects.link(ob);ck.activate(ctx,ob)
    assert bpy.ops.ck.register_model()=={'FINISHED'}
    return s.body,ang
def check(b):
    c=ck.get_cache(b);a=c['base'];d=c['d'];assert len(d['controls'])==8
    for cid,info in d['controls'].items():
        if ck.region_of(info)!='ELBOW':continue
        side=1 if info['rest'][0][3]>0 else -1
        distal=np.arange(2*85*16-10*16,2*85*16) if side>0 else np.arange(85*16-10*16,85*16)
        assert c['weights'][cid][distal].min()>.999
        rest=Matrix(info['rest']);m=rest.copy();move=Vector((side*.06,0,.025));m.translation+=move
        ck.set_local(c['handles'][cid],b,m);r=ck.evaluate(b,ctx,True,False);assert r is not None
        np.testing.assert_allclose((r-a)[distal],np.broadcast_to(move,(len(distal),3)),atol=2e-6)
        assert np.max(np.abs((r-a)[side*a[:,0]<0]))<1e-9
        ck.set_local(c['handles'][cid],b,rest);ck.evaluate(b,ctx,True,False)
    assert np.max(np.abs(ck.evaluate(b,ctx,True,False)-a))<1e-6
b,ang=fixture(50);s.wizard_profile='BODY';s.wizard_head_only=False;s.adaptive_weights=True;s.arm_support_enabled=True
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
while s.wizard_index>=0:
    step=ck.wizard_step(s)
    assert bpy.ops.ck.wizard_next(skip=step[0] not in ck.arm_support.REGIONS)=={'FINISHED'}
check(b)
c=ck.get_cache(b);before={k:np.array(v['rest']) for k,v in c['d']['controls'].items()}
assert bpy.ops.ck.repair_arm_weights('EXEC_DEFAULT',keep_pivots=True)=={'FINISHED'}
for k,v in ck.meta(b)['controls'].items():np.testing.assert_array_equal(v['rest'],before[k])
check(b)
# The oblique detector introduced in 0.4.1 may recognize this steeper
# synthetic pose. Verify automatic response if recognized; independently
# force the detection-failure path to exercise user-landmark recovery.
b,ang=fixture(70);s.arm_support_enabled=True;s.wizard_profile='BODY';s.wizard_head_only=False
if ck.arm_support.detect(ck.basis(b),0,1) is not None:
    assert bpy.ops.ck.wizard_start()=={'FINISHED'}
    while s.wizard_index>=0:
        step=ck.wizard_step(s)
        assert bpy.ops.ck.wizard_next(skip=step[0] not in ck.arm_support.REGIONS)=={'FINISHED'}
    check(b)
b,ang=fixture(70);s.arm_support_enabled=False;s.make_pair=True;s.guided=False
original_detect=ck.arm_support.detect
ck.arm_support.detect=lambda *args:None
try:
    for region,t in zip(('SHOULDER','ELBOW','WRIST','HAND'),(0.,.25,.44,.55)):
        s.region=region;s.kind=ck.wizard.SPECS[region][7];s.radius=6.;s.hardness=.15
        c=ck.get_cache(b);point=np.array([.145+t*np.cos(ang),0.,1.4-t*np.sin(ang)])
        ck.register_point(ctx,b,point,[int(np.argmin(np.linalg.norm(c['base']-point,axis=1)))],geometry=c,defer=True)
    s.arm_support_enabled=True
    assert ck.arm_profile(ck.get_cache(b),0,1).get('anchors')
    assert bpy.ops.ck.repair_arm_weights('EXEC_DEFAULT',keep_pivots=True)=={'FINISHED'}
    check(b)
finally:
    ck.arm_support.detect=original_detect
character_kit.unregister()
print('A_POSE_WIZARD_AND_LANDMARK_REPAIR_PASS')
