"""Actual Blender migration test on an old v0.2.4 comparison master.
Requires a saved neutral v0.2.4 fixture with all eight arm controls, one
explicitly marked MANUAL. It is not a test to run on a production project.
blender -b old_comparison_master.blend --python-exit-code 1 --python
 tests/blender_arm_repair_smoke.py -- /path/to/extracted/parent
"""
import bpy, sys, pathlib, numpy as np, json
from mathutils import Matrix, Vector
sys.path.insert(0,sys.argv[sys.argv.index('--')+1])
import character_kit
from character_kit import addon as ck
character_kit.register()
ctx=bpy.context;s=ctx.scene.ck;s.live=False
b=next(o for o in ctx.scene.objects if ck.META in o)
ck.activate(ctx,b);s.body=b
c=ck.get_cache(b);d=c['d'];a=c['base'].copy()
manual={i:(ck.weight_array(b,v['group']).copy(),np.array(v['rest'])) for i,v in d['controls'].items() if v.get('weight_source')=='MANUAL'}
assert manual
assert bpy.ops.ck.repair_arm_weights('EXEC_DEFAULT')=={'FINISHED'}
c=ck.get_cache(b);d=c['d'];assert np.array_equal(c['base'],a)
for i,(w,rest) in manual.items():
    assert np.array_equal(ck.weight_array(b,d['controls'][i]['group']),w)
    assert np.array_equal(np.asarray(d['controls'][i]['rest']),rest)
count=0
for i,v in d['controls'].items():
    if ck.region_of(v) not in ck.arm_support.REGIONS or v.get('weight_source')!='AUTO':continue
    p=np.asarray(v['rest'])[:3,3];side=1 if p[0]>d['plane'] else -1
    profile=ck.arm_profile(c,d['plane'],side);assert profile is not None
    expected=ck.arm_support.pivot(profile,ck.region_of(v));assert np.allclose(p,expected)
    x=side*(a[:,0]-d['plane']);span=profile['tip']-profile['root']
    distal=x>=side*(expected[0]-d['plane'])+span*(.05 if ck.region_of(v)=='HAND' else .20)
    assert distal.any() and np.min(c['weights'][i][distal])>.99
    rest=Matrix(v['rest']);mat=rest.copy();mat.translation.x+=side*span*.1
    ck.set_local(c['handles'][i],b,mat)
    r=ck.evaluate(b,ctx,True,False)
    assert np.max(np.abs((r-a)[distal,0]-side*span*.1))<1e-5
    ck.set_local(c['handles'][i],b,rest);ck.evaluate(b,ctx,True,False);count+=1
assert count==7
assert np.max(np.abs(ck.evaluate(b,ctx,True,False)-a))<1e-6
assert bpy.ops.ck.rebuild_weights('EXEC_DEFAULT')=={'FINISHED'}
c=ck.get_cache(b);d=c['d']
for i,(w,rest) in manual.items():assert np.array_equal(ck.weight_array(b,d['controls'][i]['group']),w)
print('V024_TO_V025_ARM_REPAIR_PASS',count,'manual',len(manual))
character_kit.unregister()
