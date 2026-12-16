import bpy,sys,numpy as np,json,pathlib,time
from mathutils import Matrix,Vector
root,file,output=sys.argv[sys.argv.index('--')+1:]
sys.path.insert(0,root)
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck
s.live=False;s.wizard_auto_focus=False;s.hide_source=False
f=np.load(file,allow_pickle=True);a=f['base'];faces=f['faces']
mesh=bpy.data.meshes.new('Fixture');mesh.from_pydata(a.tolist(),[],[tuple(x) for x in faces]);mesh.update()
source=bpy.data.objects.new('Fixture',mesh);ctx.scene.collection.objects.link(source);ck.activate(ctx,source)
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_head_only=False;s.wizard_profile='FULL'
assert bpy.ops.ck.center_plane('EXEC_DEFAULT',automatic=True)=={'FINISHED'}
original_detect=ck.arm_support.detect
ck.arm_support.detect=ck.arm_support._detect_slices
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
while s.wizard_index>=0:
    try:r=bpy.ops.ck.wizard_next()
    except RuntimeError as exc:
        if not s.make_pair:raise
        s.make_pair=False;r=bpy.ops.ck.wizard_next()
    assert r=={'FINISHED'}
ck.arm_support.detect=original_detect
ck.invalidate(b)
before=ck.meta(b)
assert sum(v.get('weight_method')=='LOCAL' for v in before['controls'].values() if v.get('region') in ck.arm_support.REGIONS)==8
saved=ck.weight_arrays(b,[v['group'] for v in before['controls'].values() if v.get('region') not in ck.arm_support.REGIONS])
assert bpy.ops.ck.repair_arm_weights('EXEC_DEFAULT',keep_pivots=False)=={'FINISHED'}
after=ck.meta(b)
assert sum(v.get('weight_method')=='ARM_CHAIN' for v in after['controls'].values() if v.get('region') in ck.arm_support.REGIONS)==8
for k,v in saved.items():np.testing.assert_array_equal(ck.weight_array(b,k),v)
s.mirror_move=False
assert bpy.ops.ck.detail_link('EXEC_DEFAULT',mode='ADAPTIVE')=={'FINISHED'}
s.detail_scope='ALL';s.detail_density='HIGH'
assert bpy.ops.ck.generate_detail('EXEC_DEFAULT')=={'FINISHED'}
c=ck.get_cache(b);d=c['d'];base=c['base'];h=c['handles'];H=np.ptp(base[:,2]);rows=[]
e=np.asarray(c['edges'],int);t=np.asarray(c['triangles'],int);diag=c['diag']
lens=np.linalg.norm(base[e[:,1]]-base[e[:,0]],axis=1);q=base[t];area=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
valid=lens>diag*1e-6;validt=area>diag*diag*1e-10
for cid,info in d['controls'].items():
    reg=info.get('region')
    if reg not in {'SHOULDER','ELBOW','WRIST','HAND','NECK','MOUTH','CHEEK','JAW'} and not (info.get('detail_key','').startswith('nasolabial_cheek')):continue
    rest=Matrix(info['rest']);side=1 if rest.translation.x>d['plane'] else -1
    move=np.array([side,0.,0.])*H*(.015 if reg in {'SHOULDER','ELBOW','WRIST','HAND','NECK'} else .01)
    m=rest.copy();m.translation+=Vector(move);ck.set_local(h[cid],b,m)
    try:
        r=ck.evaluate(b,ctx,True,False);delta=r-base
        l=np.linalg.norm(r[e[:,1]]-r[e[:,0]],axis=1)[valid]/lens[valid]
        q=r[t];ar=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)[validt]/area[validt]
        distal=f['distal_pos' if side==1 else 'distal_neg']
        transfer=float(np.mean(delta[distal]@move/np.dot(move,move))) if reg in {'SHOULDER','ELBOW','WRIST','HAND'} else None
        rows.append(dict(region=reg,label=info['label'],side=side,method=info.get('weight_method'),transfer=transfer,edge_max=float(l.max()),area_low=int(np.sum(ar<.25)),edge_bad=int(np.sum((l>2)|(l<.35))),area_bad=int(np.sum((ar>4)|(ar<.25))),factor=c.get('strain_factor',1.),success=True))
    except Exception as exc:rows.append(dict(region=reg,label=info['label'],side=side,method=info.get('weight_method'),success=False,error=str(exc)))
    ck.set_local(h[cid],b,rest)
    assert np.max(np.abs(ck.evaluate(b,ctx,True,False)-base))<1e-6
pathlib.Path(output).write_text(json.dumps(dict(file=file,rows=rows,detail=sum(bool(v.get('detail_key')) for v in d['controls'].values()),contour=sum(v.get('detail_group')=='FACE' for v in d['controls'].values())),ensure_ascii=False))
print('BENCH_PASS',len(rows),flush=True)
character_kit.unregister()
