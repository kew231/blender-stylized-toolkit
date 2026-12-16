"""Full addon smoke on a user-provided CC0 VRoid 0.x .vrm/.glb (not run here).
Usage: blender -b --factory-startup --python-exit-code 1 --python blender_anime_smoke.py -- model.vrm
"""
import pathlib, sys, struct, json, tempfile, shutil
import bpy, numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
path=pathlib.Path(sys.argv[sys.argv.index('--')+1]).resolve()
with path.open('rb') as f:
    assert f.read(12)[:4]==b'glTF';size,kind=struct.unpack('<II',f.read(8)); assert kind==0x4e4f534a; doc=json.loads(f.read(size))
with tempfile.TemporaryDirectory() as tmp:
    glb=pathlib.Path(tmp)/'test.glb';shutil.copyfile(path,glb)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    candidate=[o for o in bpy.context.scene.objects if o.type=='MESH' and o.data.shape_keys and len(o.data.shape_keys.key_blocks)>3]
    source=max(candidate,key=lambda o:len(o.data.shape_keys.key_blocks));a=ck.basis(source);original_keys=len(source.data.shape_keys.key_blocks)
    character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.hide_source=False;s.blend_mode='DIRECT';s.smooth=0
    ck.activate(ctx,source);assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body
    assert len(b.data.shape_keys.key_blocks)==original_keys+1
    groups=doc.get('extensions',{}).get('VRM',{}).get('blendShapeMaster',{}).get('blendShapeGroups',[])
    group=next(g for g in groups if str(g.get('presetName','')).lower()=='blink' and g.get('binds'))
    key=b.data.shape_keys.key_blocks['target_'+str(group['binds'][0]['index'])]
    arr=np.empty(len(a)*3,np.float32);key.data.foreach_get('co',arr);delta=arr.reshape(-1,3)-a
    seed=int(np.argmax(np.linalg.norm(delta,axis=1)));assert np.linalg.norm(delta[seed])>1e-7
    s.region='EYE_UP';s.radius=5;s.make_pair=False;s.guided=False
    ck.register_point(ctx,b,a[seed].tolist(),[seed]);d=ck.meta(b);cid=next(iter(d['controls']))
    ck.register_point(ctx,b,a[seed].tolist(),[seed]);d=ck.meta(b);assert len(d['controls'])==2
    h=ck.objects_for(b,ck.CID)[cid];ck.activate(ctx,h);move=delta[seed]*.1;h.location+=ck.Vector(move)
    result=ck.evaluate(b,ctx,True,False);np.testing.assert_allclose(result[seed],a[seed]+move,atol=1e-6)
    s.shape_name='AnimeEyeSmoke';s.shape_reset=True;s.shape_delta=False
    assert bpy.ops.ck.capture_shape()=={'FINISHED'}
    key=b.data.shape_keys.key_blocks['AnimeEyeSmoke'];key.value=1;ck.evaluate(b,ctx,True,False)
    np.testing.assert_allclose(ck.get_cache(b)['visible'],result,atol=1e-6)
    np.testing.assert_allclose(ck.basis(source),a);assert len(source.data.shape_keys.key_blocks)==original_keys
    character_kit.unregister()
print('CHARACTER KIT VRM INTEGRATION SMOKE PASS')
