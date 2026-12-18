"""Read saved synthetic fixtures in a new Blender process, using the actual ZIP."""
from pathlib import Path
import sys, json
import bpy, numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'qa'))
from package_r8 import build
archive=build()
sys.path.insert(0,str(archive))
import character_kit as ck
from character_kit import addon, adaptive_engine as engine
assert str(ck.__file__).startswith(str(archive))
assert bpy.app.version[:2]==(5,3)
stage=root/'results'/sys.argv[-1]
ck.register()
try:
    assert bpy.ops.ck.bend_key.get_rna_type().properties['allow_corrective'].default is False
    for case in ('short','lean','bulk'):
        bpy.ops.wm.open_mainfile(filepath=str(stage/(case+'.blend')),load_ui=False)
        ob=bpy.context.active_object
        keys=ob.data.shape_keys
        main=keys.key_blocks['Pose 120']
        helper=next(k for k in keys.key_blocks if k.name.startswith('CK_BendArc_'))
        for k in keys.key_blocks:
            if k!=helper:k.value=0
        path=helper.path_from_id('value')
        assert keys.animation_data.drivers.find(path) is not None
        with np.load(stage/(case+'.npz')) as inp:
            a,t,e=inp['a'],inp['tri'],inp['edges']
        c=dict(base=a,triangles=t,geometry_ref=dict(base=a,faces=[list(f.vertices) for f in ob.data.polygons],edges=e,diag=np.linalg.norm(np.ptp(a,axis=0))))
        full=addon.overlap_query(c,True)
        assert not c['geometry_ref']['baseline_overlap_pairs']
        ref=engine.distortion_reference(a,e,t)
        buf=np.empty(a.size,np.float32)
        y=addon.key_coords(main)
        h=addon.key_coords(helper)
        worst=0.
        for u in np.linspace(0.,1.,65):
            main.value=float(u)
            bpy.context.view_layer.update()
            ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices.foreach_get('co',buf)
            z=buf.reshape(-1,3).astype(float)
            err=float(np.linalg.norm(z-(a+u*(y-a)+4*u*(1-u)*(h-a)),axis=1).max())
            assert err<1e-6 and not any(engine.distortion_counts(z,ref)) and not full(z),(case,u,err)
            worst=max(worst,err)
        before=list(keys.key_blocks.keys())
        try:addon.write_bend_path(ob,main.name,y,h)
        except ValueError:pass
        else:raise AssertionError('duplicate name accepted')
        assert list(keys.key_blocks.keys())==before
        result=dict(case=case,samples=65,worst_error=worst,version=bpy.app.version_string,violations=0,new_contacts=0)
        (stage/(case+'_reopen.json')).write_text(json.dumps(result,indent=2))
        print('R8 REOPEN',result,flush=True)
finally:ck.unregister()
