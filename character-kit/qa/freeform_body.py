"""Character-scale acceptance check. Synthetic T and A poses with production operators."""
import sys,time,json
from pathlib import Path
import bpy,numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'qa'),str(root/'Character_Kit_0.12.1_Freeform.zip')]
from model import build
import character_kit as ck
from character_kit import addon as a
out=root/'results'/'freeform'
ck.register()
ctx=bpy.context
def run(name,male,angle,dense):
    src,x,_,_,_=build(male,np.deg2rad(angle),dense)
    s=ctx.scene.ck;s.live=False
    assert bpy.ops.ck.register_model()=={'FINISHED'}
    ob=s.body;c=a.get_cache(ob)
    s.section='MORPH';s.free_mirror=True
    def node(v):return int(np.argmin(np.linalg.norm(x-np.asarray(v),axis=1)))
    records=[]
    def stroke(label,v,mode,radius,**kwargs):
        i=node(v)
        prev=a.evaluate(ob,ctx,True,False).copy()
        t=time.perf_counter()
        assert bpy.ops.ck.free_layer(action='ADD',seed=i,mode=mode,radius=radius,label=label,mirror=True,**kwargs)=={'FINISHED'}
        y=a.evaluate(ob,ctx,True,False)
        d=np.linalg.norm(y-prev,axis=1)
        assert d.max()>1e-5
        records.append(dict(label=label,max_mm=float(d.max()*1000),affected=int((d>1e-7).sum()),seconds=time.perf_counter()-t))
    stroke('턱선',(.045,-.070,1.603),'MOVE',3.6,move=(-.005,-.002,-.003))
    stroke('광대',(.065,-.080,1.685),'INFLATE',3.4,push=.003)
    stroke('어깨',(.222,0,1.417),'MOVE',10,move=(.018,0,.003))
    stroke('허리',(.138,0,1.09),'MOVE',10,move=(-.014,0,0))
    stroke('골반',(.19,0,.92),'MOVE',9,move=(.012,0,.003))
    stroke('무릎',(.11,-.063,.49),'MOVE',9,move=(0,.002,.017))
    y=a.evaluate(ob,ctx,True,False)
    c=a.get_cache(ob)
    table=a.mirror_mapping(ob,c,c['d'])
    ok=table>=0
    err=float(np.max(np.abs((y-x)[ok]*[-1,1,1]-(y-x)[table[ok]])))
    assert err<1e-5,err
    assert np.array_equal(a.basis(src),x) and np.array_equal(a.basis(ob),x)
    assert not a.overlap_query(c,True)(y.astype('f').astype(float))
    assert not any(a.adaptive_engine.distortion_counts(y,c['geometry_ref']['distortion_reference']))
    if name=='T':
        s.live=True;src.hide_render=True;ob.show_wire=True;ob.show_all_edges=True
        for area in ctx.screen.areas:
            if area.type=='VIEW_3D':
                rv=area.spaces.active.region_3d;rv.view_distance=3.;rv.view_location=(0,0,.94)
                rv.view_rotation=(.70710678,.70710678,0,0);rv.view_perspective='ORTHO'
        bpy.ops.wm.save_as_mainfile(filepath=str(out/'Character_Kit_Freeform_Demo.blend'),compress=True,copy=True)
    t=time.perf_counter()
    rec=a.meta(ob)['free_layers'][0]
    graph=a.weight_graph(c,True)
    parts=a.freeform.weight_field(c,rec,graph,lambda:table)
    ts=[]
    for i in range(32):
        start=time.perf_counter()
        z=a.freeform.edit(c,y,rec,parts)
        key=ob.data.shape_keys.key_blocks[a.KEY];key.data.foreach_set('co',z.astype('f').ravel());ob.data.update()
        ts.append((time.perf_counter()-start)*1e3)
    a.evaluate(ob,ctx,True,False)
    result=dict(name=name,vertices=len(x),symmetry_mm=1000*err,contacts=0,distortion_violations=0,preview_kernel_ms=float(np.median(ts)),records=records)
    (out/(name+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('FREEFORM BODY PASS',name,len(x),err,np.median(ts),flush=True)
try:
    run('T',True,0,False)
    run('A',False,32,False)
    run('Dense',True,30,True)
finally:ck.unregister()
