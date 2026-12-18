import bpy,sys,numpy as np,json,tempfile,hashlib,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'qa'))
from build_freeform import build
zip_path=build()
sys.path.insert(0,str(zip_path))
import character_kit as ck
from character_kit import addon as a
assert bpy.app.version[:2]==(5,3)
assert str(ck.__file__).startswith(str(zip_path))
ck.register()
ctx=bpy.context
op=bpy.ops.ck
out=root/'results'/'freeform'
out.mkdir(exist_ok=True,parents=True)
def ok(v):
    assert v=={'FINISHED'},v
def check_mesh(ob):
    me=ob.data
    return a.topo(ob),hashlib.sha256(np.array([list(z.uv) for z in me.uv_layers.active.data]).tobytes()).hexdigest(),ob.vertex_groups['skin_test'].weight(1)
def eq(actual,expected):
    diff=np.abs(actual-expected).max()
    assert diff<1e-6,diff
def run():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=ctx.scene.ck;s.live=False;s.library=tempfile.mkdtemp()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=32,radius=1)
    source=ctx.object;source.vertex_groups.new(name='skin_test').add([1],.65,'REPLACE')
    before=check_mesh(source)
    orig=a.basis(source).copy()
    ok(op.register_model())
    b=s.body;c=a.get_cache(b);x=c['base'];i=int(np.argmax(x[:,0]));j=int(np.argmin(x[:,0]))
    k=int(np.argmax(x[:,2]))
    def result():return a.evaluate(b,ctx,True,False).copy()
    def add(mode,seed=i,**kw):ok(op.free_layer(action='ADD',seed=seed,mode=mode,radius=15,label=mode,**kw))
    def reset():ok(op.reset('EXEC_DEFAULT',all=True));eq(result(),x)
    add('MOVE',move=(.04,0,0),mirror=True)
    y=result();eq(y[i]-x[i],np.array([.04,0,0]));eq(y[j]-x[j],np.array([-.04,0,0]))
    eq(y[k],x[k]);eq(result(),y)
    ok(op.free_compare());eq(result(),x);ok(op.free_compare());eq(result(),y)
    ok(op.free_layer(action='TOGGLE',index=0));eq(result(),x)
    ok(op.free_layer(action='TOGGLE',index=0));eq(result(),y)
    ok(op.free_layer(action='EDIT',index=0,mode='MOVE',radius=15,move=(.08,0,0),gain=.5,mirror=True,hard=.12));eq(result(),y)
    ok(op.free_layer(action='EDIT',index=0,mode='MOVE',radius=15,move=(.08,0,0),gain=.5,mirror=True,hard=.15));assert np.max(np.abs(result()-y))>.001
    y=result()
    add('INFLATE',k,push=.015)
    z=result();assert z[k,2]>y[k,2]+.014
    add('SCALE',scale=(3,-4,8));assert np.max(np.abs(result()-z))>.001
    add('TWIST',axis='X',angle=.15)
    final=result();assert np.max(np.abs(final-z))>.001
    ok(op.free_layer(action='UP',index=3));ok(op.free_layer(action='DOWN',index=2));eq(result(),final)
    ok(op.save_preset());preset=next(Path(s.library).rglob('preset.json'))
    reset();ok(op.load_preset(filepath=str(preset)));eq(result(),final)
    ok(op.free_layer(action='REMOVE',index=3))
    reset()
    a.detail_key_write(b,'Body',x*np.array([1.,1.,1.06]));key=b.data.shape_keys.key_blocks['Body'];key.value=.5
    ok(op.free_key());assert key.value==0;eq(result(),x*np.array([1,1,1.03]))
    add('MOVE',move=(.025,0,0));y=result();assert y[i,0]>x[i,0]+.024
    saved=a.meta(b)
    try:op.free_layer(action='ADD',mode='MOVE',seed=i,radius=1,move=(50,0,0))
    except RuntimeError:pass
    assert a.meta(b)==saved
    eq(result(),y)
    ok(op.bake(keep_keys=False));o=ctx.object;eq(a.basis(o),y)
    assert check_mesh(o)==before and check_mesh(source)==before and check_mesh(b)==before
    eq(a.basis(source),orig)
    a.activate(ctx,b)
    ok(op.bake(keep_keys=True));eq(a.basis(ctx.object),y)
    a.activate(ctx,b);reset()
    b.vertex_groups.new(name=a.MASK).add([i],1,'REPLACE');a.invalidate(b)
    add('MOVE',int(np.argmin(np.linalg.norm(x-[.99,.13,0],axis=1))),move=(0,.01,0))
    eq(result()[i],x[i]);reset()
    s.make_pair=False;s.guided=False;s.region='CHEEK';s.radius=15
    c=a.get_cache(b);a.register_point(ctx,b,c['base'][i].tolist(),[i])
    h=next(iter(a.objects_for(b,a.CID).values()));h.location.x+=.015
    y=result();assert np.max(np.abs(y-x))>.0001
    add('MOVE',k,move=(0,0,.02));z=result();eq(z[i],y[i]);assert z[k,2]>y[k,2]+.019
    a.activate(ctx,b)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'fixture.blend'))
    bpy.ops.wm.open_mainfile(filepath=str(out/'fixture.blend'),load_ui=False)
    restored=ctx.scene.ck.body
    eq(a.evaluate(restored,ctx,True,False),z)
    print('FREEFORM PASS: 4 modes, symmetry, mask, mixed key, layer edits, preset, reset, rollback, bake x2, controls, reopen',flush=True)
    (out/'integration.json').write_text(json.dumps(dict(version=bpy.app.version_string,package=hashlib.sha256(zip_path.read_bytes()).hexdigest(),checks='passed',vertices=len(z))))
try:run()
finally:ck.unregister()
