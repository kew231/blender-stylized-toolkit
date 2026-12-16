import sys,types,pathlib,hashlib,base64,gzip,bpy,numpy as np,time
root=pathlib.Path.cwd()
def load(name,hash):
    raw=gzip.decompress(base64.b64decode((root/'ci-native'/name).read_text()))
    assert hashlib.sha256(raw).hexdigest()==hash
    return raw
raw=load('solver.b64','cb95d9339bf9f8d9922e090458c8a6ea4925715a0f1f45bcea1507a860906185')
s={};exec(compile(raw,'final_solver.py','exec'),s)
sys.path.insert(0,str(root/'character-kit/character_kit'))
import surface_smooth as ss
pkg=types.ModuleType('ck_stress');pkg.__path__=[];pkg.surface_smooth=ss;sys.modules[pkg.__name__]=pkg;sys.modules[pkg.__name__+'.surface_smooth']=ss
ae={'__package__':pkg.__name__,'np':np}
exec(compile(load('strain_baseline.b64','77edb9e8bb3e941e48f3527f74610dc47a09222e314c85977fbdf71890891b35'),'strain_reference.py','exec'),ae)
def grid(nx,ny,dx,dy,offset):
    x,y=np.meshgrid(np.arange(nx),np.arange(ny));a=np.column_stack([x.ravel()*dx,y.ravel()*dy,np.zeros(nx*ny)])+offset
    i=(y[:-1,:-1]*nx+x[:-1,:-1]).ravel();t=np.concatenate([np.column_stack([i,i+1,i+nx]),np.column_stack([i+1,i+nx+1,i+nx])]);return a,t
A,T=grid(32,48,.005,.00002,[0,0,0]);B,U=grid(245,244,.005,.005,[2,0,0]);a=np.concatenate([A,B]);t=np.concatenate([T,U+len(A)])
me=bpy.data.meshes.new('DenseStrainFixture');me.from_pydata(a.tolist(),[],t.tolist());me.update();me.calc_loop_triangles()
coords=np.empty(len(me.vertices)*3,np.float32);me.vertices.foreach_get('co',coords);a=coords.reshape(-1,3).astype(float)
e=np.empty(len(me.edges)*2,np.int32);me.edges.foreach_get('vertices',e);e=e.reshape(-1,2)
t=np.empty(len(me.loop_triangles)*3,np.int32);me.loop_triangles.foreach_get('vertices',t);t=t.reshape(-1,3)
raw=a.copy();raw[:len(A),1]+=.002+np.repeat(np.arange(48),32)*.001;raw[len(A):]+=[.03,.04,0]
ref=ae['distortion_reference'](a,e,t);g=ss.prepare(a,e);p=np.zeros(len(a))
start=time.perf_counter();old=ae['repair_distortion'](a,raw,ref,g,p,(),1e-6);mid=time.perf_counter()
new=s['constrained_strain'](a,raw,ref,g,p,(),ae['distortion_counts'],old);end=time.perf_counter()
assert ae['distortion_counts'](new[0],ref)==(0,0)
assert new[1]==1. and new[2]
np.testing.assert_array_equal(new[0][len(A):],raw[len(A):])
print('CK_DENSE_NATIVE_PASS',bpy.app.version_string,'vertices',len(a),'triangles',len(t),'baseline_multiplier',old[1],'new_multiplier',new[1],'old_ms',(mid-start)*1000,'new_additional_ms',(end-mid)*1000,'old_distant_RMS',np.sqrt(np.mean((old[0][len(A):]-raw[len(A):])**2)),'new_distant_RMS',np.sqrt(np.mean((new[0][len(A):]-raw[len(A):])**2)),'local_RMS',np.sqrt(np.mean((new[0][:len(A)]-raw[:len(A)])**2)),flush=True)
