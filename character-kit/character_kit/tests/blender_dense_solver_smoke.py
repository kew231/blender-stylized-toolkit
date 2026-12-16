"""Synthetic 61k-vertex native Blender strain comparison, no user mesh required."""
import sys,types,pathlib,importlib,bpy,numpy as np,time
root=pathlib.Path(__file__).resolve().parents[1]
pkg=types.ModuleType('ck_stress');pkg.__path__=[str(root)];sys.modules[pkg.__name__]=pkg
s=importlib.import_module(pkg.__name__+'.final_solver');ae=importlib.import_module(pkg.__name__+'.adaptive_engine');ss=importlib.import_module(pkg.__name__+'.surface_smooth')
def grid(nx,ny,dx,dy,offset):
    x,y=np.meshgrid(np.arange(nx),np.arange(ny));a=np.column_stack([x.ravel()*dx,y.ravel()*dy,np.zeros(nx*ny)])+offset
    i=(y[:-1,:-1]*nx+x[:-1,:-1]).ravel();t=np.concatenate([np.column_stack([i,i+1,i+nx]),np.column_stack([i+1,i+nx+1,i+nx])]);return a,t
A,T=grid(32,48,.005,.00002,[0,0,0]);B,U=grid(245,244,.005,.005,[2,0,0]);a=np.concatenate([A,B]);t=np.concatenate([T,U+len(A)])
me=bpy.data.meshes.new('DenseStrainFixture');me.from_pydata(a.tolist(),[],t.tolist());me.update();me.calc_loop_triangles()
coords=np.empty(len(me.vertices)*3,np.float32);me.vertices.foreach_get('co',coords);a=coords.reshape(-1,3).astype(float)
e=np.empty(len(me.edges)*2,np.int32);me.edges.foreach_get('vertices',e);e=e.reshape(-1,2)
t=np.empty(len(me.loop_triangles)*3,np.int32);me.loop_triangles.foreach_get('vertices',t);t=t.reshape(-1,3)
raw=a.copy();raw[:len(A),1]+=.002+np.repeat(np.arange(48),32)*.001;raw[len(A):]+=[.03,.04,0]
ref=ae.distortion_reference(a,e,t);g=ss.prepare(a,e);p=np.zeros(len(a))
start=time.perf_counter();old=ae.repair_distortion(a,raw,ref,g,p,(),1e-6);mid=time.perf_counter()
new=s.constrained_strain(a,raw,ref,g,p,(),ae.distortion_counts,old);end=time.perf_counter()
assert ae.distortion_counts(new[0],ref)==(0,0)
assert new[1]==1. and new[2]
np.testing.assert_array_equal(new[0][len(A):],raw[len(A):])
print('CK_DENSE_NATIVE_PASS',bpy.app.version_string,'vertices',len(a),'triangles',len(t),'baseline_multiplier',old[1],'new_multiplier',new[1],'old_ms',(mid-start)*1000,'new_additional_ms',(end-mid)*1000,'old_distant_RMS',np.sqrt(np.mean((old[0][len(A):]-raw[len(A):])**2)),'new_distant_RMS',np.sqrt(np.mean((new[0][len(A):]-raw[len(A):])**2)),'local_RMS',np.sqrt(np.mean((new[0][:len(A)]-raw[:len(A)])**2)),flush=True)
