import sys,pathlib,hashlib,base64,gzip,bpy,bmesh,numpy as np
from mathutils import Vector,Matrix
from mathutils.bvhtree import BVHTree
root=pathlib.Path.cwd()
raw=gzip.decompress(base64.b64decode((root/'ci-native/solver.b64').read_text()))
assert hashlib.sha256(raw).hexdigest()=='cb95d9339bf9f8d9922e090458c8a6ea4925715a0f1f45bcea1507a860906185'
ns={};exec(compile(raw,'final_solver.py','exec'),ns)
sys.path.insert(0,str(root/'character-kit/character_kit'))
import surface_smooth as ss
def edges(t):
    return np.array(sorted(set(tuple(sorted((a,b))) for i,j,k in t for a,b in ((i,j),(j,k),(k,i)))))
def query(a,t):
    tree=BVHTree.FromPolygons([Vector(x) for x in a],t.tolist(),all_triangles=True,epsilon=0.)
    return {tuple(sorted((i,j))) for i,j in tree.overlap(tree) if i!=j and not set(t[i])&set(t[j])}
a=np.array([[0.,0,0],[1,0,0],[0,1,0],[.25,.25,1],[.25,.25,2],[.75,.25,1],[4,0,0],[5,0,0],[4,1,0],[4.25,.25,1],[4.25,.25,2],[4.75,.25,1],[8,0,0],[9,0,0],[8,1,0]])
t=np.arange(len(a)).reshape(-1,3)
raw=a.copy();raw[3:6,2]-=1.5;raw[9:12,2]-=1.5;raw[12:]+=[1.,0,0]
assert query(a,t)==set()
assert query(raw,t)=={(0,1),(2,3)}
p=np.zeros(len(a));p[9:12]=1
out,left,f=ns['resolve_collisions'](a,raw,t,query(raw,t),lambda x:query(x,t),ss.prepare(a,edges(t)),p,())
assert left==1 and query(out,t)=={(2,3)} and f==1.
np.testing.assert_array_equal(out[9:],raw[9:])
print('CK_NATIVE_PARTIAL_COLLISION_PASS',flush=True)
out,left,f=ns['resolve_collisions'](a,raw,t,query(raw,t),lambda x:query(x,t),ss.prepare(a,edges(t)),np.zeros(len(a)),())
assert not query(out,t) and left==0
np.testing.assert_array_equal(out[12:],raw[12:])
print('CK_NATIVE_FULL_COLLISION_PASS',flush=True)
a=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1.]])
t=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
def volume(v):
    me=bpy.data.meshes.new('VolumeProbe');me.from_pydata(v.tolist(),[],t.tolist());me.update()
    bm=bmesh.new();bm.from_mesh(me);v=bm.calc_volume(signed=True);bm.free();bpy.data.meshes.remove(me);return v
raw=a.copy();raw[3,2]=.5
out,err=ns['preserve_volume'](a,raw,ns['closed_components'](a,t,np.arange(len(a))),np.zeros(len(a)),())
assert abs(volume(out)-volume(a))/abs(volume(a))<.002
print('CK_NATIVE_VOLUME_PASS',volume(a),volume(out),flush=True)
r=np.array(Matrix.Rotation(.5,3,'Z'))
frame=ns['surface_rotation'](a,a@r.T+1,(0,np.array([0,1,2]),None,None))
np.testing.assert_allclose(frame,r,atol=1e-7)
print('CK_NATIVE_SURFACE_FRAME_PASS',flush=True)
print('CK_EXACT_SOLVER_PASS',bpy.app.version_string,flush=True)
