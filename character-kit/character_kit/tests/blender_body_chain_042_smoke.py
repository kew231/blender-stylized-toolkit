"""Synthetic, source-only integration regression for new body chains."""
import pathlib,sys,bpy,numpy as np
from mathutils import Matrix,Vector
from mathutils.bvhtree import BVHTree
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck
s.live=False;s.hide_source=False;s.wizard_head_only=False;s.body_chain_enabled=False
points=[];faces=[]
def tube(x,zs,r):
    start=len(points);n=16
    for z in zs:
        for t in np.linspace(0,2*np.pi,n,endpoint=False):points.append((x+r*np.cos(t),r*np.sin(t),z))
    for k in range(len(zs)-1):
        for i in range(n):
            a=start+k*n+i;b=start+k*n+(i+1)%n;faces.append((a,b,b+n,a+n))
for side in (-1,1):
    tube(side*.065,np.linspace(.075,.49,16),.026)
    tube(side*.065,np.linspace(0,.075,6),.026)
    tube(side*.15,np.linspace(.26,.42,7),.013)
tube(0,np.linspace(.48,.82,16),.08)
tube(0,np.linspace(.82,1.,16),.07)
mesh=bpy.data.meshes.new('BodyChainSynthetic');mesh.from_pydata(points,[],faces);mesh.update()
obj=bpy.data.objects.new('BodyChainSynthetic',mesh);ctx.scene.collection.objects.link(obj);ck.activate(ctx,obj)
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;ctx.view_layer.update();s.guided=False;s.mirror_move=False
for region,pt,kind,paired in [('NECK',[0,0,.81],'SCALE',False),('KNEE',[.065,0,.26],'JOINT',True),('ANKLE',[.065,0,.08],'JOINT',True),('FOOT',[.065,0,.035],'SCALE',True)]:
    c=ck.get_cache(b);s.region=region;s.kind=kind;s.make_pair=paired;s.radius=5.
    seed=int(np.argmin(np.linalg.norm(c['base']-pt,axis=1)))
    ck.register_point(ctx,b,np.array(pt),[seed])
d=ck.meta(b);raw=ck.weight_arrays(b,[v['group'] for v in d['controls'].values()])
manual=next(i for i,v in d['controls'].items() if v['region']=='FOOT' and v['rest'][0][3]<0)
d['controls'][manual]['weight_source']='MANUAL';ck.put(b,d)
assert bpy.ops.ck.repair_body_chains('EXEC_DEFAULT')=={'FINISHED'}
c=ck.get_cache(b);d=c['d'];a=c['base'];h=c['handles']
np.testing.assert_array_equal(ck.weight_array(b,d['controls'][manual]['group']),raw[d['controls'][manual]['group']])
for i,v in d['controls'].items():
    if i==manual:continue
    assert v['weight_method']=='BODY_CHAIN'
    rest=Matrix(v['rest']);m=rest.copy();move=Vector((.005,0,0));m.translation+=move;ck.set_local(h[i],b,m)
    out=ck.evaluate(b,ctx,True,False);delta=out-a
    if v['region']=='NECK':target=a[:,2]>.90
    else:
        side=np.sign(rest.translation.x);target=(side*a[:,0]>0)&(a[:,2]<.02)
        np.testing.assert_allclose(delta[side*a[:,0]<0],0,atol=1e-7)
        np.testing.assert_allclose(delta[np.abs(a[:,0])>.12],0,atol=1e-7)
    np.testing.assert_allclose(delta[target],np.tile(np.array(move),(target.sum(),1)),atol=1e-7)
    ck.set_local(h[i],b,rest);np.testing.assert_allclose(ck.evaluate(b,ctx,True,False),a,atol=1e-7)
# Actual BVH query on two disconnected intersecting triangles.
verts=[Vector(v) for v in [(0,0,0),(1,0,0),(0,1,0),(.25,.25,-1),(.25,.25,1),(.75,.25,0)]]
tri=np.array([[0,1,2],[3,4,5]])
tree=BVHTree.FromPolygons(verts,tri.tolist(),all_triangles=True)
assert ck.mesh_audit.nonadjacent_pairs(tree.overlap(tree),tri,np.arange(6))=={(0,1)}
assert bpy.ops.ck.inspect_intersections('EXEC_DEFAULT')=={'FINISHED'}
np.testing.assert_allclose(ck.basis(obj),a,atol=1e-7)
character_kit.unregister()
print('BODY_CHAIN_042_PASS')
