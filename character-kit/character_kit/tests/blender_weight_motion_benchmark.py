"""Actual Blender motion/extension benchmark.
Usage: blender -b comparison.blend --python-exit-code 1 --python
 tests/blender_weight_motion_benchmark.py -- /path/to/extracted/parent /path/to/output.json
Requires a compatible comparison fixture containing Face (3989 verts) and Body;
the comparison model is not distributed. Candidate-pair metrics are fixture-specific.
"""
import bpy, numpy as np, sys, pathlib, json, time
from mathutils import Matrix, Vector
root,output=sys.argv[sys.argv.index('--')+1:][:2]
sys.path.insert(0,root)
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.wizard_auto_focus=False
verts=[];faces=[]
for name in ('Face','Body'):
 o=bpy.data.objects[name];off=len(verts);verts.extend(tuple(o.matrix_world @ v.co) for v in o.data.vertices);faces.extend(tuple(off+i for i in f.vertices) for f in o.data.polygons)
m=bpy.data.meshes.new('fixture');m.from_pydata(verts,[],faces);m.update()
o=bpy.data.objects.new('fixture',m);ctx.scene.collection.objects.link(o);ck.activate(ctx,o)
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_profile='FULL';s.wizard_head_only=False
assert bpy.ops.ck.center_plane('EXEC_DEFAULT',automatic=True)=={'FINISHED'}
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
for i in range(39):
 try:r=bpy.ops.ck.wizard_next()
 except RuntimeError as e:
  if s.make_pair:s.make_pair=False;r=bpy.ops.ck.wizard_next()
  else:raise
 assert r=={'FINISHED'}
assert s.wizard_index==-1
c=ck.get_cache(b);d=c['d'];a=c['base'];E=np.array(c['edges']);i,j=E.T;L=np.linalg.norm(a[i]-a[j],axis=1);valid=L>c['diag']*1e-6
# Coincident vertices across nonconnected UV seam copies: only compare within original Face or Body.
from mathutils.kdtree import KDTree
tree=KDTree(len(a))
for idx,pt in enumerate(a):tree.insert(Vector(pt),idx)
tree.balance()
seams=[]
for idx,pt in enumerate(a):
 for _,other,dist in tree.find_range(Vector(pt),c['diag']*2e-6):
  if other>idx and (idx<3989)==(other<3989):seams.append((idx,other))
seams=np.array(seams,int).reshape(-1,2)
matched=ck.landmark_weights.seam_pairs(a,c['faces'],c['diag']*2e-6) if hasattr(ck.landmark_weights,'seam_pairs') else np.empty((0,2),int)
# Compare identical geometrical distal segments for all versions.
arm_eval=ck.arm_support
profiles={side:arm_eval.detect(a,d['plane'],side) for side in (-1,1)}
arm_stats=[]
for cid,info in d['controls'].items():
 region=ck.region_of(info)
 if region not in arm_eval.REGIONS:continue
 point=np.array(info['rest'])[:3,3];side=1 if point[0]>d['plane'] else -1
 prof=profiles[side]
 if prof is None:continue
 expected=arm_eval.pivot(prof,region);x=side*(a[:,0]-d['plane']);span=prof['tip']-prof['root']
 threshold=side*(expected[0]-d['plane'])+span*.20
 distal=x>=threshold
 # HAND region has less than 20% remaining, lower evaluation threshold.
 if region=='HAND':distal=x>=side*(expected[0]-d['plane'])+span*.05
 w=c['weights'][cid]
 assert distal.any()
 arm_stats.append(dict(region=region,label=info['label'],pivot_error=float(np.linalg.norm(point-expected)),distal_count=int(distal.sum()),distal_mean=float(w[distal].mean()),distal_full=float((w[distal]>.99).mean()),weight_count=int((w>.01).sum())))
rows=[];start=time.perf_counter()
for cid,info in d['controls'].items():
 h=c['handles'][cid];rest=Matrix(info['rest']);w=c['weights'][cid];region=ck.region_of(info);face=region in {r[0] for r in ck.wizard.FACE}
 # Fixed displacement by model diagonal, not by weight radius.
 for mode in ('MOVE','SCALE'):
  if mode=='SCALE' and info['kind'] not in {'SCALE','VOLUME','FREE'}:continue
  for factor in (1,2):
   mat=rest.copy()
   if mode=='MOVE':
    delta=Vector((.45,-.65,.60)).normalized()*c['diag']*(.003 if face else .008)*factor
    if ck.wizard.centered(region):delta.x=0
    mat.translation+=delta
   else:
    mat=rest @ Matrix.Diagonal((1+.12*factor,1+.10*factor,1+.12*factor,1))
   ck.set_local(h,b,mat)
   rejected=False
   try:r=ck.evaluate(b,ctx,True,False)
   except ValueError as exc:
    rejected=True
    # evaluate raw for diagnosis, never change rejection setting in metadata
    currents={k:ck.arr(ck.local_matrix(ob,b)) for k,ob in c['handles'].items()}
    r=ck.core.deform_prepared(a,currents,c['prepared'],d.get('blend_mode','BALANCED'))
   delta=r-a;mag=np.linalg.norm(delta,axis=1)
   edgeactive=valid & ((mag[i]>1e-9)|(mag[j]>1e-9))
   ratio=np.linalg.norm(r[i]-r[j],axis=1)/np.maximum(L,1e-15)
   strain=np.abs(ratio-1)
   ss=np.linalg.norm(delta[seams[:,0]]-delta[seams[:,1]],axis=1) if len(seams) else np.zeros(0)
   ms=np.linalg.norm(delta[matched[:,0]]-delta[matched[:,1]],axis=1) if len(matched) else np.zeros(0)
   side=info.get('weight_side',0) or info.get('volume_side',0)
   rows.append(dict(region=region,label=info['label'],matched_max=float(ms.max()/c['diag']) if len(ms) else 0,matched_count=int((ms>c['diag']*1e-5).sum()),mode=mode,factor=factor,affected=int(np.count_nonzero(w>1e-6)),peak=float(w.max()),rejected=rejected,p95=float(np.percentile(strain[edgeactive],95)) if edgeactive.any() else 0,max_strain=float(strain[edgeactive].max()) if edgeactive.any() else 0,seam_max=float(ss.max()/c['diag']) if len(ss) else 0,seam_count=int((ss>c['diag']*1e-5).sum()),opposite=float(mag[side*(a[:,0]-d['plane'])<=0].max()) if side else 0, displacement=float(mag.max()/c['diag'])))
   ck.set_local(h,b,rest);ck.evaluate(b,ctx,True,False)
# Additional longitudinal extension: compare actual displacement on distal vertices.
extension=[]
for cid,info in d['controls'].items():
 region=ck.region_of(info)
 if region not in arm_eval.REGIONS:continue
 point=np.array(info['rest'])[:3,3];side=1 if point[0]>d['plane'] else -1;prof=profiles[side]
 if prof is None:continue
 expected=arm_eval.pivot(prof,region);span=prof['tip']-prof['root'];x=side*(a[:,0]-d['plane'])
 distal=x>=side*(expected[0]-d['plane'])+span*(.05 if region=='HAND' else .20)
 h=c['handles'][cid];rest=Matrix(info['rest'])
 for factor in (.05,.10):
  move=Vector((side*span*factor,0,0));mat=rest.copy();mat.translation+=move
  ck.set_local(h,b,mat)
  rejected=False
  try:r=ck.evaluate(b,ctx,True,False)
  except ValueError:
   rejected=True;currents={k:ck.arr(ck.local_matrix(ob,b)) for k,ob in c['handles'].items()}
   r=ck.core.deform_prepared(a,currents,c['prepared'],d.get('blend_mode','BALANCED'))
  delta=r-a;ratio=np.linalg.norm(r[i]-r[j],axis=1)/np.maximum(L,1e-15)
  affected=valid&((np.linalg.norm(delta[i],axis=1)>1e-8)|(np.linalg.norm(delta[j],axis=1)>1e-8))
  support=side*delta[distal,0]/(span*factor)
  ss=np.linalg.norm(delta[seams[:,0]]-delta[seams[:,1]],axis=1)
  extension.append(dict(region=region,label=info['label'],factor=factor,distal_mean=float(support.mean()),distal_min=float(support.min()),distal_std=float(support.std()),p95=float(np.percentile(np.abs(ratio[affected]-1),95)) if affected.any() else 0,max_strain=float(np.max(np.abs(ratio[affected]-1))) if affected.any() else 0,seam_count=int((ss>c['diag']*1e-5).sum()),rejected=rejected))
  ck.set_local(h,b,rest);ck.evaluate(b,ctx,True,False)

assert np.max(np.abs(ck.evaluate(b,ctx,True,False)-a))<1e-6
pathlib.Path(output).write_text(json.dumps({'verts':len(a),'edges':len(E),'seams':len(seams),'matched':len(matched),'seconds':time.perf_counter()-start,'rows':rows,'arm_stats':arm_stats,'extension':extension},ensure_ascii=False))
print('WEIGHT_MOTION_BENCH_PASS',len(rows))
