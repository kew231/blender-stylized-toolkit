"""Usage: blender -b --python this_file -- extracted_parent output_prefix fixture.npz. Fixture not included."""
import bpy,sys,time,json,pathlib,numpy as np,resource
from mathutils import Vector,Matrix
root,out,fixture=sys.argv[sys.argv.index('--')+1:][:3]
sys.path.insert(0,root)
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.wizard_auto_focus=False;s.hide_source=True;s.wizard_head_only=False;s.wizard_profile='FULL'
with np.load(fixture) as f:
    a=f['base'];faces=f['faces']
mesh=bpy.data.meshes.new('test');mesh.from_pydata(a.tolist(),[],faces.tolist());mesh.update()
o=bpy.data.objects.new('test',mesh);ctx.scene.collection.objects.link(o);ck.activate(ctx,o);assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;t=time.perf_counter();assert bpy.ops.ck.wizard_start()=={'FINISHED'}
for j in range(39):
    try:r=bpy.ops.ck.wizard_next()
    except RuntimeError:
        s.make_pair=False;r=bpy.ops.ck.wizard_next()
    assert r=={'FINISHED'}
assert s.wizard_index==-1
register_seconds=time.perf_counter()-t
c=ck.get_cache(b);d=c['d'];s.mirror_move=False
regions=['CHIN','NOSE','CHEEK','ELBOW','WRIST','SHOULDER','CHEST_VOLUME']
ids=[next(k for k,v in d['controls'].items() if ck.region_of(v)==r) for r in regions]
times={};results=[]
for cid,r in zip(ids,regions):
    mat=Matrix(d['controls'][cid]['rest']);obj=c['handles'][cid]
    # identical fixed displacement; alternate a small amount, no dependency on render timing
    tt=[]
    for j in range(12):
        m=mat.copy();m.translation.z+=c['diag']*(.001+(j%3)*.0005);ck.set_local(obj,b,m)
        t=time.perf_counter();res=ck.evaluate(b,ctx,True,False);tt.append(time.perf_counter()-t);results.append(res.copy())
    ck.set_local(obj,b,mat);ck.evaluate(b,ctx,True,False)
    times[r]=float(np.median(tt)*1000)
for count in (3,7):
    subset=ids[:count];tt=[]
    for j in range(12):
        for i,cid in enumerate(subset):
            mat=Matrix(d['controls'][cid]['rest'])
            mat.translation.z+=c['diag']*(.0005+(j%3)*.00025)*(1 if i%2==0 else -1)
            ck.set_local(c['handles'][cid],b,mat)
        t=time.perf_counter();res=ck.evaluate(b,ctx,True,False);tt.append(time.perf_counter()-t);results.append(res.copy())
    for cid in subset:ck.set_local(c['handles'][cid],b,Matrix(d['controls'][cid]['rest']))
    ck.evaluate(b,ctx,True,False)
    times['MULTI_'+str(count)]=float(np.median(tt)*1000)
tt=[]
for i in range(3):
    ck.invalidate(b);t=time.perf_counter();ck.evaluate(b,ctx,True,False);tt.append(time.perf_counter()-t)
rebuild=float(np.median(tt)*1000)
t=time.perf_counter();assert bpy.ops.ck.rebuild_weights('EXEC_DEFAULT')=={'FINISHED'};reweight=time.perf_counter()-t
# Actual process high-water RSS, includes Blender runtime, not just Python arrays
stats=dict(controls=len(ids),total_controls=len(d['controls']),verts=len(a),register_seconds=register_seconds,evaluate_ms=times,rebuild_ms=rebuild,reweight_seconds=reweight,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
pathlib.Path(out+'.json').write_text(json.dumps(stats));np.savez_compressed(out+'.npz',results=np.array(results))
print('PERF_PASS',json.dumps(stats),flush=True)
character_kit.unregister()
