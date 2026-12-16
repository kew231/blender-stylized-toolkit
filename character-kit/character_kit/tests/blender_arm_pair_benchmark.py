import bpy,sys,pathlib,json,numpy as np
from mathutils import Matrix,Vector
root,fixture,out=sys.argv[sys.argv.index('--')+1:][:3];sys.path.insert(0,root)
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.wizard_auto_focus=False;s.mirror_move=False
with np.load(fixture) as f:a=f['base'];orig=f['original'];faces=f['faces'];points=dict(zip(f['keys'],f['points']))
m=bpy.data.meshes.new('fixture');m.from_pydata(a.tolist(),[],faces.tolist());m.update()
o=bpy.data.objects.new('fixture',m);ctx.scene.collection.objects.link(o);ck.activate(ctx,o);assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.adaptive_weights=True;s.arm_support_enabled=True;s.guided=False
for region in ('SHOULDER','ELBOW','WRIST','HAND'):
    s.region=region;s.kind=ck.wizard.SPECS[region][7];s.radius=ck.wizard.SPECS[region][6];s.make_pair=True
    g=ck.get_cache(b);pt=points['1:'+region];ck.register_point(ctx,b,pt,[int(np.argmin(np.linalg.norm(g['base']-pt,axis=1)))],geometry=g,defer=True)
c=ck.get_cache(b);d=c['d'];a=c['base'];diag=c['diag']
cid=next(i for i,v in d['controls'].items() if ck.region_of(v)=='ELBOW' and v['rest'][0][3]>0)
pair=d['controls'][cid]['pair'];assert pair
span=float(np.max(orig[:,0])*.79);rest=Matrix(d['controls'][cid]['rest']);s.mirror_move=True
ck.select_control(ctx,b,cid);ck.evaluate(b,ctx,True,True)
rows=[]
for factor in (.05,.10,.18):
    mat=rest.copy();mat.translation.x+=span*factor
    ck.set_local(c['handles'][cid],b,mat);r=ck.evaluate(b,ctx,True,True)
    assert r is not None
    moved=r-a;dist=np.abs(orig[:,0])>np.max(orig[:,0])*.21+span*.63
    support=(moved[:,0]*np.sign(orig[:,0]))/(span*factor)
    rows.append(dict(factor=factor,distal_min=float(support[dist].min()),distal_mean=float(support[dist].mean()),symmetry_error=float(abs((ck.local_matrix(c['handles'][pair],b).translation.x-Matrix(d['controls'][pair]['rest']).translation.x)+span*factor))))
    if factor==.18:np.savez(out+'.npz',base=a,result=r,edges=np.array(c['edges']),weights=c['weights'][cid]+c['weights'][pair],rest=np.array(d['controls'][cid]['rest']),move=np.array([span*factor,0,0]))
    ck.set_local(c['handles'][cid],b,rest);ck.evaluate(b,ctx,True,True)
pathlib.Path(out+'.json').write_text(json.dumps(rows));print('PAIR_MOVEMENT_PASS',rows)
character_kit.unregister()
