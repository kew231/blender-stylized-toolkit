import bpy,sys,numpy as np,json,pathlib,time
from mathutils import Matrix,Vector
root,file,output=sys.argv[sys.argv.index('--')+1:]
sys.path.insert(0,root)
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck
s.live=False;s.wizard_auto_focus=False;s.hide_source=False
f=np.load(file,allow_pickle=True);a=f['base'];faces=f['faces']
mesh=bpy.data.meshes.new('Fixture');mesh.from_pydata(a.tolist(),[],[tuple(x) for x in faces]);mesh.update()
source=bpy.data.objects.new('Fixture',mesh);ctx.scene.collection.objects.link(source);ck.activate(ctx,source)
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_head_only=False;s.wizard_profile='FULL'
assert bpy.ops.ck.center_plane('EXEC_DEFAULT',automatic=True)=={'FINISHED'}
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
while s.wizard_index>=0:
    try:r=bpy.ops.ck.wizard_next()
    except RuntimeError as exc:
        if not s.make_pair:raise
        s.make_pair=False;r=bpy.ops.ck.wizard_next()
    assert r=={'FINISHED'}
s.mirror_move=False
assert bpy.ops.ck.detail_link('EXEC_DEFAULT',mode='ADAPTIVE')=={'FINISHED'}
s.detail_scope='ALL';s.detail_density='HIGH'
assert bpy.ops.ck.generate_detail('EXEC_DEFAULT')=={'FINISHED'}
c=ck.get_cache(b);d=c['d'];base=c['base'];h=c['handles'];H=np.ptp(base[:,2]);rows=[]
e=np.asarray(c['edges'],int);t=np.asarray(c['triangles'],int);diag=c['diag']
lens=np.linalg.norm(base[e[:,1]]-base[e[:,0]],axis=1);q=base[t];area=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
valid=lens>diag*1e-6;validt=area>diag*diag*1e-10
# All tested controls are kept at neutral except explicitly listed active ones.
rest={k:np.asarray(v['rest'],float) for k,v in d['controls'].items()}
z=(base[:,2]-base[:,2].min())/H
x=(base[:,0]-d['plane'])/H
names={'SHOULDER','ELBOW','WRIST','HAND','NECK','KNEE','ANKLE','FOOT','CHIN','JAW','CHEEK','MOUTH','NOSE','ORBIT','EAR','BROW','WAIST','CHEST_VOLUME'}
def reset(ids):
    for i in ids:ck.set_local(h[i],b,rest[i])
    r=ck.evaluate(b,ctx,True,False)
    assert np.max(np.abs(r-base))<1e-6
def run(case,ids,mats,region,label,side,method,transfer_ids=None,move=None):
    for k,m in zip(ids,mats):ck.set_local(h[k],b,m)
    start=time.perf_counter()
    try:
        r=ck.evaluate(b,ctx,True,False)
        if ck.VERSION=='0.4.2' and case in {'translation','scale','rotation'}:assert c.get('adaptive_field') is not None
        elapsed=(time.perf_counter()-start)*1000
        delta=r-base
        l=np.linalg.norm(r[e[:,1]]-r[e[:,0]],axis=1)[valid]/lens[valid]
        q=r[t];ar=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)[validt]/area[validt]
        trans=None
        if transfer_ids is not None and len(transfer_ids):trans=float(np.mean(delta[transfer_ids]@move/np.dot(move,move)))
        opp=None
        if region in {'KNEE','ANKLE','FOOT','SHOULDER','ELBOW','WRIST','HAND'}:opp=float(np.max(np.linalg.norm(delta[side*x<-.012],axis=1),initial=0.))/H
        rows.append(dict(case=case,region=region,label=label,side=side,method=method,transfer=trans,opposite=opp,edge_max=float(l.max()),area_low=int(np.sum(ar<.25)),edge_bad=int(np.sum((l>2)|(l<.35))),area_bad=int(np.sum((ar>4)|(ar<.25))),factor=c.get('strain_factor',1.),local=c.get('strain_local',False),ms=elapsed,success=True))
    except Exception as exc:rows.append(dict(case=case,region=region,label=label,side=side,method=method,success=False,error=str(exc)))
    reset(ids)
for cid,info in d['controls'].items():
    reg=info.get('region')
    if reg not in names:continue
    side=1 if rest[cid][0,3]>d['plane'] else -1
    for axis,factor in [(0,1.),(1,1.5)]:
        amt=H*(.015 if reg in {'SHOULDER','ELBOW','WRIST','HAND','NECK','KNEE','ANKLE','FOOT','WAIST','CHEST_VOLUME'} else .007)*factor
        move=np.eye(3)[axis]*amt*(side if axis==0 and info.get('pair') else 1)
        m=rest[cid].copy();m[:3,3]+=move
        distal=None
        if reg in {'SHOULDER','ELBOW','WRIST','HAND'}:distal=f['distal_pos' if side==1 else 'distal_neg']
        elif reg in {'KNEE','ANKLE','FOOT'}:distal=np.flatnonzero((z<.025)&(side*x>.012))
        elif reg=='NECK':distal=np.flatnonzero((z>.9)&(np.abs(x)<.1))
        run('single_'+str(axis),[cid],[m],reg,info['label'],side,info.get('weight_method'),distal,move)
# Mixed face moves including transport of a generated pivot under rotation/scale.
details=[(k,v) for k,v in d['controls'].items() if v.get('detail_group')=='FACE']
for k,v in details[:12]:
    related=[i for i in v.get('detail_anchors',[]) if i in rest]
    if not related:continue
    i=related[0];m=rest[i].copy();m[0,3]+=H*.008
    for kind in ('translation','scale','rotation'):
        n=rest[k].copy()
        if kind=='translation':n[1,3]+=H*.004
        elif kind=='scale':n[:3,:3]=1.08*n[:3,:3]
        else:n[:3,:3]=np.asarray(Matrix.Rotation(.12,3,'Z'))@n[:3,:3]
        run(kind,[i,k],[m,n],v.get('detail_group'),v['label'],int(v.get('weight_side') or 0),None)
pathlib.Path(output).write_text(json.dumps(dict(file=file,rows=rows,detail=sum(bool(v.get('detail_key')) for v in d['controls'].values()),contour=sum(v.get('detail_group')=='FACE' for v in d['controls'].values()),vertices=len(base)),ensure_ascii=False))
print('BENCH_PASS',len(rows),flush=True)
character_kit.unregister()
