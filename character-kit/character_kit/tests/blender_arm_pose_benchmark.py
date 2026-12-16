"""Actual Blender pose-specific displacement benchmark, synthetic poses of two test meshes."""
import bpy,sys,pathlib,json,numpy as np,time
from mathutils import Matrix,Vector
root,output,fixture_dir=sys.argv[sys.argv.index('--')+1:][:3]
sys.path.insert(0,root)
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck
s.live=False;s.wizard_auto_focus=False;s.hide_source=True;s.mirror_move=False
rows=[];reg=[];start=time.perf_counter()
for file in sorted(pathlib.Path(fixture_dir).glob((sys.argv[sys.argv.index('--')+4] if len(sys.argv)>sys.argv.index('--')+4 else '*')+'.npz')):
    model,ang,bend=file.stem.split('_');ang=int(ang);bend=int(bend)
    for o in list(bpy.data.objects):bpy.data.objects.remove(o,do_unlink=True)
    ck.invalidate();s.body=None;s.control_group='';s.control_filter='ALL';s.section='SETUP'
    with np.load(file) as f:
        a=f['base'].astype(float);orig=f['original'];edges=f['edges'];faces=f['faces'];points=dict(zip(f['keys'],f['points']))
    mesh=bpy.data.meshes.new('fixture');mesh.from_pydata(a.tolist(),[],faces.tolist());mesh.update()
    source=bpy.data.objects.new('fixture',mesh);ctx.scene.collection.objects.link(source);ck.activate(ctx,source)
    assert bpy.ops.ck.register_model()=={'FINISHED'}
    b=s.body;c=ck.get_cache(b);a=c['base'].copy()
    s.make_pair=True;s.adaptive_weights=True;s.arm_support_enabled=True;s.guided=False;s.plane=0;s.mirror_tol=.1;s.blend_mode='DIRECT'
    # Same true joint positions (transformed neutral T-pose pivots), in both versions.
    for region in ('SHOULDER','ELBOW','WRIST','HAND'):
        s.region=region;s.radius=ck.wizard.SPECS[region][6];s.kind=ck.wizard.SPECS[region][7];s.hardness=.15;s.make_pair=True
        point=points['1:'+region];g=ck.get_cache(b);seed=int(np.argmin(np.linalg.norm(g['base']-point,axis=1)))
        ck.register_point(ctx,b,point,[seed],geometry=g,defer=True)
    c=ck.get_cache(b);d=c['d'];diag=c['diag'];i,j=np.array(c['edges']).T
    edge_len=np.linalg.norm(a[i]-a[j],axis=1);valid=edge_len>diag*1e-6
    x0=np.abs(orig[:,0]);tip=abs(orig[:,0]).max();rootx=tip*.21;span=tip-rootx
    pairs=ck.landmark_weights.seam_pairs(a,c['faces'],diag*2e-6)
    detected={side:ck.arm_profile(c,0,side) is not None for side in (-1,1)}
    reg.append(dict(model=model,angle=ang,bend=bend,detected=detected,control_count=len(d['controls'])))
    for cid,info in d['controls'].items():
        region=ck.region_of(info);rest=Matrix(info['rest']);side=1 if rest.translation.x>0 else -1
        frac={'SHOULDER':0.,'ELBOW':.43,'WRIST':.65,'HAND':.82}[region]
        dist=(side*orig[:,0]>=rootx+span*(frac+(.05 if region=='HAND' else .20)))
        assert dist.sum()>10
        body=x0<rootx*.70;opp=side*a[:,0]<=0
        for direction in ('OUTWARD','UP','AXIAL'):
            if direction=='OUTWARD':v=np.array([side,0,0.])
            elif direction=='UP':v=np.array([0.,0.,1.])
            else:
                v=points[str(side)+':HAND']-points[str(side)+':SHOULDER'];v/=np.linalg.norm(v)
            for factor in (.05,.10,.18):
                move=v*(span*factor);mat=rest.copy();mat.translation+=Vector(move)
                ck.set_local(c['handles'][cid],b,mat)
                rejected=False
                try:
                    result=ck.evaluate(b,ctx,True,False)
                    assert result is not None
                    np.testing.assert_allclose(ck.key_coords(b.data.shape_keys.key_blocks[ck.KEY]),result,atol=3e-7)
                except ValueError:
                    rejected=True;cur={k:ck.arr(ck.local_matrix(o,b)) for k,o in c['handles'].items()}
                    result=ck.core.deform_prepared(a,cur,c['prepared'],d.get('blend_mode','DIRECT'))
                delta=result-a;mag=np.linalg.norm(delta,axis=1);support=(delta@v)/(span*factor)
                affected=valid&((mag[i]>1e-8)|(mag[j]>1e-8))
                strain=np.abs(np.linalg.norm(result[i]-result[j],axis=1)/np.maximum(edge_len,1e-15)-1)
                seam=np.linalg.norm(delta[pairs[:,0]]-delta[pairs[:,1]],axis=1)
                rows.append(dict(model=model,angle=ang,bend=bend,region=region,side=side,direction=direction,factor=factor,
                    rejected=rejected,distal_mean=float(support[dist].mean()),distal_min=float(support[dist].min()),
                    distal_p05=float(np.percentile(support[dist],5)),distal_std=float(support[dist].std()),
                    torso_max=float(mag[body].max()/(span*factor)),opposite_max=float(mag[opp].max()),
                    p95=float(np.percentile(strain[affected],95)) if affected.any() else 0,
                    max_strain=float(strain[affected].max()) if affected.any() else 0,
                    matched_seam_count=int((seam>diag*1e-5).sum()),affected=int((mag>1e-8).sum())))
                # Real deformed coordinates for a front-view comparison.
                if model=='fem' and ang==55 and bend==0 and region=='ELBOW' and side==1 and direction=='OUTWARD' and factor==.18:
                    np.savez(output+'.example.npz',base=a,result=result,edges=np.column_stack([i,j]),weights=c['weights'][cid],rest=np.array(info['rest']),move=move,rejected=rejected)
                ck.set_local(c['handles'][cid],b,rest)
                assert np.max(np.abs(ck.evaluate(b,ctx,True,False)-a))<1e-6
    print('POSE_PASS',file.stem,len(rows),detected,flush=True)
    pathlib.Path(output).write_text(json.dumps({'rows':rows,'registration':reg,'seconds':time.perf_counter()-start},ensure_ascii=False))
character_kit.unregister()
print('ALL_POSE_BENCH_PASS',len(rows),flush=True)
