"""High-density derivatives, not independent source models."""
import bpy,sys,pathlib,numpy as np,json,time,traceback
from mathutils import Matrix
sys.path.insert(0,str(pathlib.Path.cwd()/'character-kit'))
import character_kit
from character_kit import addon as ck
source=pathlib.Path(sys.argv[sys.argv.index('--')+1])
bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False)
fixtures=[]
for name,level in [('GEO-body_male_stylized',1),('GEO-head_stylized',2)]:
    ob=bpy.data.objects[name];head=name.startswith('GEO-head')
    a=np.array([tuple(ob.matrix_world @ v.co) for v in ob.data.vertices])
    eyes=[o for o in bpy.data.objects if o.type=='MESH' and o.name.startswith(name+'.') and ('eye.' in o.name or 'sclera.' in o.name)]
    ey=np.mean([np.mean([tuple(o.matrix_world @ v.co) for v in o.data.vertices],axis=0) for o in eyes],axis=0)
    front=1 if ey[1]>np.median(a[a[:,2]>a[:,2].max()-.18*np.ptp(a[:,2]),1]) else -1
    h=np.ptp(a[:,2]);frac=float(np.clip((a[:,2].max()-ey[2])/(.42*h),.45 if head else .14,1. if head else .32))
    origin=np.array([.5*(a[:,0].min()+a[:,0].max()),.5*(a[:,1].min()+a[:,1].max()),a[:,2].min()])
    factor=(.35 if head else 1.75)/h
    eye_fixtures=[(o.name,(np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices])-origin)*factor,[tuple(p.vertices) for p in o.data.polygons]) for o in eyes]
    a=(a-origin)*factor
    fixtures.append((name,a,[tuple(p.vertices) for p in ob.data.polygons],head,front,frac,level,eye_fixtures))
bpy.ops.wm.read_factory_settings(use_empty=True);character_kit.register()
out=pathlib.Path('multi-results');out.mkdir(exist_ok=True);report=[]
for name,a,faces,head,front,frac,level,eye_fixtures in fixtures:
    row={'source':name,'subdivision':'SIMPLE','levels':level,'source_vertices':len(a)}
    try:
        for ob in list(bpy.data.objects):bpy.data.objects.remove(ob,do_unlink=True)
        ck.invalidate();ctx=bpy.context;s=ctx.scene.ck;s.body=None;s.wizard_index=-1;s.live=False;s.hide_source=False;s.wizard_auto_focus=False;s.mirror_move=False;s.wizard_head_only=head;s.wizard_front='NEG' if front==-1 else 'POS';s.wizard_head_fraction=.20 if head else frac;s.wizard_bust_fraction=frac if head else 1.
        me=bpy.data.meshes.new(name);me.from_pydata(a.tolist(),[],faces);me.update()
        ob=bpy.data.objects.new(name,me);ctx.scene.collection.objects.link(ob);ck.activate(ctx,ob)
        mod=ob.modifiers.new('Density test subdivision','SUBSURF');mod.subdivision_type='SIMPLE';mod.levels=level;mod.render_levels=level
        bpy.ops.object.modifier_apply(modifier=mod.name)
        row['vertices']=len(ob.data.vertices);assert row['vertices']>=45000
        start=time.perf_counter()
        assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body;s.wizard_profile='QUICK_FACE' if head else 'FULL'
        assert bpy.ops.ck.center_plane('EXEC_DEFAULT',automatic=True)=={'FINISHED'}
        assert bpy.ops.ck.wizard_start()=={'FINISHED'}
        while s.wizard_index>=0:
            allowed={'CHIN','JAW','CHEEK','ORBIT','NOSE','MOUTH','MOUTH_CENTER','BROW'}
            if not head:allowed|={'HEAD','NECK','SHOULDER','WAIST','PELVIS_VOLUME','ELBOW','WRIST','HAND','KNEE','ANKLE','FOOT'}
            if s.region not in allowed:
                assert bpy.ops.ck.wizard_next(skip=True)=={'FINISHED'};continue
            assert bpy.ops.ck.wizard_next()=={'FINISHED'}
        d=ck.meta(b);d.update(morph_engine='ADAPTIVE',strain_guard=True,detail_follow=True,surface_frame=True,physical_volume=False,collision_repair=True,face_polish=True);ck.put(b,d)
        c=ck.get_cache(b);a=c['base'].copy();orig={k:Matrix(v['rest']) for k,v in c['d']['controls'].items()}
        row['registration_seconds']=time.perf_counter()-start
        row['triangles']=len(c['triangles'])
        assert row['triangles']<=ck.mesh_audit.MAX_TRIANGLES
        start=time.perf_counter();assert bpy.ops.ck.face_profile('EXEC_DEFAULT',profile='STYLIZED',strength=.65)=={'FINISHED'}
        c=ck.get_cache(b);x=c['result'].copy();row['profile_seconds']=time.perf_counter()-start
        assert np.isfinite(x).all() and np.max(np.linalg.norm(x-a,axis=1))>.0001
        local=ck.overlap_query(c);full=ck.overlap_query(c,True);assert local(x)==full(x)==set()
        times=[]
        for f in (.91,.94,.97):
            v=a+(x-a)*f;start=time.perf_counter();p=local(v);ms1=(time.perf_counter()-start)*1000;start=time.perf_counter();q=full(v);ms2=(time.perf_counter()-start)*1000
            assert p==q;times.append([ms1,ms2])
        row['overlap_local_ms']=float(np.median(np.array(times)[:,0]));row['overlap_full_ms']=float(np.median(np.array(times)[:,1]))
        for k,h in c['handles'].items():ck.set_local(h,b,orig[k])
        ctx.view_layer.update();reset=ck.evaluate(b,ctx,True,False);row['reset_error']=float(np.max(np.abs(reset-a)));assert row['reset_error']<1e-6
        start=time.perf_counter()
        assert bpy.ops.ck.face_silhouette('EXEC_DEFAULT',name='DenseSilhouette',jaw=-20,cheek=8,upper=8,length=-8)=={'FINISHED'}
        y=ck.key_coords(b.data.shape_keys.key_blocks['DenseSilhouette']);row['silhouette_seconds']=time.perf_counter()-start
        row['silhouette_max_mm']=float(np.max(np.linalg.norm(y-a,axis=1))*1000)
        assert row['silhouette_max_mm']>3 and not ck.overlap_query(ck.get_cache(b),True)(y)
        if not head:
            row['body_detail']={}
            for region in ('TORSO','UPPER_ARM','FOREARM','THIGH','CALF'):
                start=time.perf_counter()
                assert bpy.ops.ck.body_detail_shape('EXEC_DEFAULT',name='Dense_'+region,region=region,amount=15)=={'FINISHED'}
                c=ck.get_cache(b);key=b.data.shape_keys.key_blocks['Dense_'+region];y=ck.key_coords(key)
                assert not ck.overlap_query(c,True)(y)
                row['body_detail'][region]=dict(c['body_detail_metrics'],seconds=time.perf_counter()-start)
        if not head:
            row['large_body']={}
            for preset,params in [('ATHLETIC',dict(shoulder=35,chest=30,waist=-25,hip=10,depth=20,arm_radius=30,leg_radius=25,upper_arm=10,forearm=5,thigh=15,calf=15,torso=-10,neck=5)),('STOCKY',dict(shoulder=25,chest=35,waist=40,hip=30,depth=35,arm_radius=35,leg_radius=35,upper_arm=-20,forearm=-15,thigh=-30,calf=-25,torso=15,neck=-10))]:
                start=time.perf_counter();assert bpy.ops.ck.large_body('EXEC_DEFAULT',name='DenseLarge_'+preset,**params)=={'FINISHED'}
                c=ck.get_cache(b);y=ck.key_coords(b.data.shape_keys.key_blocks['DenseLarge_'+preset])
                row['large_body'][preset]=dict(c['large_body_metrics'],seconds=time.perf_counter()-start)
                for u in ck.large_body_quality.SAMPLES:assert not ck.overlap_query(c,True)(a+(y-a)*u)
        for eye_name,ep,ef in eye_fixtures:
            center,radius,res=ck.eye.sphere_proxy(ep)
            gap=np.abs(np.linalg.norm(a-center,axis=1)/radius-1)
            near=np.flatnonzero((gap<.20)&(front*(a[:,1]-center[1])>radius*.1))
            angle=np.arctan2(a[near,2]-center[2],a[near,0]-center[0])
            rim=[]
            for lo in np.linspace(-np.pi,np.pi,12,endpoint=False):
                ids=near[(angle>=lo)&(angle<lo+np.pi/6)]
                if len(ids):rim.append(int(ids[np.argmin(gap[ids])]))
            assert len(rim)>=10
            # Socket anchors represent surrounding orbital skin, not the next
            # subdivided vertex on the deforming lid. Require physical spacing.
            dist=np.min(np.linalg.norm(a[:,None,:]-a[rim][None,:,:],axis=2),axis=1)/radius
            rad=np.linalg.norm(a-center,axis=1)/radius
            candidates=np.flatnonzero((dist>=.20)&(rad<1.65)&(front*(a[:,1]-center[1])>-.25*radius))
            ang=np.arctan2(a[candidates,2]-center[2],a[candidates,0]-center[0])
            anchors=[]
            for lo in np.linspace(-np.pi,np.pi,12,endpoint=False):
                ids=candidates[(ang>=lo)&(ang<lo+np.pi/6)]
                if len(ids):anchors.append(int(ids[np.argmin(np.abs(dist[ids]-.40)+.15*np.abs(rad[ids]-1.25))]))
            assert len(anchors)>=6
            print('CK_DENSE_EYE_ANCHORS',eye_name,'min_radius_fraction',float(dist[anchors].min()),flush=True)
            em=bpy.data.meshes.new(eye_name);em.from_pydata(ep.tolist(),[],ef);em.update()
            eo=bpy.data.objects.new(eye_name,em);ctx.scene.collection.objects.link(eo)
            pid=ck.add_part(ctx,b,eo,anchors,eye_name,'EYE_SCALE')
            for v in b.data.vertices:v.select=v.index in rim
            assert bpy.ops.ck.eye_rim('EXEC_DEFAULT',surface=True)=={'FINISHED'}
        start=time.perf_counter()
        assert bpy.ops.ck.eye_detail_shape('EXEC_DEFAULT',name='DenseEyeDetail',width=10,upper=15,lower=5,tilt=4)=={'FINISHED'}
        c=ck.get_cache(b);key=b.data.shape_keys.key_blocks['DenseEyeDetail'];y=ck.key_coords(key)
        assert not ck.overlap_query(c,True)(y)
        row['eye_detail']=dict(c['eye_detail_metrics'],seconds=time.perf_counter()-start)
        key.value=1;ck.evaluate(b,ctx,True,False)
        np.testing.assert_allclose(ck.get_cache(b)['visible'],y,atol=1e-7,rtol=0)
        key.value=0;ck.evaluate(b,ctx,True,False)
        np.testing.assert_array_equal(ck.basis(b),a)
        row['pass']=True
    except Exception as ex:
        row['pass']=False;row['error']=repr(ex);traceback.print_exc()
    report.append(row);print('CK_DENSE_ASSET '+json.dumps(row),flush=True)
    (out/'dense_report.json').write_text(json.dumps(report,indent=2))
assert all(r['pass'] for r in report)
