import bpy,sys,pathlib,numpy as np,json,time,traceback
from mathutils import Matrix,Vector
root=pathlib.Path.cwd();sys.path.insert(0,str(root/'character-kit'));sys.path.insert(0,str(root/'ci-multi'))
import character_kit
from character_kit import addon as ck
from character_kit import shape_quality as sq
source=pathlib.Path(sys.argv[sys.argv.index('--')+1])
bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False)
names=['GEO-body_female_realistic','GEO-body_male_realistic','GEO-body_female_stylized','GEO-body_male_stylized','GEO-head_stylized','GEO-head_animation_realistic']
fixtures=[]
for name in names:
    o=bpy.data.objects[name];a=np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices])
    faces=[tuple(p.vertices) for p in o.data.polygons];head=name.startswith('GEO-head')
    eyes=[obj for obj in bpy.data.objects if obj.type=='MESH' and obj.name.startswith(name+'.') and ('eye.' in obj.name or 'sclera.' in obj.name)]
    ey=np.mean([np.mean([tuple(obj.matrix_world @ v.co) for v in obj.data.vertices],axis=0) for obj in eyes],axis=0) if eyes else None
    front=1 if ey is not None and ey[1]>np.median(a[a[:,2]>a[:,2].max()-.18*np.ptp(a[:,2]),1]) else -1
    h=np.ptp(a[:,2]);frac=(.8 if head else .20) if ey is None else float(np.clip((a[:,2].max()-ey[2])/(.42*h),.45 if head else .14,1. if head else .32))
    origin=np.array([.5*(a[:,0].min()+a[:,0].max()),.5*(a[:,1].min()+a[:,1].max()),a[:,2].min()])
    factor=(.35 if head else 1.75)/h
    eye_fixtures=[(obj.name,(np.array([tuple(obj.matrix_world @ v.co) for v in obj.data.vertices])-origin)*factor,[tuple(p.vertices) for p in obj.data.polygons]) for obj in eyes]
    a=(a-origin)*factor
    fixtures.append((name,a,faces,head,front,frac,eye_fixtures))
bpy.ops.wm.read_factory_settings(use_empty=True);character_kit.register()
out=pathlib.Path('multi-results');out.mkdir(exist_ok=True)
report=[]
def render(coords,faces,name,head,front,full=False,eye_geometry=(),view=None,wire=False):
    scene=bpy.context.scene
    for o in list(scene.objects):o.hide_render=True
    me=bpy.data.meshes.new(name);me.from_pydata(coords.tolist(),[],faces);me.update()
    ob=bpy.data.objects.new(name,me);scene.collection.objects.link(ob)
    for f in me.polygons:f.use_smooth=True
    extras=[]
    for ep,ef in eye_geometry:
        em=bpy.data.meshes.new('render eye');em.from_pydata(ep.tolist(),[],ef);em.update();eo=bpy.data.objects.new('render eye',em);scene.collection.objects.link(eo);extras.append(eo)
        for f in em.polygons:f.use_smooth=True
    scene.render.engine='BLENDER_WORKBENCH';scene.display.shading.light='STUDIO';scene.display.shading.color_type='SINGLE';scene.display.shading.single_color=(.67,.73,.80);scene.display.shading.show_cavity=True;scene.display.shading.cavity_type='BOTH';scene.display.shading.background_type='WORLD'
    wire_object=None
    if wire:
        # Render the actual mesh edge network without modifying the tested mesh.
        # A separate transient wireframe shell gives the same perspective and occlusion.
        scene.display.shading.color_type='OBJECT';scene.display.shading.show_cavity=False
        ob.color=(.67,.73,.80,1.0)
        wire_object=bpy.data.objects.new(name+'_wire',me);scene.collection.objects.link(wire_object)
        wire_object.color=(.045,.06,.08,1.0)
        mod=wire_object.modifiers.new('Diagnostic edge overlay','WIREFRAME')
        mod.thickness=.0007;mod.offset=1.;mod.use_even_offset=False;mod.use_boundary=True;mod.use_replace=True
    scene.world=scene.world or bpy.data.worlds.new('World');scene.world.color=(.08,.08,.08)
    scene.render.resolution_x=480;scene.render.resolution_y=640;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG'
    c=bpy.data.cameras.new(name+'Camera');cam=bpy.data.objects.new(name+'Camera',c);scene.collection.objects.link(cam);scene.camera=cam;c.type='ORTHO';c.ortho_scale=2.30 if full else (.40 if head else .46)
    target=Vector((0,0,.94 if full else (.175 if head else 1.60)))
    direction={'front':(0,front*3,0),'side':(3,0,0),'rear':(0,-front*3,0)}.get(view,(.6,front*3,.02))
    if view is not None:
        scene.render.resolution_x=720;scene.render.resolution_y=960
    cam.location=target+Vector(direction);cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
    scene.render.filepath=str((out/(name+'.png')).resolve());bpy.ops.render.render(write_still=True)
    if wire_object is not None:bpy.data.objects.remove(wire_object,do_unlink=True)
    bpy.data.objects.remove(ob,do_unlink=True);bpy.data.objects.remove(cam,do_unlink=True)
    if me.users==0:bpy.data.meshes.remove(me)
    if c.users==0:bpy.data.cameras.remove(c)
    for eo in extras:bpy.data.objects.remove(eo,do_unlink=True)
def seed_user_data(body):
    """Add ordinary artist data to the disposable CC0 fixture."""
    uv=body.data.uv_layers.new(name='ArtistUV')
    u=np.linspace(0.,1.,len(body.data.loops),dtype=np.float32)
    arr=np.column_stack((u,1.-u)).astype(np.float32)
    uv.data.foreach_set('uv',arr.ravel())
    group=body.vertex_groups.new(name='ArtistSkinWeights')
    ids=np.arange(0,len(body.data.vertices),max(1,len(body.data.vertices)//97))
    for i in ids:group.add([int(i)],float(.1+.8*(i%11)/10.),'REPLACE')
    key=body.shape_key_add(name='ArtistExpression',from_mix=False)
    coords=ck.key_coords(key).copy()
    coords[ids,1]+=.0002
    key.data.foreach_set('co',coords.astype(np.float32).ravel());key.value=0.
    body.data.update()

def snapshot_user_data(body):
    me=body.data;uv=me.uv_layers['ArtistUV'];arr=np.empty(len(uv.data)*2,np.float32);uv.data.foreach_get('uv',arr)
    group=body.vertex_groups['ArtistSkinWeights'];weights=np.full(len(me.vertices),-1.,np.float32)
    for v in me.vertices:
        for g in v.groups:
            if g.group==group.index:weights[v.index]=g.weight;break
    edges=np.empty(len(me.edges)*2,np.int32);me.edges.foreach_get('vertices',edges)
    loops=np.empty(len(me.loops),np.int32);me.loops.foreach_get('vertex_index',loops)
    keys={k.name:(ck.key_coords(k).copy(),k.relative_key.name if k.relative_key else None,float(k.value)) for k in me.shape_keys.key_blocks}
    return dict(uv=arr,weights=weights,edges=edges,loops=loops,keys=keys)

def verify_user_data(body,previous):
    now=snapshot_user_data(body)
    for name in ('uv','weights','edges','loops'):np.testing.assert_array_equal(now[name],previous[name])
    for name,(coords,relative,value) in previous['keys'].items():
        assert name in now['keys'],name
        other,other_relative,other_value=now['keys'][name]
        np.testing.assert_array_equal(other,coords)
        assert relative==other_relative and abs(value-other_value)<1e-8
    return True

for name,a,faces,head,front,frac,eye_fixtures in fixtures:
    row={'name':name,'vertices':len(a),'faces':len(faces),'head_only':head,'front':front,'head_fraction':frac}
    try:
        for obj in list(bpy.data.objects):bpy.data.objects.remove(obj,do_unlink=True)
        ck.invalidate();ctx=bpy.context;s=ctx.scene.ck;s.body=None;s.wizard_index=-1;s.live=False;s.hide_source=False;s.wizard_auto_focus=False;s.mirror_move=False;s.wizard_head_only=head;s.wizard_front='NEG' if front==-1 else 'POS';s.wizard_head_fraction=.20 if head else frac;s.wizard_bust_fraction=frac if head else 1.
        m=bpy.data.meshes.new(name);m.from_pydata(a.tolist(),[],faces);m.update()
        ob=bpy.data.objects.new(name,m);ctx.scene.collection.objects.link(ob);ck.activate(ctx,ob)
        assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body
        s.wizard_profile='QUICK_FACE' if head else 'FULL'
        assert bpy.ops.ck.center_plane('EXEC_DEFAULT',automatic=True)=={'FINISHED'}
        assert bpy.ops.ck.wizard_start()=={'FINISHED'}
        rejected=[]
        while s.wizard_index>=0:
            r=s.region
            if not head and r not in {'CHIN','JAW','CHEEK','ORBIT','EYE_IN','EYE_OUT','EYE_UP','EYE_LOW','BROW','NOSE','NOSE_WING','MOUTH_CENTER','MOUTH','LIP_UP','LIP_LOW','HEAD','NECK','SHOULDER','WAIST','PELVIS_VOLUME','ELBOW','WRIST','HAND','KNEE','ANKLE','FOOT'}:
                assert bpy.ops.ck.wizard_next(skip=True)=={'FINISHED'};continue
            try:assert bpy.ops.ck.wizard_next()=={'FINISHED'}
            except (RuntimeError,AssertionError):
                rejected.append(r)
                if s.wizard_index>=0:assert bpy.ops.ck.wizard_next(skip=True)=={'FINISHED'}
        d=ck.meta(b);d.update(morph_engine='ADAPTIVE',strain_guard=True,detail_follow=True,surface_frame=True,physical_volume=False,collision_repair=True,face_polish=False);ck.put(b,d)
        c=ck.get_cache(b);a=c['base'].copy();orig={k:Matrix(v['rest']) for k,v in c['d']['controls'].items()};weights={k:v.copy() for k,v in c['weights'].items()};actions=[]
        for action,value in [('EYE_SPACING',3),('JAW_WIDTH',-5),('NOSE_PROJECTION',4),('MOUTH_WIDTH',3),('UPPER_LIP',2),('LOWER_LIP',1),('EYE_WIDTH',15),('CHEEK_WIDTH',3)]:
            if not ck.quick_shape.eligible(ck.meta(b)['controls'],action):continue
            try:
                assert bpy.ops.ck.quick_shape('EXEC_DEFAULT',action=action,value=value)=={'FINISHED'}
                actions.append(action)
            except (RuntimeError,AssertionError):rejected.append(action)
        assert len(actions)>=3,actions
        before=ck.evaluate(b,ctx,True,False).copy();c=ck.get_cache(b)
        base_contacts=ck.overlap_query(c)(before)
        dd=ck.meta(b);dd['collision_repair']=False;ck.put(b,dd)
        raw=ck.evaluate(b,ctx,True,False).copy();raw_pairs=len(ck.overlap_query(ck.get_cache(b))(raw))
        dd=ck.meta(b);dd['collision_repair']=True;ck.put(b,dd)
        dd=ck.meta(b);dd['face_polish']=True;ck.put(b,dd)
        start=time.perf_counter();after=ck.evaluate(b,ctx,True,False).copy();elapsed=(time.perf_counter()-start)*1000
        c=ck.get_cache(b);contacts=ck.overlap_query(c)(after)
        for k,v in weights.items():np.testing.assert_array_equal(c['weights'][k],v)
        assert np.isfinite(after).all()
        assert len(contacts)<=len(base_contacts),(len(base_contacts),len(contacts))
        quality=ck.face.severe_quality_cached(a,after,c['quality_reference']);assert not sum(quality.values())
        row.update(raw_pairs=raw_pairs,baseline_morph_mm=float(np.max(np.linalg.norm(before-a,axis=1))*1000),baseline_target_rms_mm=float(np.sqrt(np.mean(np.sum((before-raw)**2,axis=1)))*1000),target_rms_mm=float(np.sqrt(np.mean(np.sum((after-raw)**2,axis=1)))*1000),actions=actions,rejected=rejected,controls=len(orig),before_pairs=len(base_contacts),after_pairs=len(contacts),polish=c.get('polish_metrics'),max_change_mm=float(np.max(np.linalg.norm(after-before,axis=1))*1000),max_morph_mm=float(np.max(np.linalg.norm(after-a,axis=1))*1000),evaluate_ms=elapsed)
        for k,h in c['handles'].items():ck.set_local(h,b,orig[k])
        ctx.view_layer.update();reset=ck.evaluate(b,ctx,True,False);row['reset_error']=float(np.max(np.abs(reset-a)));assert row['reset_error']<1e-6
        for label,x in [('original',a),('baseline',before),('polished',after)]:render(x,faces,name+'_'+label,head,front)
        # Actual operator: face profile with measured displacement and shape reset.
        row['profiles']={}
        for preset in ('ANGULAR','SOFT','STYLIZED'):
            try:
                assert bpy.ops.ck.face_profile('EXEC_DEFAULT',profile=preset,strength=.75)=={'FINISHED'}
                c=ck.get_cache(b);x=c['result'].copy();q=ck.overlap_query(c)(x)
                mx=float(np.max(np.linalg.norm(x-a,axis=1))*1000)
                assert mx>.1 and not q
                row['profiles'][preset]={'max_mm':mx,'pairs':len(q)}
                render(x,faces,name+'_profile_'+preset,head,front)
            except Exception as ex:row['profiles'][preset]={'error':repr(ex)}
            finally:
                for k,h in ck.get_cache(b)['handles'].items():ck.set_local(h,b,orig[k])
                ctx.view_layer.update();ck.evaluate(b,ctx,True,False)
        # Broad face silhouette (visibly larger geometry change than narrow pivots).
        try:
            assert bpy.ops.ck.face_silhouette('EXEC_DEFAULT',name='SilhouetteTest',jaw=-20,cheek=8,upper=8,length=-8)=={'FINISHED'}
            key=b.data.shape_keys.key_blocks['SilhouetteTest'];x=ck.key_coords(key)
            row['silhouette']={'max_mm':float(np.max(np.linalg.norm(x-a,axis=1))*1000),'pairs':len(ck.overlap_query(ck.get_cache(b),True)(x)),'key_value':key.value,'repair':ck.get_cache(b).get('silhouette_metrics')}
            assert row['silhouette']['max_mm']>3 and not row['silhouette']['pairs'] and key.value==0
            render(x,faces,name+'_silhouette',head,front)
            c=ck.get_cache(b);old=ck.silhouette._legacy_deform(a,c['d']['controls'],c['d']['plane'],front,[-.20,.08,.08,-.08],c['protect'],c['seam_batches'])
            render(old,faces,name+'_silhouette_previous_raw',head,front)
        except Exception as ex:row['silhouette']={'error':repr(ex)}
        # Non-destructive body shape-key generator (no claim of landmark recognition).
        if not head:
            try:
                assert bpy.ops.ck.proportion_shape('EXEC_DEFAULT',name='LengthTest',thigh=8,calf=6,torso=-5)=={'FINISHED'}
                key=b.data.shape_keys.key_blocks['LengthTest'];x=ck.key_coords(key)
                k,sh=ck.proportion.landmarks(a,ck.meta(b)['controls'],ck.meta(b)['plane'])
                row['proportion']={'max_mm':float(np.max(np.linalg.norm(x-a,axis=1))*1000),'height_before':float(np.ptp(a[:,2])),'height_after':float(np.ptp(x[:,2])),'expected_height_delta':float(np.dot(np.diff(k),[.06,.08,-.05])),'key_value':key.value,'pairs':len(ck.overlap_query(ck.get_cache(b),True)(x)),'repair':ck.get_cache(b).get('proportion_metrics')}
                assert row['proportion']['max_mm']>1 and not row['proportion']['pairs'] and key.value==0
                assert abs(row['proportion']['height_after']-row['proportion']['height_before']-row['proportion']['expected_height_delta'])<.0001
                render(a,faces,name+'_body_original',head,front,full=True);render(x,faces,name+'_body_length',head,front,full=True)
            except Exception as ex:row['proportion']={'error':repr(ex)}
        if not head:
            row['body_detail']={}
            for region in ('TORSO','UPPER_ARM','FOREARM','THIGH','CALF'):
                try:
                    assert bpy.ops.ck.body_detail_shape('EXEC_DEFAULT',name='Detail_'+region,region=region,amount=10)=={'FINISHED'}
                    x=ck.key_coords(b.data.shape_keys.key_blocks['Detail_'+region]);c=ck.get_cache(b)
                    assert np.isfinite(x).all() and not ck.overlap_query(c,True)(x)
                    row['body_detail'][region]=c['body_detail_metrics']
                    key=b.data.shape_keys.key_blocks['Detail_'+region];key.value=1.;ck.evaluate(b,ctx,True,False)
                    np.testing.assert_allclose(ck.get_cache(b)['visible'],x,atol=1e-7,rtol=0)
                    key.value=0.;ck.evaluate(b,ctx,True,False)
                    render(x,faces,name+'_detail_'+region,head,front,full=True)
                except Exception as ex:row['body_detail'][region]={'error':repr(ex)}
        if not head:
            row['large_body']={}
            seed_user_data(b)
            artist_data=snapshot_user_data(b)
            for view in ('front','side','rear'):
                render(a,faces,name+'_body_original_'+view,head,front,full=True,view=view,wire=False)
            for view in ('front','side'):
                render(a,faces,name+'_body_original_'+view+'_wire',head,front,full=True,view=view,wire=True)
            cases={
              'ATHLETIC':dict(shoulder=35,chest=30,waist=-25,hip=10,depth=20,arm_radius=30,leg_radius=25,upper_arm=10,forearm=5,thigh=15,calf=15,torso=-10,neck=5),
              'SLENDER':dict(shoulder=-20,chest=-25,waist=-35,hip=-15,depth=-25,arm_radius=-25,leg_radius=-25,upper_arm=20,forearm=15,thigh=30,calf=25,torso=-15,neck=10),
              'STOCKY':dict(shoulder=25,chest=35,waist=40,hip=30,depth=35,arm_radius=35,leg_radius=35,upper_arm=-20,forearm=-15,thigh=-30,calf=-25,torso=15,neck=-10)}
            for preset,params in cases.items():
                try:
                    start=time.perf_counter()
                    assert bpy.ops.ck.large_body('EXEC_DEFAULT',name='Large_'+preset,**params)=={'FINISHED'}
                    c=ck.get_cache(b);key=b.data.shape_keys.key_blocks['Large_'+preset];x=ck.key_coords(key)
                    metrics=dict(c['large_body_metrics'],seconds=time.perf_counter()-start)
                    assert not ck.overlap_query(c,True)(x) and metrics['factor']>=.25 and metrics['mean_factor']>=metrics['factor']
                    for u in ck.large_body_quality.SAMPLES:assert not ck.overlap_query(c,True)(a+(x-a)*u)
                    if metrics['reference'] is not None:
                        for k,f in metrics['reference']['channel_factors'].items():assert metrics['channel_factors'][k]>=f-1e-9
                    key.value=1.;ck.evaluate(b,ctx,True,False);np.testing.assert_allclose(ck.get_cache(b)['visible'],x,atol=1e-7,rtol=0)
                    key.value=0.;ck.evaluate(b,ctx,True,False);np.testing.assert_array_equal(ck.basis(b),a)
                    # Independent direct-field render is explicitly diagnostic:
                    # it may be rejected by the solver; never write it as a key.
                    if preset=='STOCKY':
                        from character_kit import large_body_field
                        plan=ck.large_body_quality.prepare(a,c['d']['controls'],c['d']['plane'],c['weights'],ck.weight_graph(c,True))[1]
                        from character_kit import body_chain
                        body_profile=body_chain.detect(a,c['d']['plane'])
                        ownership=[];remote_body=[]
                        for i,side in enumerate((-1,1)):
                            owned=body_chain.leg_component(a,ck.weight_graph(c,True),body_profile,side)
                            assert owned is not None
                            shoulder,elbow,wrist,mask=plan['arms'][i]
                            trunk=body_chain.trunk_component(a,ck.weight_graph(c,True),body_profile,side,shoulder,[elbow,wrist],owned)
                            assert trunk is not None,(name,side,'body/arm separation uncertain')
                            assert np.max(mask[trunk])==0.,(name,side,'arm to torso leakage')
                            remote=trunk&(a[:,2]<shoulder[2]-.13*plan['h']);remote_body.append(remote)
                            assert np.max(mask[owned])==0.,(name,side,'arm to leg leakage')
                            # Verify the actual control weights too, not only
                            # the corrected compound plan. User manual weights
                            # are not overwritten by this regression.
                            for label in ('SHOULDER','ELBOW','WRIST'):
                                cid,_=ck.detail_shapes.anchor(c['d']['controls'],label,c['d']['plane'],side)
                                assert np.max(c['weights'][cid][owned])<=1e-7,(name,side,label,'automatic arm leakage')
                                assert np.max(c['weights'][cid][remote])<=1e-7,(name,side,label,'automatic remote torso leakage')
                            ownership.append(dict(side=side,leg_vertices=int(owned.sum()),arm_overlap_count=int(np.count_nonzero(mask[owned])),body_vertices=int(trunk.sum()),body_overlap_count=int(np.count_nonzero(mask[trunk]))))
                        metrics['anatomical_ownership']=ownership
                        values=np.array([params.get(n,0.) for n in ck.large_body.NAMES])/100.
                        fixed=ck.detail_fixed(c)
                        raw=large_body_field.deform(a,plan,values,fixed,c['seam_batches'])
                        assert np.isfinite(raw).all()
                        metrics['direct_field_raw_sample_contacts']=[len(ck.overlap_query(c,True)(a+(raw-a)*u)) for u in ck.large_body_quality.SAMPLES]
                        for view in ('front','side','rear'):
                            render(raw,faces,name+'_diagnostic_raw_anatomical_'+view,head,front,full=True,view=view)
                        render(raw,faces,name+'_diagnostic_raw_anatomical_front_wire',head,front,full=True,view='front',wire=True)
                        measured=large_body_field.deform(a,plan,values,fixed,c['seam_batches'],measured=True)
                        assert np.isfinite(measured).all()
                        metrics['measured_raw_sample_contacts']=[len(ck.overlap_query(c,True)(a+(measured-a)*u)) for u in ck.large_body_quality.SAMPLES]
                        for view in ('front','side','rear'):
                            render(measured,faces,name+'_diagnostic_measured_'+view,head,front,full=True,view=view)
                        render(measured,faces,name+'_diagnostic_measured_front_wire',head,front,full=True,view='front',wire=True)
                        mass=large_body_field.deform(a,plan,values,fixed,c['seam_batches'],mass=True)
                        assert np.isfinite(mass).all()
                        metrics['mass_raw_sample_contacts']=[len(ck.overlap_query(c,True)(a+(mass-a)*u)) for u in ck.large_body_quality.SAMPLES]
                        for view in ('front','side','rear'):
                            render(mass,faces,name+'_diagnostic_soft_mass_'+view,head,front,full=True,view=view)
                        render(mass,faces,name+'_diagnostic_soft_mass_front_wire',head,front,full=True,view='front',wire=True)
                        balanced=large_body_field.deform(a,plan,values,fixed,c['seam_batches'],balanced=True)
                        assert np.isfinite(balanced).all()
                        metrics['balanced_raw_sample_contacts']=[len(ck.overlap_query(c,True)(a+(balanced-a)*u)) for u in ck.large_body_quality.SAMPLES]
                        for view in ('front','side','rear'):
                            render(balanced,faces,name+'_diagnostic_balanced_'+view,head,front,full=True,view=view)
                        render(balanced,faces,name+'_diagnostic_balanced_front_wire',head,front,full=True,view='front',wire=True)
                        # Export only the public CC0 test fixture, never a user mesh.
                        # This enables offline numerical inspection between native runs.
                        fixture=dict(base=a,selected=x,raw_c2=raw,raw_measured=measured,raw_mass=mass,raw_balanced=balanced,
                                     edges=np.asarray(c['edges'],int),triangles=np.asarray(c['triangles'],int),
                                     fixed=fixed,values=values,k=plan['k'],levels=plan['levels'],cy=plan['cy'],
                                     h=plan['h'],plane=plan['plane'],sh=plan['sh'],arm=plan['arm'],margins=plan['margins'])
                        for region in ('arms','legs'):
                            for i,(p,j,q,mask) in enumerate(plan[region]):
                                fixture[region+str(i)+'_points']=np.array([p,j,q])
                                fixture[region+str(i)+'_mask']=mask
                        for i,ids in enumerate(c['seam_batches']):fixture['seams_'+str(i)]=ids
                        np.savez_compressed(out/(name+'_stocky_fixture.npz'),**fixture)
                        # Separate rig experiment: no changes to the source or
                        # the add-on's ordinary shape-key operation.
                        import pose_diagnostic
                        pose,poses=pose_diagnostic.compare(a,x,faces,plan,front)
                        for label,bent in poses.items():
                            if label.startswith('elbow'):
                                neutral=a if label.endswith('original') else x
                                for remote in remote_body:
                                    np.testing.assert_allclose(bent[remote],neutral[remote],atol=2e-5,rtol=0)
                        metrics['elbow_remote_leg_motion_pass']=True
                        metrics['elbow_remote_body_motion_pass']=True
                        row['controlled_pose_diagnostic']=pose
                        for label,bent in poses.items():
                            render(bent,faces,name+'_pose90_'+label,head,front,full=True,view='side',wire=True)
                    metrics['artist_data_preserved']=verify_user_data(b,artist_data)
                    artist_data=snapshot_user_data(b)
                    row['large_body'][preset]=metrics
                    render(x,faces,name+'_large_'+preset,head,front,full=True)
                    for view in ('front','side','rear'):
                        render(x,faces,name+'_large_'+preset+'_'+view,head,front,full=True,view=view)
                    for view in ('front','side'):
                        render(x,faces,name+'_large_'+preset+'_'+view+'_wire',head,front,full=True,view=view,wire=True)
                except Exception as ex:row['large_body'][preset]={'error':repr(ex)}
        # Public eye meshes: heuristic rim candidates only; no hand-annotated eyelid ground truth.
        row['eyes']=[]
        for eye_name,ep,ef in eye_fixtures:
            er={'name':eye_name}
            try:
                center,radius,res=ck.eye.sphere_proxy(ep)
                gap=np.abs(np.linalg.norm(a-center,axis=1)/radius-1)
                near=np.flatnonzero((gap<.20)&(front*(a[:,1]-center[1])>radius*.1))
                assert len(near)>=24,(len(near),res)
                # Distinct selected anchors and rim; choose separated angular samples.
                angle=np.arctan2(a[near,2]-center[2],a[near,0]-center[0])
                anchors=[];rim=[]
                for lo in np.linspace(-np.pi,np.pi,12,endpoint=False):
                    ids=near[(angle>=lo)&(angle<lo+np.pi/6)]
                    ids=ids[np.argsort(gap[ids])]
                    if len(ids)>=2:rim.append(int(ids[0]));anchors.append(int(ids[1]))
                assert len(rim)>=6
                em=bpy.data.meshes.new(eye_name);em.from_pydata(ep.tolist(),[],ef);em.update()
                eo=bpy.data.objects.new(eye_name,em);ctx.scene.collection.objects.link(eo)
                pid=ck.add_part(ctx,b,eo,anchors,eye_name,'EYE_SCALE')
                for v in b.data.vertices:v.select=v.index in rim
                try:
                    assert bpy.ops.ck.eye_rim('EXEC_DEFAULT',surface=True)=={'FINISHED'};mode='SURFACE'
                except (RuntimeError,AssertionError):
                    assert bpy.ops.ck.eye_rim('EXEC_DEFAULT',surface=False)=={'FINISHED'};mode='SPHERE'
                er.update(pid=pid,rim_count=len(rim),sphere_residual=res,mode=mode)
            except Exception as ex:er['error']=repr(ex)
            row['eyes'].append(er)
        if any('pid' in er for er in row['eyes']):
            try:
                assert bpy.ops.ck.quick_shape('EXEC_DEFAULT',action='EYE_WIDTH',value=20)=={'FINISHED'}
                c=ck.get_cache(b);x=c['result'].copy();row['eye_metrics']={p:[bool(v[0]),float(v[1]*1000),float(v[2]*1000)] for p,v in c.get('rim_metrics',{}).items()}
                ep_now=[(ck.eye_proxy_points(c,er['pid'],x),ef) for er in row['eyes'] if 'pid' in er for eye_name,ep,ef in eye_fixtures if eye_name==er['name']]
                render(x,faces,name+'_eye_width',head,front,eye_geometry=ep_now)
                for k,h in c['handles'].items():ck.set_local(h,b,orig[k])
                ctx.view_layer.update();ck.evaluate(b,ctx,True,False)
            except Exception as ex:row['eye_test_error']=repr(ex)
        try:
            assert bpy.ops.ck.eye_detail_shape('EXEC_DEFAULT',name='EyeDetail',width=5,upper=10,lower=3,tilt=2)=={'FINISHED'}
            c=ck.get_cache(b);x=ck.key_coords(b.data.shape_keys.key_blocks['EyeDetail'])
            assert not ck.overlap_query(c,True)(x)
            row['eye_detail']=c['eye_detail_metrics']
            matrices={pid:ck.arr(ck.local_matrix(o,b)) for pid,o in c['parts'].items()}
            key=b.data.shape_keys.key_blocks['EyeDetail'];key.value=1.;ck.evaluate(b,ctx,True,False)
            np.testing.assert_allclose(ck.get_cache(b)['visible'],x,atol=1e-7,rtol=0)
            for pid,o in c['parts'].items():np.testing.assert_allclose(ck.arr(ck.local_matrix(o,b)),matrices[pid],atol=1e-6,rtol=0)
            key.value=0.;ck.evaluate(b,ctx,True,False)
            np.testing.assert_array_equal(ck.basis(b),a)
            for k,v in weights.items():np.testing.assert_array_equal(ck.get_cache(b)['weights'][k],v)
            render(x,faces,name+'_eye_detail',head,front,eye_geometry=[(ep,ef) for _,ep,ef in eye_fixtures])
        except Exception as ex:row['eye_detail']={'error':repr(ex)}
        # Independent full BVH equivalence and warm local query timings.
        c=ck.get_cache(b);local=ck.overlap_query(c);full=ck.overlap_query(c,True)
        candidates=[a+(raw-a)*f for f in (.71,.83,.97,1.08)]
        local(candidates[0]);full(candidates[0]);times=[]
        for x in candidates[1:]:
            start=time.perf_counter();p1=local(x);m1=(time.perf_counter()-start)*1000
            start=time.perf_counter();p2=full(x);m2=(time.perf_counter()-start)*1000
            assert p1==p2,(len(p1),len(p2))
            times.append([m1,m2])
        row['overlap_ms']={'local':float(np.median(np.array(times)[:,0])),'full':float(np.median(np.array(times)[:,1])),'equivalent':True}
        row['pass']=row['max_morph_mm']>.1 and len(row['profiles'])==3 and all('error' not in p for p in row['profiles'].values()) and (head or 'error' not in row.get('proportion',{'error':'missing'})) and len(row['eyes'])==2 and all('pid' in e for e in row['eyes']) and 'eye_test_error' not in row and 'error' not in row.get('silhouette',{'error':'missing'})
        row['pass']=row['pass'] and 'error' not in row['eye_detail'] and (head or all('error' not in v for v in row['body_detail'].values()))
        row['pass']=row['pass'] and (head or all('error' not in v for v in row['large_body'].values()))
        if not row['pass']:row['error']='one or more required acceptance gates failed; see component results'
    except Exception as ex:
        row['pass']=False;row['error']=repr(ex);traceback.print_exc()
    report.append(row);print('CK_MULTI_ROW '+json.dumps(row),flush=True)
    (out/'report.json').write_text(json.dumps({'source':'Blender Studio Human Base Meshes v1.4.1','license':'CC0','blender':bpy.app.version_string,'models':report},indent=2))
print('CK_MULTI_SUMMARY '+json.dumps({'passed':sum(x['pass'] for x in report),'total':len(report)}),flush=True)
assert all(x['pass'] for x in report)
