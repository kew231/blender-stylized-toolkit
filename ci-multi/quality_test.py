import bpy,sys,pathlib,numpy as np,json,time,traceback
from mathutils import Matrix,Vector
root=pathlib.Path.cwd();sys.path.insert(0,str(root/'character-kit'))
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
    a[:,2]-=a[:,2].min();a[:,0]-=.5*(a[:,0].min()+a[:,0].max());a[:,1]-=.5*(a[:,1].min()+a[:,1].max());a*= (.35 if head else 1.75)/h
    fixtures.append((name,a,faces,head,front,frac))
bpy.ops.wm.read_factory_settings(use_empty=True);character_kit.register()
out=pathlib.Path('multi-results');out.mkdir(exist_ok=True)
report=[]
def render(coords,faces,name,head,front):
    scene=bpy.context.scene
    for o in list(scene.objects):o.hide_render=True
    me=bpy.data.meshes.new(name);me.from_pydata(coords.tolist(),[],faces);me.update()
    ob=bpy.data.objects.new(name,me);scene.collection.objects.link(ob)
    for f in me.polygons:f.use_smooth=True
    scene.render.engine='BLENDER_WORKBENCH';scene.display.shading.light='STUDIO';scene.display.shading.color_type='SINGLE';scene.display.shading.single_color=(.67,.73,.80);scene.display.shading.show_cavity=True;scene.display.shading.cavity_type='BOTH';scene.display.shading.background_type='WORLD'
    scene.world=scene.world or bpy.data.worlds.new('World');scene.world.color=(.08,.08,.08)
    scene.render.resolution_x=480;scene.render.resolution_y=640;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG'
    c=bpy.data.cameras.new(name+'Camera');cam=bpy.data.objects.new(name+'Camera',c);scene.collection.objects.link(cam);scene.camera=cam;c.type='ORTHO';c.ortho_scale=.40 if head else .46
    target=Vector((0,0,.175 if head else 1.60));cam.location=target+Vector((.6,front*3,0.02));cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
    scene.render.filepath=str((out/(name+'.png')).resolve());bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(ob,do_unlink=True);bpy.data.objects.remove(cam,do_unlink=True)
for name,a,faces,head,front,frac in fixtures:
    row={'name':name,'vertices':len(a),'faces':len(faces),'head_only':head,'front':front,'head_fraction':frac}
    try:
        for obj in list(bpy.data.objects):bpy.data.objects.remove(obj,do_unlink=True)
        ck.invalidate();ctx=bpy.context;s=ctx.scene.ck;s.body=None;s.wizard_index=-1;s.live=False;s.hide_source=False;s.wizard_auto_focus=False;s.mirror_move=False;s.wizard_head_only=head;s.wizard_front='NEG' if front==-1 else 'POS';s.wizard_head_fraction=.20 if head else frac;s.wizard_bust_fraction=frac if head else 1.
        m=bpy.data.meshes.new(name);m.from_pydata(a.tolist(),[],faces);m.update()
        ob=bpy.data.objects.new(name,m);ctx.scene.collection.objects.link(ob);ck.activate(ctx,ob)
        assert bpy.ops.ck.register_model()=={'FINISHED'};b=s.body
        s.wizard_profile='QUICK_FACE'
        assert bpy.ops.ck.center_plane('EXEC_DEFAULT',automatic=True)=={'FINISHED'}
        assert bpy.ops.ck.wizard_start()=={'FINISHED'}
        rejected=[]
        while s.wizard_index>=0:
            r=s.region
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
        row['pass']=row['max_morph_mm']>.1
        if not row['pass']:row['error']='all effective morph lost (below 0.1 mm)'
    except Exception as ex:
        row['pass']=False;row['error']=repr(ex);traceback.print_exc()
    report.append(row);print('CK_MULTI_ROW '+json.dumps(row),flush=True)
    (out/'report.json').write_text(json.dumps({'source':'Blender Studio Human Base Meshes v1.4.1','license':'CC0','blender':bpy.app.version_string,'models':report},indent=2))
print('CK_MULTI_SUMMARY '+json.dumps({'passed':sum(x['pass'] for x in report),'total':len(report)}),flush=True)
assert all(x['pass'] for x in report)
