import bpy,sys,pathlib,math,json,numpy as np,hashlib
from mathutils import Matrix,Vector
root=pathlib.Path.cwd()
sys.path.insert(0,str(root/'character-kit'))
import character_kit
from character_kit import addon as ck
source=pathlib.Path(sys.argv[sys.argv.index('--')+1])
out=pathlib.Path('public-model-results');out.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
character_kit.register()
ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.hide_source=False;s.wizard_auto_focus=False;s.mirror_move=False
# HM08 official CC0. The documented body-only range is 0..13379.
vertices=[];faces=[]
for line in source.read_text().splitlines():
    if line.startswith('v '):
        x,y,z=map(float,line.split()[1:4]);vertices.append((x,-z,y))
    elif line.startswith('f '):
        f=tuple(int(w.split('/')[0])-1 for w in line.split()[1:])
        if min(f)>=0 and max(f)<13380:faces.append(f)
a=np.array(vertices[:13380],float)
assert len(a)==13380 and len(faces)>10000
a[:,2]-=a[:,2].min();a*=1.75/np.ptp(a[:,2]);a[:,0]-=(a[:,0].max()+a[:,0].min())/2
a[:,1]-=(a[:,1].max()+a[:,1].min())/2
mesh=bpy.data.meshes.new('HM08 CC0 body');mesh.from_pydata(a.tolist(),[],faces);mesh.update()
o=bpy.data.objects.new('HM08 original',mesh);ctx.scene.collection.objects.link(o);ck.activate(ctx,o)
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_profile='FULL';s.wizard_head_only=False
assert bpy.ops.ck.center_plane('EXEC_DEFAULT',automatic=True)=={'FINISHED'}
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
wanted={'HEAD','NECK','SHOULDER','WAIST','PELVIS_VOLUME','KNEE','CHIN','JAW','CHEEK','ORBIT','NOSE','NOSE_WING','MOUTH','MOUTH_CENTER','LIP_UP','LIP_LOW','EYE_OUT','BROW'}
registered=[];skipped=[]
while s.wizard_index>=0:
    r=s.region
    if r not in wanted:
        assert bpy.ops.ck.wizard_next(skip=True)=={'FINISHED'};continue
    try:
        assert bpy.ops.ck.wizard_next()=={'FINISHED'};registered.append(r)
    except (RuntimeError,AssertionError) as exc:
        print('AUTO_REGISTER_REJECT',r,str(exc),flush=True)
        if s.wizard_index<0:break
        assert bpy.ops.ck.wizard_next(skip=True)=={'FINISHED'};skipped.append(r)
d=ck.meta(b);d.update(morph_engine='ADAPTIVE',strain_guard=True,detail_follow=True,surface_frame=True,physical_volume=False,collision_repair=False,structure_scale=True);ck.put(b,d);ck.invalidate(b)
c=ck.get_cache(b);a=c['base'].copy();handles=c['handles'];controls=c['d']['controls'];orig={i:Matrix(v['rest']) for i,v in controls.items()}
assert len(controls)>=6
plans=ck.structure.prepare(a,controls,c['d']['plane'],c['protect'])
regions={controls[k]['region']:k for k in plans}
assert {'HEAD','WAIST','PELVIS_VOLUME'}<=regions.keys(), regions
isolated={}
for region,requested in [('HEAD',1.10),('WAIST',.83),('PELVIS_VOLUME',1.08)]:
    i=regions[region];h=handles[i];h.scale.x=requested;ctx.view_layer.update()
    actual=ck.arr(ck.local_matrix(h,b))@np.linalg.inv(np.asarray(controls[i]['rest']))
    print('CK_ACTUAL_CONTROL',region,actual.diagonal().tolist(),flush=True)
    r=ck.evaluate(b,ctx,True,False);band=plans[i][2]
    ratio=float(np.ptp(r[band,0])/np.ptp(a[band,0]))
    achieved=(ratio-1)/(requested-1)
    isolated[region]={'requested':requested,'actual':ratio,'achievement':achieved}
    print('CK_ISOLATED_SECTION',region,json.dumps(isolated[region]),flush=True)
    assert abs(achieved-1)<.05,(region,achieved)
    ck.set_local(h,b,orig[i]);ctx.view_layer.update()
    assert np.max(np.abs(ck.evaluate(b,ctx,True,False)-a))<1e-6

def set_profile(name):
    for i,v in controls.items():
        m=orig[i].copy();p=m.translation.copy();region=v['region'];side=1 if p.x>=0 else -1
        if name=='stylized':
            scale={'HEAD':(1.10,1.06,1.06),'WAIST':(.83,.92,1.),'PELVIS_VOLUME':(1.08,1.03,1.),'ORBIT':(1.08,1.,1.06)}.get(region)
            delta={'SHOULDER':(.027*side,0,0),'NECK':(0,0,.018),'CHIN':(0,0,-.007),'JAW':(-.007*side,0,-.002),'KNEE':(0,0,.016),'CHEEK':(.004*side,0,0)}.get(region)
        else:
            scale={'HEAD':(.95,.97,.97),'WAIST':(1.13,1.07,1.),'PELVIS_VOLUME':(1.06,1.05,1.)}.get(region)
            delta={'SHOULDER':(.045*side,0,.008),'NECK':(0,0,-.012),'JAW':(.008*side,0,0),'CHIN':(0,0,.004)}.get(region)
        if scale:m=m @ Matrix.Diagonal((*scale,1.))
        if delta:m.translation=p+Vector(delta)
        ck.set_local(handles[i],b,m)
    ctx.view_layer.update();r=ck.evaluate(b,ctx,True,False)
    assert r is not None and np.isfinite(r).all()
    disp=np.linalg.norm(r-a,axis=1)
    print('PROFILE_METRICS',name,'max_mm',float(disp.max()*1000),'guard',ck.get_cache(b).get('strain_factor'),'status',ck.get_cache(b).get('final_status'),flush=True)
    ca=ck.get_cache(b)
    return r.copy(),{'affected':int((disp>1e-5).sum()),'max_mm':float(disp.max()*1000),'rms_mm':float(np.sqrt(np.mean(disp**2))*1000),'strain_factor':float(ca.get('strain_factor',1)),'collision_status':ca.get('final_status',''),'collision_target_rms_mm':1000*ca.get('collision_target_rms',0.),'section_widths':{region:float(np.ptp(r[plans[i][2],0])/np.ptp(a[plans[i][2],0])) for region,i in regions.items()},'quality':{k:int(v) for k,v in ck.face.severe_quality_cached(a,r,ca['quality_reference']).items()}}
quick={}
for action,value in [('EYE_SPACING',3),('JAW_WIDTH',3),('NOSE_PROJECTION',3),('MOUTH_WIDTH',3),('UPPER_LIP',2),('LOWER_LIP',2),('EYE_WIDTH',10),('WAIST_WIDTH',-10)]:
    dd=ck.meta(b);dd['collision_repair']=False;ck.put(b,dd)
    c=ck.get_cache(b);handles=c['handles'];area=action=='WAIST_WIDTH'
    ids=ck.quick_shape.eligible(c['d']['controls'],action);assert ids,action
    assert bpy.ops.ck.quick_shape('EXEC_DEFAULT',action=action,value=value,area=area)=={'FINISHED'},action
    r=ck.get_cache(b)['result'];disp=np.linalg.norm(r-a,axis=1)
    assert np.isfinite(r).all() and disp.max()>1e-6,action
    quick[action]={'max_mm':float(1000*disp.max()),'affected':int((disp>1e-6).sum())}
    if area:
        band=plans[ids[0]][2];ratios=[float(np.ptp(r[band,k])/np.ptp(a[band,k])) for k in (0,1)]
        quick[action]['section_width_depth_ratios']=ratios
        quick[action]['width_depth_product']=ratios[0]*ratios[1]
        assert abs(ratios[0]-.9)<.001 and abs(ratios[0]*ratios[1]-1)<.002
    for i in orig:ck.set_local(handles[i],b,orig[i])
    ctx.view_layer.update();assert np.max(np.abs(ck.evaluate(b,ctx,True,False)-a))<1e-6
print('CK_PUBLIC_NUMERIC_FACE',json.dumps(quick),flush=True)
# Compare both contact algorithms on exactly the same legacy HM08 target.
dd=ck.meta(b);dd.update(structure_scale=False,collision_repair=False);ck.put(b,dd)
c=ck.get_cache(b);handles=c['handles'];raw,_=set_profile('stylized')
c=ck.get_cache(b);q=ck.overlap_query(c);pairs=q(raw)
reference=ck.adaptive_engine.distortion_reference(a,c['edges'],c['triangles'])
def valid(x):return np.isfinite(x).all() and not any(ck.adaptive_engine.distortion_counts(x,reference))
stress={'input_pairs':len(pairs)}
for key,solver in [('old',ck.final_solver.resolve_collisions),('regional',ck.final_solver.resolve_collisions_regional)]:
    result,left,factor=solver(a,raw,c['triangles'],pairs,q,c['smooth_graph'],c['protect'],c['seam_batches'],valid)
    stress[key]={'remaining':len(q(result)),'factor':float(factor),'rms_error_mm':float(1000*np.sqrt(np.mean(np.sum((result-raw)**2,axis=1))))}
    assert valid(result)
print('CK_HM08_COLLISION_STRESS',json.dumps(stress),flush=True)
for i in orig:ck.set_local(handles[i],b,orig[i])
ctx.view_layer.update()
dd=ck.meta(b);dd.update(structure_scale=True,collision_repair=False);ck.put(b,dd)
c=ck.get_cache(b);handles=c['handles']
results={'original':a};metrics={}
for name in ('stylized','broad'):
    for i in orig:ck.set_local(handles[i],b,orig[i])
    ctx.view_layer.update()
    dd=ck.meta(b);dd['collision_repair']=True;ck.put(b,dd)
    c=ck.get_cache(b);handles=c['handles']
    results[name],metrics[name]=set_profile(name)
    metrics[name]['collision_repair']=bool(ck.meta(b).get('collision_repair'))
    metrics[name]['remaining_new_pairs']=len(ck.overlap_query(ck.get_cache(b))(results[name]))
    assert metrics[name]['max_mm']>5
    expected={'stylized':{'HEAD':1.10,'WAIST':.83,'PELVIS_VOLUME':1.08},'broad':{'HEAD':.95,'WAIST':1.13,'PELVIS_VOLUME':1.06}}[name]
    metrics[name]['target_achievement']={k:(metrics[name]['section_widths'][k]-1)/(v-1) for k,v in expected.items()}
    print('CK_COMBINED_ACHIEVEMENT',name,json.dumps(metrics[name]['target_achievement']),flush=True)
    assert metrics[name]['remaining_new_pairs']==0
for i in orig:ck.set_local(handles[i],b,orig[i])
ctx.view_layer.update()
reset=ck.evaluate(b,ctx,True,False);assert np.max(np.abs(reset-a))<1e-6
# Render copies from EXACT returned vertex arrays; no extra sculpt or transformation.
for ob in list(bpy.data.objects):
    ob.hide_render=True
scene=ctx.scene
scene.render.engine='BLENDER_WORKBENCH'
scene.display.shading.light='STUDIO';scene.display.shading.studiolight_rotate_z=.3
scene.display.shading.color_type='SINGLE';scene.display.shading.single_color=(.66,.74,.81)
scene.display.shading.show_shadows=True;scene.display.shading.show_cavity=True;scene.display.shading.cavity_type='BOTH'
scene.display.shading.show_specular_highlight=True
scene.display.shading.background_type='WORLD';scene.world=scene.world or bpy.data.worlds.new('RenderWorld');scene.world.color=(.08,.08,.08)
scene.render.resolution_x=640;scene.render.resolution_y=900;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG';scene.render.film_transparent=False
camdata=bpy.data.cameras.new('ComparisonCamera');cam=bpy.data.objects.new('ComparisonCamera',camdata);scene.collection.objects.link(cam);scene.camera=cam
camdata.type='ORTHO'
def camera(view,close=False):
    target=Vector((0,0,1.57 if close else .875))
    direction=Vector((2.8,-7,0.25 if not close else .02)) if view=='quarter' else Vector((0,-7,0))
    cam.location=target+direction
    cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
    camdata.ortho_scale=.42 if close else 1.94
for name,coords in results.items():
    me=bpy.data.meshes.new(name);me.from_pydata(coords.tolist(),[],faces);me.update()
    ob=bpy.data.objects.new('Render '+name,me);scene.collection.objects.link(ob)
    for p in me.polygons:p.use_smooth=True
    for view,close in [('front',False),('quarter',False),('quarter',True)]:
        camera(view,close);scene.render.filepath=str((out/(name+'_'+('face' if close else view)+'.png')).resolve());bpy.ops.render.render(write_still=True)
    ob.hide_render=True
# Export the actual deformed geometry with original topology for reproducibility.
for name,coords in results.items():
    with (out/(name+'.obj')).open('w') as f:
        f.write('# MakeHuman HM08 CC0; Character Kit evaluated geometry; Blender Z-up\n')
        for x,y,z in coords:f.write(f'v {x:.8f} {y:.8f} {z:.8f}\n')
        for face in faces:f.write('f '+' '.join(str(i+1) for i in face)+'\n')
report={'blender':bpy.app.version_string,'source_url':'https://github.com/makehumancommunity/makehuman/blob/master/makehuman/data/3dobjs/base.obj','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'license':'CC0-1.0 (base mesh only)','vertices':len(a),'faces':len(faces),'registered_regions':registered,'skipped_regions':skipped,'controls':len(controls),'isolated':isolated,'numeric_controls':quick,'collision_stress':stress,'metrics':metrics,'reset_max_error':float(np.max(np.abs(reset-a)))}
(out/'report.json').write_text(json.dumps(report,indent=2))
print('CK_PUBLIC_MODEL_RENDER_PASS '+json.dumps(report),flush=True)
