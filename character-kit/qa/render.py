import bpy,sys,numpy as np,math
from pathlib import Path
from mathutils import Vector
root=Path(__file__).resolve().parents[1]
stage,case,subset=sys.argv[-3:];base=root/'results'/stage
D=np.load(base/(case+'.npz'));x=D['x'];a=D['a'];pose=np.load(base/(case+'_pose.npz'));b=pose['corrected120']
path=base/'images'/case;path.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=str(base/(case+'.blend')),load_ui=False)
s=bpy.context.scene;ob=bpy.context.active_object;me=ob.data;ob.shape_key_clear();ob.show_wire=False
for p in me.polygons:p.use_smooth=True
cam=bpy.data.cameras.new('Ortho');cam.type='ORTHO';s.camera=bpy.data.objects.new('Camera',cam);s.collection.objects.link(s.camera)
s.render.engine='BLENDER_WORKBENCH';s.display.render_aa='FXAA';sh=s.display.shading;sh.color_type='MATERIAL';sh.light='STUDIO';sh.show_cavity=True;sh.cavity_type='WORLD';sh.show_shadows=False;sh.show_specular_highlight=False
s.world=bpy.data.worlds.new('Backdrop');s.world.color=(.045,.055,.08);sh.background_type='WORLD';s.render.image_settings.file_format='PNG';s.render.resolution_percentage=100;s.view_settings.view_transform='Standard'
for name,col in [('Clay',(.61,.72,.79,1)),('Edges',(.015,.028,.06,1))]:
    m=bpy.data.materials.new(name);m.diffuse_color=col;me.materials.append(m)
wire=ob.modifiers.new('Display edges only','WIREFRAME');wire.material_offset=1;wire.use_replace=False;wire.use_even_offset=False;wire.offset=1;wire.use_boundary=True

def draw(name,pts,at,angle,scale,width,height):
    me.vertices.foreach_set('co',pts.astype('f').ravel());me.update();v=Vector((math.sin(math.radians(angle)),-math.cos(math.radians(angle)),0));s.camera.location=Vector(at)+v*4;s.camera.rotation_euler=(-v).to_track_quat('-Z','Y').to_euler();cam.ortho_scale=scale
    s.render.resolution_x=width;s.render.resolution_y=height
    for lines in (False,True):
        wire.show_render=lines;wire.thickness=max(.00055,scale/max(width,height)*1.1);s.render.filepath=str(path/(name+('_wire' if lines else '')+'.png'));bpy.ops.render.render(write_still=True)
if subset in ('all','body'):
    for angle,name in [(0,'front'),(45,'oblique'),(90,'side'),(180,'back')]:draw(name,x,[0,0,.94],angle,2.45,800,800)
if subset in ('all','hip'):
    at=x[(np.abs(a[:,2]-.885)<.024)&(a[:,0]>.035)].mean(0);at[0]=0
    draw('hip',x,at,0,.68,720,576);draw('hip45',x,at,45,.68,720,576)
if subset in ('all','bend'):
    for label,angle in [('knee',90),('elbow',0)]:
        ring=D[label];center=b[ring[len(ring)//2]].mean(0)
        draw(label,b,center,angle if label=='knee' else 30,.40 if label=='knee' else .36,576,576)
        if label=='elbow':
            me.vertices.foreach_set('co',b.astype('f').ravel());me.update();s.camera.location=Vector(center)+Vector((0,0,4));s.camera.rotation_euler=(0,0,0)
            for lines in (False,True):
                wire.show_render=lines;s.render.filepath=str(path/('elbow_top'+('_wire' if lines else '')+'.png'));bpy.ops.render.render(write_still=True)
