"""Render real original/deformed geometry from the tested saved Blender fixture."""
import bpy, numpy as np
from pathlib import Path
from mathutils import Vector
root=Path(__file__).resolve().parents[1]
out=root/"results"/"freeform"
ctx=bpy.context
b=ctx.scene.ck.body
assert b and b.type=="MESH"
src=next(o for o in ctx.scene.objects if o.type=="MESH" and o!=b and len(o.data.vertices)==len(b.data.vertices))
# Use evaluated mesh data, so the preview shape key is included.
def snapshot(ob, name, x):
    deps=ctx.evaluated_depsgraph_get()
    data=bpy.data.meshes.new_from_object(ob.evaluated_get(deps),depsgraph=deps)
    new=bpy.data.objects.new(name,data);ctx.collection.objects.link(new)
    new.location.x=x
    return new
before=snapshot(src,"Original",-1.15)
after=snapshot(b,"Deformed",1.15)
assert len(before.data.vertices)==len(after.data.vertices)
coords=lambda o:np.array([v.co[:] for v in o.data.vertices])
delta=np.max(np.linalg.norm(coords(before)-coords(after),axis=1))
assert delta>1e-5,delta
for o in list(ctx.scene.objects):
    if o not in (before,after): bpy.data.objects.remove(o,do_unlink=True)
def mat(name,rgb):
    m=bpy.data.materials.new(name);m.diffuse_color=(*rgb,1)
    m.use_nodes=True
    nodes=m.node_tree.nodes
    shader=next((n for n in nodes if n.bl_idname=="ShaderNodeBsdfPrincipled"),None)
    if shader is None: shader=nodes.new("ShaderNodeBsdfPrincipled")
    output=next((n for n in nodes if n.bl_idname=="ShaderNodeOutputMaterial"),None)
    if output is None: output=nodes.new("ShaderNodeOutputMaterial")
    shader.inputs["Base Color"].default_value=(*rgb,1)
    shader.inputs["Roughness"].default_value=.62
    m.node_tree.links.new(shader.outputs[0],output.inputs["Surface"])
    return m
for o,col in [(before,(.38,.48,.58)),(after,(.16,.56,.60))]:
    o.data.materials.clear();o.data.materials.append(mat(o.name,col))
    for p in o.data.polygons:p.use_smooth=True
def point(ob,pos):ob.rotation_euler=(Vector(pos)-ob.location).to_track_quat("-Z","Y").to_euler()
bpy.ops.object.camera_add(location=(0,-5,.98))
camera=ctx.object;point(camera,(0,0,.82));camera.data.type="ORTHO";camera.data.ortho_scale=4.8
scene=ctx.scene;scene.camera=camera
for label,x in [("ORIGINAL",-1.15),("DEFORMED",1.15)]:
    curve=bpy.data.curves.new(label,"FONT");curve.body=label;curve.align_x="CENTER";curve.size=.095
    ob=bpy.data.objects.new(label,curve);ctx.collection.objects.link(ob);ob.location=(x,-.1,-.17)
    ob.rotation_euler=(np.pi/2,0,0);curve.materials.append(mat(label,(.75,.8,.84)))
for loc,power,size in [((-3,-4,4),700,4),((3,-2,2),450,3),((0,2,3),500,3)]:
    bpy.ops.object.light_add(type="AREA",location=loc);light=ctx.object;light.data.energy=power;light.data.shape="DISK";light.data.size=size;point(light,(0,0,1))
scene.world.color=(.16,.16,.16)
scene.render.engine="CYCLES";scene.cycles.device="CPU";scene.cycles.samples=40
scene.cycles.use_denoising=False
scene.render.resolution_x=1440;scene.render.resolution_y=760;scene.render.resolution_percentage=100
scene.render.image_settings.file_format="PNG";scene.render.filepath=str(out/"character-render-before-after.png")
scene.render.film_transparent=False
bpy.ops.render.render(write_still=True)
img=bpy.data.images.load(scene.render.filepath,check_existing=False)
px=np.empty(len(img.pixels),np.float32);img.pixels.foreach_get(px)
assert np.std(px.reshape(-1,4)[:,:3])>.02,"Blank render"
print("SHOWCASE RENDER PASS",len(before.data.vertices),float(delta),float(np.std(px)),flush=True)
