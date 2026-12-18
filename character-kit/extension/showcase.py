"""Capture actual neutral synthetic character meshes before/after the tested strokes."""
import bpy, traceback
from pathlib import Path
from mathutils import Quaternion
out=Path(__file__).resolve().parents[1]/"results"/"freeform"
ctx=bpy.context
b=ctx.scene.ck.body
assert b and b.type=="MESH"
candidates=[o for o in ctx.scene.objects if o.type=="MESH" and o!=b and len(o.data.vertices)==len(b.data.vertices)]
assert candidates,"Original fixture missing"
src=candidates[0]
src.hide_set(False)
src.location.x=-.77
b.location.x=.77
for o in ctx.scene.objects:
    if o not in (src,b): o.hide_set(True)
src.show_wire=True;src.show_all_edges=True
b.show_wire=True;b.show_all_edges=True
bpy.context.preferences.view.language="en_US"
bpy.context.preferences.view.use_translate_interface=True
ctx.scene.ck.section="MORPH"
w=ctx.window
area=next(a for a in w.screen.areas if a.type=="VIEW_3D")
sp=area.spaces.active
sp.show_region_ui=True
sp.overlay.show_overlays=True
sp.overlay.show_floor=False
sp.overlay.show_axis_x=False
sp.overlay.show_axis_y=False
sp.shading.color_type="SINGLE"
sp.shading.single_color=(.6,.72,.8)
rv=sp.region_3d
rv.view_rotation=Quaternion((.70710678,.70710678,0,0))
rv.view_perspective="ORTHO"
rv.view_location=(0,0,.93)
rv.view_distance=4.8
def capture():
    try:
        with ctx.temp_override(window=w,area=area):
            bpy.ops.screen.screenshot(filepath=str(out/"character-before-after.png"))
        print("SHOWCASE PASS: left original, right deformed",flush=True)
    except Exception:
        traceback.print_exc()
    bpy.ops.wm.quit_blender()
bpy.app.timers.register(capture,first_interval=3.0)
