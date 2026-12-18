"""Verify real viewport picking, preview, cancellation and committed strokes under Xvfb."""
import bpy,sys,traceback,json,numpy as np
from pathlib import Path
from mathutils import Quaternion,Vector
from bpy_extras import view3d_utils
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'Character_Kit_0.12.2_Freeform.zip'))
import character_kit as ck
from character_kit import addon as a
out=root/'results'/'freeform'
drawn=set()
draw_errors=[]
original=a.CK_PT_main.draw
def checked(self,context):
    try:
        original(self,context)
        if context.scene.ck.section=='MORPH':
            drawn.add(context.scene.ck.free_filter)
    except Exception as exc:
        draw_errors.append(repr(exc))
        raise
a.CK_PT_main.draw=checked
ck.register()
ctx=bpy.context
s=ctx.scene.ck
bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=32,radius=1)
source=ctx.object
for o in ctx.scene.objects:
    if o!=source:o.hide_set(True)
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body
s.section='MORPH';s.free_radius=16;s.live=True
x=a.basis(b)
window=ctx.window
area=next(q for q in window.screen.areas if q.type=='VIEW_3D')
space=area.spaces.active;space.overlay.show_overlays=False;space.show_region_ui=True
rv=space.region_3d;rv.view_location=(0,0,0);rv.view_distance=4
rv.view_rotation=Quaternion((.70710678,.70710678,0,0));rv.view_perspective='ORTHO'
region=next(q for q in area.regions if q.type=='WINDOW')
def event(kind,value='PRESS',dx=0,dy=0):
    p=view3d_utils.location_3d_to_region_2d(region,rv,Vector((.28,-.94,.11)))
    window.event_simulate(type=kind,value=value,x=region.x+int(p.x)+dx,y=region.y+int(p.y)+dy)
def coords():return a.key_coords(b.data.shape_keys.key_blocks[a.KEY])
def run():
    yield 1.0
    for cancel in (True,False):
        with ctx.temp_override(window=window,area=area,region=region):
            assert bpy.ops.ck.free_drag('INVOKE_DEFAULT')=={'RUNNING_MODAL'}
        yield .25
        event('LEFTMOUSE');yield .25
        event('MOUSEMOVE','NOTHING',12,7);yield .3
        delta=np.max(abs(coords()-x))
        print('FREEFORM VIEW drag',cancel,delta,flush=True)
        assert delta>1e-5
        if cancel:
            event('ESC');yield .3
            assert not a.FREE_DRAG and np.max(abs(coords()-x))<1e-6
            assert not a.meta(b).get('free_layers')
        else:
            event('LEFTMOUSE','RELEASE',12,7);yield .4
            assert not a.FREE_DRAG and len(a.meta(b)['free_layers'])==1 and np.max(abs(coords()-x))>1e-5
    assert a.FREE_GUIDE_DRAWS>0
    with ctx.temp_override(window=window,area=area,region=region):
        for i in range(9):
            assert bpy.ops.ck.free_layer(action='ADD',mode='MOVE',seed=20,move=(.0001,0,0),label='Brush '+str(i))=={'FINISHED'}
        assert bpy.ops.ck.layer_page(page=1)=={'FINISHED'}
        assert s.free_page==1
    ui=next(q for q in area.regions if q.type=='UI')
    for q in ('','Brush'):
        s.ui_free_more=True
        s.free_filter=q
        for _ in range(12):
            if hasattr(ui,'active_panel_category'):
                try:ui.active_panel_category='Character Kit'
                except Exception:pass
            area.tag_redraw()
            yield .35
            if q in drawn:break
        assert q in drawn and not draw_errors,(drawn,draw_errors)
    print('FREEFORM PANEL PASS',drawn,flush=True)
    (out/'viewport.json').write_text(json.dumps(dict(cancel=True,commit=True,peak=float(delta),guide_draws=a.FREE_GUIDE_DRAWS)))
    print('FREEFORM VIEW PASS',a.FREE_GUIDE_DRAWS,flush=True)
steps=run()
def tick():
    try:return next(steps)
    except StopIteration:pass
    except Exception:traceback.print_exc()
    bpy.ops.wm.quit_blender()
bpy.app.timers.register(tick,first_interval=1.)
