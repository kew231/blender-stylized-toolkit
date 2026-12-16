import bpy, pathlib, sys, traceback, json, os, subprocess
from mathutils import Quaternion
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
import tempfile
out=pathlib.Path(tempfile.mkdtemp(prefix='ck_gui_'));print('GUI report:',out,flush=True)
records=[];errors=[];phase='initial';drawn=set()
orig=ck.CK_PT_main.draw
def checked(self,ctx):
    try:
        orig(self,ctx)
        if phase in {'wizard','wizard_jaw','wizard_manage'}:assert ck.landmark_guide.icon(ck.wizard_step(ctx.scene.ck)[0])>0
        drawn.add(phase)
    except Exception:
        errors.append({'phase':phase,'traceback':traceback.format_exc()});raise
ck.CK_PT_main.draw=checked
character_kit.register()
ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.hide_source=True;s.wizard_auto_focus=False
source=bpy.data.objects.get('Face')
if source is None:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32,ring_count=16);source=ctx.object
ck.activate(ctx,source);s.wizard_head_only=True;s.wizard_profile='QUICK_FACE'
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body
# Hide unrelated model objects and focus the real face.
for ob in ctx.scene.objects:
    if ob!=b and ob.get(ck.OWNER)!=b.get(ck.OWNER):
        try:ob.hide_set(True)
        except Exception:pass
b.hide_set(False)
steps=['wizard','wizard_jaw','wizard_manage','maintenance','edit','morph','auto_detail','jaw_detail','cheek_detail','detail_link','detail_display','adaptive_engine','numeric','pivot','performance','surface','shape','advanced','parts','parts_advanced','library','library_advanced']
index=-1;attempt=0
def change(p):
    global phase
    phase=p
    if p=='wizard':
        assert bpy.ops.ck.wizard_start()=={'FINISHED'}
    elif p=='wizard_jaw':
        assert bpy.ops.ck.wizard_next()=={'FINISHED'}
    elif p=='wizard_manage':
        assert bpy.ops.ck.wizard_next()=={'FINISHED'}
        s.wizard_manage=True
    elif p=='maintenance':
        assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
        s.ui_maintenance=True
    elif p=='edit':
        assert bpy.ops.ck.edit_master()=={'FINISHED'}
    elif p=='morph':
        assert bpy.ops.ck.rebase_master('EXEC_DEFAULT')=={'FINISHED'}
        s.ui_maintenance=False
        s.section='MORPH';s.control_filter='FACE';cid=next(iter(ck.meta(b)['controls']))
        ck.select_control(bpy.context,b,cid)
        h=ck.objects_for(b,ck.CID)[cid];h.location.z-=ck.get_cache(b)['diag']*.004;ck.evaluate(b,bpy.context,True,False)
    elif p=='auto_detail':
        assert bpy.ops.ck.reset('EXEC_DEFAULT',all=True)=={'FINISHED'}
        s.ui_auto_detail=True
        assert bpy.ops.ck.analyze_detail('EXEC_DEFAULT')=={'FINISHED'}
    elif p=='jaw_detail':
        s.detail_scope='JAW_DETAIL';assert bpy.ops.ck.analyze_detail('EXEC_DEFAULT')=={'FINISHED'}
    elif p=='cheek_detail':
        s.detail_scope='CHEEK_DETAIL';assert bpy.ops.ck.analyze_detail('EXEC_DEFAULT')=={'FINISHED'}
    elif p=='detail_link':
        s.wizard_profile='FACE'
        assert bpy.ops.ck.wizard_start()=={'FINISHED'}
        while s.wizard_index>=0:
            try:r=bpy.ops.ck.wizard_next()
            except RuntimeError as exc:
                if not s.make_pair or not any(k in str(exc) for k in ('반대쪽','대칭','중앙선')):raise
                s.make_pair=False;r=bpy.ops.ck.wizard_next()
            assert r=={'FINISHED'}
        s.section='MORPH';s.detail_scope='CONTOUR';s.detail_density='HIGH'
        assert bpy.ops.ck.generate_detail('EXEC_DEFAULT')=={'FINISHED'}
        assert any(v.get('detail_key') for v in ck.meta(b)['controls'].values())
        assert bpy.ops.ck.detail_link(mode='SUPPORT')=={'FINISHED'}
    elif p=='detail_display':
        s.detail_display='PRIMARY';assert bpy.ops.ck.detail_link(mode='CLEAR')=={'FINISHED'}
        assert bpy.ops.ck.prune_detail()=={'FINISHED'}
        s.detail_display='LINKED'
    elif p=='adaptive_engine':
        assert bpy.ops.ck.detail_link(mode='ADAPTIVE')=={'FINISHED'}
        s.detail_display='ALL'
    elif p=='numeric':s.ui_auto_detail=False;s.ui_quick_shape=True
        elif p=='pivot':s.detail_display='ALL';s.ui_auto_detail=False;s.ui_quick_shape=False;s.ui_pivot=True
    elif p=='performance':s.ui_performance=True;s.ui_pivot=False
    elif p=='surface':s.ui_performance=False;s.ui_surface=True;s.ui_pivot=False
    elif p=='shape':s.ui_surface=False;s.ui_shape=True
    elif p=='advanced':s.ui_shape=False;s.advanced=True
    elif p=='parts':s.advanced=False;s.section='PARTS'
    elif p=='parts_advanced':s.advanced=True
    elif p=='library':s.advanced=False;s.section='LIB'
    elif p=='library_advanced':s.ui_library=True
def tick():
    global index,attempt
    try:
        win=bpy.context.window;area=next(a for a in win.screen.areas if a.type=='VIEW_3D')
        area.spaces.active.show_region_ui=True
        region=next(r for r in area.regions if r.type=='UI')
        if hasattr(region,'active_panel_category'):
            try:region.active_panel_category='Character Kit'
            except Exception:pass
        area.tag_redraw()
        if errors:raise RuntimeError(str(errors[-1]))
        if index<0:
            with bpy.context.temp_override(window=win,area=area,region=next(r for r in area.regions if r.type=='WINDOW')):
                # Set front view and focus the face, not camera/armature.
                try:bpy.ops.view3d.view_axis(type='FRONT');bpy.ops.view3d.view_selected(use_all_regions=False)
                except Exception:pass
            index=0;change(steps[index]);attempt=0;return .7
        if phase in drawn:
            if phase=='wizard' and ck.CENTER_DRAW_COUNT==0:
                attempt+=1
                if attempt>15:raise RuntimeError('centerline not drawn: '+ck.CENTER_DRAW_ERROR)
                return .7
            records.append(phase)
            index+=1;attempt=0
            if index==len(steps):
                (out/'report.json').write_text(json.dumps({'drawn':records,'errors':errors,'version':bpy.app.version_string,'actual_addon':True,'centerline_draws':ck.CENTER_DRAW_COUNT,'centerline_error':ck.CENTER_DRAW_ERROR}))
                print('FULL_ADDON_NATIVE_GUI_DRAW_PASS',records,'CENTERLINE_DRAWS',ck.CENTER_DRAW_COUNT,flush=True);bpy.ops.wm.quit_blender();return None
            change(steps[index]);return .7
        attempt+=1
        if attempt>25:raise RuntimeError('actual panel did not draw: '+phase)
        return .7
    except Exception:
        traceback.print_exc();(out/'error.txt').write_text(traceback.format_exc());bpy.ops.wm.quit_blender();return None
bpy.app.timers.register(tick,first_interval=2.)
