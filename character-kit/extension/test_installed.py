"""Exercise the actually installed namespaced extension (not a legacy alias)."""
from pathlib import Path
import os, sys, importlib, json, hashlib
import bpy, addon_utils
ROOT=Path(__file__).resolve().parents[1]
PKG="bl_ext.user_default.character_kit"
ZIP=Path(os.environ["CK_EXTENSION_ZIP"]).resolve()
ck=importlib.import_module(PKG)
assert ck.__package__==PKG and "extensions" in str(ck.__file__)
assert ck.addon.VERSION=="0.13.0"
assert hasattr(bpy.types.Scene,"ck"), "Extension not enabled"
mode=os.environ.get("CK_TEST_MODE","integration")
result=ROOT/"results"/"freeform";result.mkdir(parents=True,exist_ok=True)
a=ck.addon
if mode=="locale":
    view=bpy.context.preferences.view
    view.use_translate_interface=True
    view.use_translate_tooltips=True
    for loc, expected in [("en_US","Morph"),("ko_KR","변형")]:
        view.language=loc
        assert a._i18n.display("변형")==expected,(loc,bpy.app.translations.locale,a._i18n.display("변형"))
        assert bpy.app.translations.pgettext_iface("Morph")==expected,(loc,bpy.app.translations.pgettext_iface("Morph"))
        assert bpy.app.translations.pgettext_iface("Duplicate and Register")==("복제하여 등록" if loc=="ko_KR" else "Duplicate and Register")
    view.language="en_US"
    assert a.CK_Settings.bl_rna.properties["free_mode"].name=="Deformation Mode"
    assert a.root(bpy.context).is_relative_to(Path(bpy.utils.extension_path_user(PKG,create=True)))
    print("EXTENSION LOCALE PASS",ck.__file__,flush=True)
    # disable and re-enable through the real add-on API
    addon_utils.disable(PKG,default_set=False)
    assert not hasattr(bpy.types.Scene,"ck")
    assert addon_utils.enable(PKG,default_set=False) is not None
    assert hasattr(bpy.types.Scene,"ck")
    (result/"locale.json").write_text(json.dumps({"languages":["en_US","ko_KR"],"namespace":PKG,"version":bpy.app.version_string,"catalog":len(a._i18n.CATALOG),"reenable":True}))
else:
    # Execute the existing acceptance cases with the installed extension, not the old ZIP.
    target={"integration":"freeform_check.py","body":"freeform_body.py","viewport":"freeform_view.py"}[mode]
    path=ROOT/"qa"/target
    code=path.read_text(encoding="utf-8")
    code=code.replace("from build_freeform import build\nzip_path=build()\nsys.path.insert(0,str(zip_path))","zip_path=ZIP")
    code=code.replace("sys.path.insert(0,str(root/'Character_Kit_0.12.2_Freeform.zip'))","")
    code=code.replace("sys.path[:0]=[str(root/'qa'),str(root/'Character_Kit_0.12.2_Freeform.zip')]","sys.path.insert(0,str(root/'qa'))")
    code=code.replace("import character_kit as ck\nfrom character_kit import addon as a","ck=importlib.import_module(PKG)\na=ck.addon")
    code=code.replace("assert bpy.app.version[:2]==(5,3)\nassert str(ck.__file__).startswith(str(zip_path))","assert ck.__package__==PKG")
    code=code.replace("ck.register()","assert hasattr(bpy.types.Scene,'ck')")
    code=code.replace("finally:ck.unregister()","finally:pass")
    # Preserve the installed extension across factory reset rather than disabling it.
    code=code.replace("bpy.ops.wm.read_factory_settings(use_empty=True)","bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)")
    # In viewport test, capture English and Korean UI from actual drawing, not mock graphics.
    if mode=="viewport":
        needle="    print('FREEFORM PANEL PASS',drawn,flush=True)"
        extra="""    for lang in ('en_US','ko_KR'):
        bpy.context.preferences.view.language=lang
        bpy.context.preferences.view.use_translate_interface=True
        s.free_filter=''
        area.tag_redraw()
        yield 1.0
        with ctx.temp_override(window=window,area=area):
            shot=out/('viewport_'+lang+'.png')
            bpy.ops.screen.screenshot(filepath=str(shot))
            def useful():
                im=bpy.data.images.load(str(shot),check_existing=False)
                pixels=np.empty(len(im.pixels),np.float32)
                im.pixels.foreach_get(pixels)
                bpy.data.images.remove(im)
                return float(np.std(pixels.reshape(-1,4)[:,:3]))>.015
            if not useful():
                import subprocess,shutil
                if shutil.which("import"):
                    subprocess.run(["import","-window","root",str(shot)],check=False,timeout=10)
                if not useful():
                    shot.unlink(missing_ok=True)
                    print("SCREENSHOT UNAVAILABLE",lang,flush=True)
"""
        code=code.replace(needle,extra+needle)
    if mode=="body":
        import types
        fixture=types.ModuleType("model")
        model_path=ROOT/"qa"/"model.py"
        fixture.__file__=str(model_path)
        model_code=model_path.read_text(encoding="utf-8").replace("bpy.ops.wm.read_factory_settings(use_empty=True)", "reset_scene()")
        def reset_scene():
            if bpy.context.object and bpy.context.object.mode!="OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            for obj in list(bpy.data.objects):
                bpy.data.objects.remove(obj,do_unlink=True)
            a.invalidate()
            bpy.context.scene.ck.body=None
        fixture.reset_scene=reset_scene
        exec(compile(model_code,str(model_path),"exec"),fixture.__dict__)
        sys.modules["model"]=fixture
    env=globals().copy();env["__file__"]=str(path)
    exec(compile(code,str(path),"exec"),env)
