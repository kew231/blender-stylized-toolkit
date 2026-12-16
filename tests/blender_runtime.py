# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless Blender smoke test. Run only on a fresh factory-startup scene."""
import pathlib
import runpy
import sys
import bpy

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
OUT = ROOT / "ci-results"
OUT.mkdir(exist_ok=True)
assert bpy.app.version[:2] == (5, 3), bpy.app.version_string

def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

def check_mesh(obj, uv_name=None):
    assert obj.type == "MESH", obj.name
    mesh = obj.data
    assert len(mesh.vertices) > 0 and len(mesh.polygons) > 0, obj.name
    copy = mesh.copy()
    try:
        assert not copy.validate(verbose=True), f"Invalid mesh: {obj.name}"
    finally:
        bpy.data.meshes.remove(copy)
    if uv_name:
        layer=mesh.uv_layers.get(uv_name)
        assert layer is not None, (obj.name,uv_name)
        assert len(layer.data)==len(mesh.loops)
        assert all(0<=c<=1 for item in layer.data for c in item.uv)
    mesh.calc_loop_triangles()
    assert len(mesh.loop_triangles) > 0, obj.name

clear_scene()
boot = runpy.run_path(str(SCRIPTS / "footwear/ReferenceBoot_v2_Generate.py"))
boot["register"]()
try:
    assert bpy.ops.mesh.reference_boot_v2_build() == {"FINISHED"}
    assert len(bpy.context.selected_objects) == 2
    for obj in bpy.context.selected_objects:
        check_mesh(obj,'BootUV')
    for detail in range(3):
        for combine in (True, False):
            objs = boot["build"](bpy.context, detail=detail, eyelets=True,
                                 seams=True, pair=True, combine=combine)
            assert len(objs) >= 2
            for obj in objs:
                check_mesh(obj,'BootUV')
    clear_scene()
    fitted=boot["build"](bpy.context, detail=2, pair=True, combine=True,
                         toe_width=1.3,cuff_width=1.35,sole_height=1.25,
                         lace_style="BAR",lace_width=1.2,eyelets=True,seams=True)
    assert len(fitted)==2
    assert abs(fitted[0].location.x-fitted[1].location.x-.205)<1e-5
    for obj in fitted:check_mesh(obj,'BootUV')
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "boots-fitted.blend"))
    clear_scene()
    defaults=boot["build"](bpy.context,detail=2,pair=True,combine=True)
    for obj in defaults:check_mesh(obj,'BootUV')
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "boots.blend"))
finally:
    boot["unregister"]()
clear_scene()
runpy.run_path(str(SCRIPTS / "footwear/ReferenceBoot_Plain_Generate.py"))
assert len(bpy.context.selected_objects) == 4
for obj in bpy.context.selected_objects:
    check_mesh(obj,'BootUV')
# Verify hair safety policy and missing VRM dependency without pretending to
# test MToon itself. No add-on is installed in this runner.
clear_scene()
bpy.ops.mesh.primitive_cube_add()
obj = bpy.context.object
mat = bpy.data.materials.new("Existing")
obj.data.materials.append(mat)
hair = runpy.run_path(str(SCRIPTS / "hair_materials/VTuber_Hair_MToon.py"))
assert not hair["should_assign_base"](obj, {})
try:
    hair["setup"]()
except RuntimeError as exc:
    assert "VRM" in str(exc), str(exc)
else:
    raise AssertionError("Expected missing VRM add-on guard")
assert len(obj.material_slots) == 1
assert obj.material_slots[0].material == mat
assert all(p.material_index == 0 for p in obj.data.polygons)
print("PASS: Blender", bpy.app.version_string, "boot meshes, registration, save, hair dependency guard")

clear_scene()
strand=runpy.run_path(str(SCRIPTS/"hair_geometry/Stylized_Hair_Strip.py"))
strand["register"]()
try:
    guide=bpy.data.meshes.new("Guide")
    guide.from_pydata([(0,0,0),(0,.1,0),(.04,.2,0)],[(0,1),(1,2)],[])
    source=bpy.data.objects.new("Guide",guide)
    bpy.context.collection.objects.link(source)
    source.select_set(True)
    bpy.context.view_layer.objects.active=source
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    assert bpy.ops.mesh.stylized_hair_strip(segments=16,across=6,adaptive=False)=={"FINISHED"}
    strip=bpy.context.object
    check_mesh(strip)
    assert len(strip.data.polygons)==96 and len(strip.data.vertices)==119
    assert strip.data.uv_layers.get("HairUV") is not None
    assert len(source.data.vertices)==3 and len(source.data.edges)==2
    # Save a directly comparable open strip and a reduced-loop closed strip.
    closed=strand["build"](bpy.context,[(.08,0,0),(.08,.1,0),(.12,.2,0)],
                          segments=16,across=6,thickness=.003,adaptive=True,twist=12)
    check_mesh(closed)
    assert len(closed.data.vertices)<238
    assert any(len(p.vertices)==3 for p in closed.data.polygons)
    import bmesh
    bm=bmesh.new()
    bm.from_mesh(closed.data)
    assert all(e.is_manifold and e.is_contiguous for e in bm.edges)
    bm.free()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/"hair-strips.blend"))
finally:
    strand["unregister"]()
print("PASS: fitted boot pivots and selected-guide hair operator, UV and closed strip")
