# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.x + VRM Add-on: selected hair only. Run in Object Mode.
SETUP: adds base/accent/highlight slots; existing face assignments are protected by default.
RED_SELECTED / HIGHLIGHT_SELECTED / BASE_SELECTED: in Edit Mode select faces,
then run to assign the corresponding material without changing geometry.
"""
import bpy
import bmesh

# -------------------- 사용자 설정 --------------------
MODE = 'SETUP'  # SETUP / RED_SELECTED / HIGHLIGHT_SELECTED / BASE_SELECTED
REPLACE_EXISTING_ON_FIRST_SETUP = False  # Opt in to replacing existing face assignments.
BASE_HEX = '#33343C'
SHADE_HEX = '#191A22'
RED_HEX = '#A32935'
RED_SHADE_HEX = '#581722'
HIGHLIGHT_HEX = '#4B4C56'
HIGHLIGHT_SHADE_HEX = '#292A34'
OUTLINE_HEX = '#14141B'
RIM_HEX = '#30313B'
TOONY = 0.90
SHIFT = -0.05
GI_EQUALIZATION = 0.80
OUTLINE_WIDTH = 0.0012  # meters, for a human-sized VRM
OUTLINE_LIGHTING_MIX = 0.30
RIM_POWER = 3.0
RIM_LIGHTING_MIX = 0.80
DOUBLE_SIDED = True
# ----------------------------------------------------

NAMES = ('VT_Hair_Base_MToon', 'VT_Hair_Red_MToon', 'VT_Hair_Highlight_MToon')
TAG = 'vtuber_hair_mtoon_v1'


def linear_hex(value):
    value = value[1:] if value.startswith('#') else value
    if len(value) != 6 or any(c not in '0123456789abcdefABCDEF' for c in value):
        raise ValueError('HEX 색상은 6자리여야 합니다.')
    def linear(x):
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
    return tuple(linear(int(value[i:i+2], 16) / 255.0) for i in (0, 2, 4))


def make_material(name, base, shade):
    # Do not modify any existing material, even if shared with another mesh.
    mat = bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
        mat.vrm_addon_extension.mtoon1.enabled = True
        g = mat.vrm_addon_extension.mtoon1
        m = g.extensions.vrmc_materials_mtoon
        g.alpha_mode = 'OPAQUE'
        g.double_sided = DOUBLE_SIDED
        base_rgba = (*linear_hex(base), 1.0)
        g.pbr_metallic_roughness.base_color_factor = base_rgba
        g.emissive_factor = (0.0, 0.0, 0.0)
        m.shade_color_factor = linear_hex(shade)
        m.shading_toony_factor = TOONY
        m.shading_shift_factor = SHIFT
        m.gi_equalization_factor = GI_EQUALIZATION
        m.outline_width_mode = 'worldCoordinates' if OUTLINE_WIDTH > 0 else 'none'
        m.outline_width_factor = OUTLINE_WIDTH
        m.outline_color_factor = linear_hex(OUTLINE_HEX)
        m.outline_lighting_mix_factor = OUTLINE_LIGHTING_MIX
        m.parametric_rim_color_factor = linear_hex(RIM_HEX)
        m.parametric_rim_fresnel_power_factor = RIM_POWER
        m.parametric_rim_lift_factor = 0.0
        m.rim_lighting_mix_factor = RIM_LIGHTING_MIX
        mat.diffuse_color = base_rgba
        mat[TAG] = name
        return mat
    except Exception:
        bpy.data.materials.remove(mat)
        raise


def get_owned_slots(obj):
    result = {}
    for i, slot in enumerate(obj.material_slots):
        mat = slot.material
        tag = mat.get(TAG) if mat is not None else None
        if tag in NAMES:
            result.setdefault(tag, i)
    return result


def should_assign_base(obj, owned_slots):
    """Auto-assign only on new, unassigned meshes or explicit first-run opt-in."""
    return not owned_slots and (
        REPLACE_EXISTING_ON_FIRST_SETUP or
        not any(slot.material is not None for slot in obj.material_slots)
    )


def setup():
    if bpy.context.mode != 'OBJECT':
        raise RuntimeError('SETUP은 오브젝트 모드에서 실행하세요.')
    objs = [o for o in bpy.context.selected_objects if o.type == 'MESH']
    if not objs:
        raise RuntimeError('머리카락 메시 오브젝트를 선택하세요.')
    if any(o.data.users > 1 or o.data.library or o.library for o in objs):
        raise RuntimeError('공유 또는 링크된 메시가 있습니다. 다른 오브젝트 보호를 위해 중단합니다.')
    # Verify add-on before touching mesh material assignments.
    if not hasattr(bpy.types.Material, 'vrm_addon_extension'):
        # Some registrations expose RNA only via an instance.
        probe = bpy.data.materials.new('__Hair_MToon_probe__')
        ok = hasattr(probe, 'vrm_addon_extension')
        bpy.data.materials.remove(probe)
        if not ok:
            raise RuntimeError('VRM Add-on for Blender를 먼저 설치/활성화하세요.')
    mats = []
    try:
        for name, base, shade in zip(NAMES, (BASE_HEX, RED_HEX, HIGHLIGHT_HEX),
                                    (SHADE_HEX, RED_SHADE_HEX, HIGHLIGHT_SHADE_HEX)):
            mats.append(make_material(name, base, shade))
    except Exception:
        for mat in mats:
            if mat.users == 0:
                bpy.data.materials.remove(mat)
        raise
    for obj in objs:
        old = get_owned_slots(obj)
        assign_base = should_assign_base(obj, old)
        slots = {}
        for name, mat in zip(NAMES, mats):
            if name in old:
                i = old[name]
                # Replace only our own slots. Keep existing red/highlight face assignments.
                obj.material_slots[i].material = mat
            else:
                obj.data.materials.append(mat)
                i = len(obj.material_slots) - 1
            slots[name] = i
        if assign_base:
            for poly in obj.data.polygons:
                poly.material_index = slots[NAMES[0]]
        # On subsequent runs, keep all face assignments, including unrelated
        # materials. Only the toolkit's own material slots were replaced.
        obj.active_material_index = slots[NAMES[0]]
        obj.data.update()
        print('[Hair MToon] {}: {} faces, slots {}'.format(obj.name, len(obj.data.polygons), slots))
    return f'머리카락 {len(objs)}개 설정 완료. 빨강/하이라이트 재질은 면 선택 후 할당하세요.'


def assign_selected(name):
    if bpy.context.mode != 'EDIT_MESH':
        raise RuntimeError('편집 모드에서 원하는 면을 선택한 후 실행하세요.')
    objs = [o for o in bpy.context.objects_in_mode_unique_data if o.type == 'MESH']
    if not objs:
        raise RuntimeError('선택한 메시가 없습니다.')
    plans = []
    for obj in objs:
        if obj.data.users > 1 or obj.data.library or obj.library:
            raise RuntimeError('공유/링크 메시에는 적용하지 않습니다.')
        slots = get_owned_slots(obj)
        if name not in slots:
            raise RuntimeError(f'{obj.name}: 먼저 SETUP을 실행하세요.')
        bm = bmesh.from_edit_mesh(obj.data)
        plans.append((obj, bm, slots[name]))
    count = 0
    for obj, bm, index in plans:
        for face in bm.faces:
            if face.select and not face.hide:
                face.material_index = index
                count += 1
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
    return f'{count}개 선택 면에 {name} 적용 완료.'


def main():
    if MODE == 'SETUP':
        message = setup()
    elif MODE in ('RED_SELECTED', 'HIGHLIGHT_SELECTED', 'BASE_SELECTED'):
        message = assign_selected({'RED_SELECTED': NAMES[1], 'HIGHLIGHT_SELECTED': NAMES[2],
                                   'BASE_SELECTED': NAMES[0]}[MODE])
    else:
        raise ValueError('MODE 값이 올바르지 않습니다.')
    print(message)
    def draw(self, context):
        self.layout.label(text=message)
    if not bpy.app.background:
        bpy.context.window_manager.popup_menu(draw, title='Hair MToon', icon='INFO')


if __name__ == '__main__':
    main()
