bl_info = {
    'name': 'Character Kit | Morph Rig',
    'author': 'OpenAI / Character Kit',
    'version': (0, 11, 1),
    'blender': (4, 2, 0),
    'location': '3D View > Sidebar > Character Kit',
    'description': 'Register custom character meshes, paint morph controls, attach reusable parts, and save local kits.',
    'category': 'Object',
}

import bpy
from . import addon

def register():
    addon.register()

def unregister():
    addon.unregister()
