from . import addon, runtime_i18n
def register():
    runtime_i18n.register()
    try:
        addon.register()
    except Exception:
        runtime_i18n.unregister()
        raise
def unregister():
    try:
        addon.unregister()
    finally:
        runtime_i18n.unregister()
