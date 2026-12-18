"""Stage reproducible extension source; legacy package and geometry code remain unchanged."""
from pathlib import Path
import ast, re, shutil, json, sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "character_kit"
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "extension-stage" / "character_kit"
CAT = json.loads((HERE / "ko_en.json").read_text(encoding="utf-8"))

def transform(source):
    raw = source.encode("utf-8")
    lines = raw.splitlines(keepends=True)
    offsets = [0]
    for line in lines: offsets.append(offsets[-1] + len(line))
    tree = ast.parse(source)
    replacements = []
    def wrap(node, fn):
        start = offsets[node.lineno-1]+node.col_offset
        end = offsets[node.end_lineno-1]+node.end_col_offset
        replacements.append((start,end,fn.encode()+b"("+raw[start:end]+b")"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func,ast.Name) and func.id.endswith("Property"):
                for k in node.keywords:
                    if k.arg in ("name","description"): wrap(k.value,"_i18n.english")
                    elif k.arg=="items" and func.id=="EnumProperty": wrap(k.value,"_i18n.items")
            elif isinstance(func,ast.Attribute) and func.attr in ("label","operator","prop","prop_search","menu"):
                for k in node.keywords:
                    if k.arg=="text": wrap(k.value,"_i18n.display")
            elif isinstance(func,ast.Name) and func.id=="fold" and len(node.args)>=4:
                wrap(node.args[3],"_i18n.display")
            elif isinstance(func,ast.Attribute) and func.attr=="report" and len(node.args)>=2:
                wrap(node.args[1],"_i18n.display")
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ("bl_label","bl_description") for t in node.targets):
            wrap(node.value,"_i18n.english")
    # No overlapping edits; keep original line numbers and implementation for review.
    for a,b,rep in sorted(replacements,reverse=True):
        raw=raw[:a]+rep+raw[b:]
    result=raw.decode()
    result=result.replace("import bpy\n","import bpy\nfrom . import runtime_i18n as _i18n\n",1)
    result=result.replace("VERSION='0.12.2'","VERSION='0.13.0'")
    # Extension uses correct namespace and an upgrade-safe user storage path.
    result=result.replace("if not path: path=str(Path.home()/'CharacterKitLibrary')","if not path: path=bpy.utils.extension_path_user(__package__, path='library', create=True)")
    # Preserve compatibility: only UI text is transformed, not persisted data or IDs.
    ast.parse(result)
    return result

def main():
    if OUT.exists(): shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for path in sorted(SOURCE.glob("*.py")):
        if path.name=="__init__.py": continue
        if path.name=="addon.py":
            (OUT/path.name).write_text(transform(path.read_text(encoding="utf-8")),encoding="utf-8")
        else: shutil.copyfile(path, OUT/path.name)
    for name in ("blender_manifest.toml","runtime_i18n.py","ko_en.json"):
        shutil.copyfile(HERE/name, OUT/name)
    shutil.copyfile(ROOT.parent/"LICENSE", OUT/"LICENSE")
    (OUT/"__init__.py").write_text("""from . import addon, runtime_i18n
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
""",encoding="utf-8")
    # Package is source-only and has no bundled binaries, fixtures, test data or private assets.
    for p in OUT.glob("*.py"): compile(p.read_text(encoding="utf-8"),p.name,"exec")
    print("STAGED", OUT, len(list(OUT.iterdir())), "files", len(CAT), "catalog entries")
if __name__=="__main__": main()
