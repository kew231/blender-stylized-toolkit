"""Check manifest, source-only archive and explicit filesystem-only permission."""
from pathlib import Path
import ast, json, zipfile, tomllib, sys, hashlib
zpath=Path(sys.argv[1])
with zipfile.ZipFile(zpath) as z:
    names=z.namelist()
    assert len(names)==len(set(names))
    assert all(not n.startswith(("/", "\\")) and ".." not in Path(n).parts for n in names)
    assert all(Path(n).suffix in {".py",".toml",".json"} or n=="LICENSE" for n in names)
    assert set(("__init__.py","blender_manifest.toml","LICENSE","runtime_i18n.py","ko_en.json")).issubset(names)
    m=tomllib.loads(z.read("blender_manifest.toml").decode())
    assert m["version"]=="0.13.0" and m["license"]==["SPDX:GPL-3.0-or-later"]
    assert set(m["permissions"])=={"files"} and not m.get("wheels")
    assert b"GNU GENERAL PUBLIC LICENSE" in z.read("LICENSE")
    blocked={"requests","urllib","http","socket","subprocess","ftplib","aiohttp","webbrowser","pip"}
    for name in names:
        if not name.endswith(".py"): continue
        tree=ast.parse(z.read(name))
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                assert not any(n.name.split(".")[0] in blocked for n in node.names),name
            elif isinstance(node,ast.ImportFrom) and not node.level:
                assert (node.module or "").split(".")[0] not in blocked,name
            elif isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
                assert node.func.id not in {"eval","exec"},name
    assert z.testzip() is None
    print(json.dumps({"archive":zpath.name,"files":len(names),"sha256":hashlib.sha256(zpath.read_bytes()).hexdigest(),"permissions":m["permissions"],"source_only":True,"catalog":len(json.loads(z.read("ko_en.json")))},indent=2))
