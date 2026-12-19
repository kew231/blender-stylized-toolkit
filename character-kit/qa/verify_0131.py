"""Verify the published 0.13.1 archive against its source files."""
from pathlib import Path
import ast
import hashlib
import tomllib
import zipfile

root = Path(__file__).resolve().parents[1]
archive = root / "releases" / "character_kit-0.13.1.zip"
source = root / "character_kit"
expected = "f372b9fa637195536e50dff54c60675a0c809aa60e248c7f02e46c75bfbf59d2"
assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected
with zipfile.ZipFile(archive) as package:
    assert package.testzip() is None
    assert len(package.namelist()) == len(set(package.namelist()))
    for name in package.namelist():
        assert "/" not in name and "\\" not in name
        data = package.read(name)
        assert data == (source / name).read_bytes(), name
        if name.endswith(".py"):
            ast.parse(data, filename=name)
    manifest = tomllib.loads(package.read("blender_manifest.toml").decode())
    assert manifest["version"] == "0.13.1"
    assert "Mesh" not in manifest["tags"]
    assert "platforms" not in manifest
print("Character Kit 0.13.1 package verified")
