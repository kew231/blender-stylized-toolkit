"""Produce a byte-identical legacy add-on ZIP locally and on Actions."""
from pathlib import Path
import hashlib, zipfile
root=Path(__file__).resolve().parents[1]
package=root/'Character_Kit_0.12.1_Freeform.zip'

def build():
    with zipfile.ZipFile(package,'w') as z:
        for src in sorted((root/'character_kit').glob('*.py')):
            entry=zipfile.ZipInfo('character_kit/'+src.name)
            entry.create_system=3
            entry.external_attr=0o100644<<16
            z.writestr(entry,src.read_bytes())
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None and 'character_kit/__init__.py' in z.namelist()
        assert all(z.read(path)==(root/path).read_bytes() for path in z.namelist())
    print('FREEFORM ADDON SHA256',hashlib.sha256(package.read_bytes()).hexdigest(),flush=True)
    return package

if __name__=='__main__':build()
