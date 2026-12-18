import sys,os,ast,json,hashlib,time,ctypes
from pathlib import Path
sys.dont_write_bytecode=True
import bpy,numpy as np
root=Path(__file__).resolve().parents[1]
stage,cases,mode=sys.argv[sys.argv.index('--')+1:]
if mode=='test':
    assert bpy.app.version[:2]==(5,3),bpy.app.version_string
    if not stage.isidentifier() or stage=='base' or (root/'results'/stage).exists():
        raise ValueError('Use a fresh test stage')
out=root/'results'/stage;out.mkdir(parents=True,exist_ok=True)
src=root/'backup' if stage=='base' else (out/'source' if (out/'source/character_kit').exists() else root)
sys.path[:0]=[str(src),str(root/'qa')]
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.tolist()),encoding='utf8')
if mode=='probe':
    index={}
    for f in sorted((src/'character_kit').glob('*')):
        if f.is_dir(): continue
        s=f.read_text(encoding='utf-8-sig');d=index[f.name]=dict(lines=len(s.splitlines()),sha=hashlib.sha256(f.read_bytes()).hexdigest())
        if f.suffix=='.py':
            m=ast.parse(s);compile(m,str(f),'exec');d.update(doc=ast.get_docstring(m),defs={n.name:n.lineno for n in m.body if hasattr(n,'name')},imports=[ast.unparse(n) for n in m.body if isinstance(n,(ast.Import,ast.ImportFrom))])
        else:d['headers']=[s for s in s.splitlines() if s.startswith('#')]
        print(f.name,d['lines'],(d.get('doc') or '')[:68])
    save(out/'inventory.json',index)
import character_kit as ck
from character_kit import addon,large_body_quality as quality,large_body as lb,surface_smooth as smooth,adaptive_engine as engine
ck.register()
print('REGISTERED',ck.bl_info['version'],bpy.app.version_string,np.__version__,ck.__file__,flush=True)
try:
    if mode!='probe':
        from suite import execute
        execute(globals())
finally:ck.unregister()
