import bpy,sys,pathlib,json,numpy as np
from mathutils import Vector
p=pathlib.Path(sys.argv[sys.argv.index('--')+1])
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False)
items=[]
for o in bpy.data.objects:
    if o.type!='MESH' or not len(o.data.vertices):continue
    a=np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices])
    items.append(dict(name=o.name,vertices=len(a),faces=len(o.data.polygons),bounds=np.ptp(a,axis=0).tolist(),asset=bool(o.asset_data),collections=[c.name for c in o.users_collection]))
print('BUNDLE_INVENTORY '+json.dumps(items),flush=True)
