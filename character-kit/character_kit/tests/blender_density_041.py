import bpy,numpy as np,sys,pathlib
root=pathlib.Path(sys.argv[sys.argv.index('--')+1])
for name,kind in [('fem_A55narrow','low'),('masc_T','high')]:
    f=np.load(root/(name+'.npz'),allow_pickle=True);a=f['base'];faces=f['faces']
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(a.tolist(),[],[tuple(x) for x in faces]);mesh.update()
    o=bpy.data.objects.new(name,mesh);bpy.context.scene.collection.objects.link(o);bpy.context.view_layer.objects.active=o;o.select_set(True)
    if kind=='low':
        m=o.modifiers.new('reduce','DECIMATE');m.ratio=.45
    else:
        m=o.modifiers.new('sub','SUBSURF');m.subdivision_type='SIMPLE';m.levels=1
    bpy.ops.object.modifier_apply(modifier=m.name)
    out=np.array([tuple(v.co) for v in o.data.vertices]);ff=np.array([tuple(p.vertices) for p in o.data.polygons],dtype=object)
    distal=[]
    for k in ['distal_neg','distal_pos']:
        pt=a[f[k]].mean(0)
        distal.append(np.argsort(np.linalg.norm(out-pt,axis=1))[:30])
    np.savez(root/(name+'_'+kind+'.npz'),base=out,faces=ff,distal_neg=distal[0],distal_pos=distal[1])
    print(kind,len(out),flush=True)
    bpy.data.objects.remove(o,do_unlink=True)
