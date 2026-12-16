# SPDX-License-Identifier: GPL-3.0-or-later
"""Export the actual CI .blend samples to an offline topology viewer and PNGs.
No geometry is regenerated; original mesh edges (not triangulation diagonals)
are exported. PNGs are orthographic software rasterizations of these meshes.
"""
import json
import math
import pathlib
import struct
import zlib

import bpy
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/"ci-results"
MODELS={}

def extract(filename, label, az, el):
    bpy.ops.wm.open_mainfile(filepath=str(OUT/filename))
    vertices=[];faces=[];triangles=[];edges=[];objects=[]
    for obj in sorted(bpy.context.scene.objects,key=lambda ob:ob.name):
        if obj.type!="MESH" or not len(obj.data.polygons):
            continue
        mesh=obj.data
        mesh.calc_loop_triangles()
        offset=len(vertices)
        vertices.extend([list(obj.matrix_world @ v.co) for v in mesh.vertices])
        faces.extend([[offset+i for i in p.vertices] for p in mesh.polygons])
        triangles.extend([[offset+i for i in t.vertices] for t in mesh.loop_triangles])
        edges.extend([[offset+i for i in e.vertices] for e in mesh.edges])
        objects.append(dict(name=obj.name,vertices=len(mesh.vertices),faces=len(mesh.polygons)))
    assert vertices and faces and triangles and edges, filename
    assert all(0<=i<len(vertices) for seq in (faces,triangles,edges) for f in seq for i in f)
    return dict(label=label,source=filename,blender=bpy.app.version_string,
                vertices=vertices,faces=faces,triangles=triangles,edges=edges,objects=objects,
                azimuth=az,elevation=el)

def png(path, pixels):
    h,w,_=pixels.shape
    def chunk(typ,data):
        return struct.pack(">I",len(data))+typ+data+struct.pack(">I",zlib.crc32(typ+data)&0xffffffff)
    data=b"".join(b"\x00"+row.tobytes() for row in pixels)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+
                     chunk(b"IDAT",zlib.compress(data,6))+chunk(b"IEND",b""))

def raster(model,az,el,wire,w=800,h=600):
    v=np.asarray(model["vertices"],dtype=np.float64)
    v-=.5*(v.max(axis=0)+v.min(axis=0))
    v/=max(np.linalg.norm(v,axis=1).max(),1e-9)
    a,e=map(math.radians,(az,el))
    right=np.array([math.cos(a),math.sin(a),0.])
    forward=np.array([math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)])
    up=np.cross(forward,right)
    scale=.44*min(w,h)
    projected=np.column_stack((w*.5+scale*(v@right),h*.5-scale*(v@up),v@forward))
    depth=np.full((h,w),-np.inf)
    image=np.full((h,w,3),(48,51,57),dtype=np.uint8)
    for tri in model["triangles"]:
        p=projected[tri]
        x0=max(0,int(np.floor(p[:,0].min())));x1=min(w-1,int(np.ceil(p[:,0].max())))
        y0=max(0,int(np.floor(p[:,1].min())));y1=min(h-1,int(np.ceil(p[:,1].max())))
        if x0>x1 or y0>y1: continue
        a,b,c=p
        det=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(det)<1e-10: continue
        Y,X=np.ogrid[y0:y1+1,x0:x1+1]
        X=X+.5;Y=Y+.5
        u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/det
        t=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/det
        q=1-u-t
        z=u*a[2]+t*b[2]+q*c[2]
        dz=depth[y0:y1+1,x0:x1+1]
        mask=(u>=-1e-8)&(t>=-1e-8)&(q>=-1e-8)&(z>dz)
        dz[mask]=z[mask]
        normal=np.cross(v[tri[1]]-v[tri[0]],v[tri[2]]-v[tri[0]])
        normal/=max(np.linalg.norm(normal),1e-12)
        light=.65*forward+.55*up-.35*right
        shade=.48+.48*abs(float(normal@light))
        rgb=np.clip(np.array([208,211,219])*shade,0,255).astype(np.uint8)
        image[y0:y1+1,x0:x1+1][mask]=rgb
    if wire:
        for i,j in model["edges"]:
            a,b=projected[[i,j]]
            n=max(2,int(np.linalg.norm(b[:2]-a[:2])*2)+1)
            samples=a+(b-a)*np.linspace(0,1,n)[:,None]
            x=np.floor(samples[:,0]).astype(int);y=np.floor(samples[:,1]).astype(int)
            good=(x>=0)&(x<w)&(y>=0)&(y<h)
            x,y,z=x[good],y[good],samples[good,2]
            visible=z>=depth[y,x]-.008
            image[y[visible],x[visible]]=(18,20,24)
    return image

def main():
    for key,filename,label,az,el in (
        ("boots","boots.blend","Boot generator v2.1.0",35,23),
        ("hair","hair-strips.blend","Hair strips v1.0.0",25,70),
    ):
        model=extract(filename,label,az,el)
        MODELS[key]=model
        # Two exact-geometry orthographic views: solid left, original-edge wire right.
        solid=raster(model,az,el,False)
        wire=raster(model,az,el,True)
        divider=np.full((solid.shape[0],8,3),[74,77,83],dtype=np.uint8)
        png(OUT/(key+"-preview.png"),np.concatenate((solid,divider,wire),axis=1))
        # Exact source .blend is included; GLB is a convenient triangulated interchange.
        bpy.ops.object.select_all(action="DESELECT")
        for obj in bpy.context.scene.objects:
            if obj.type=="MESH" and len(obj.data.polygons):
                obj.select_set(True)
        result=bpy.ops.export_scene.gltf(filepath=str(OUT/(key+".glb")),export_format="GLB",use_selection=True)
        assert "FINISHED" in result and (OUT/(key+".glb")).stat().st_size>100
        print("PREVIEW",key,"vertices",len(model["vertices"]),"faces",len(model["faces"]),
              "edges",len(model["edges"]),"triangles",len(model["triangles"]))
    payload=json.dumps(MODELS,ensure_ascii=True,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    template=(ROOT/"viewer"/"index.html").read_text(encoding="utf-8")
    assert template.count("__MODEL_DATA__")==1
    (OUT/"index.html").write_text(template.replace("__MODEL_DATA__",payload),encoding="utf-8")
    (OUT/"mesh-data.json").write_text(payload,encoding="utf-8")
    print("PASS: exported exact Blender meshes, two PNG previews, GLB and standalone viewer")

if __name__=="__main__":
    main()
