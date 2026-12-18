from model import build
import numpy as np, time,sys,ctypes,hashlib
import bpy
from character_kit import addon,large_body_quality as quality,large_body as lb,surface_smooth as smooth,adaptive_engine as engine
CASES={
'bulk':(False,0,False,[18,26,34,26,30,45,43,-18,-16,-18,-16,-7,0]),
'muscle':(True,30,False,[24,24,-18,12,15,50,35,12,-12,12,-14,0,0]),
'lean':(False,32,False,[-12,-22,-25,-16,-16,-32,-33,-12,10,9,15,4,0]),
'normal':(True,0,False,[0,0,0,0,0,0,0,0,0,0,0,0,0]),
'hip':(False,0,False,[0,0,0,50,0,0,0,0,0,0,0,0,0]),
'arm':(True,0,False,[0,0,0,0,0,50,0,0,0,0,0,0,0]),
'short':(True,0,False,[0,0,0,0,0,0,0,-40,-40,-40,-40,0,0]),
'dense':(True,30,True,[16,15,-12,12,10,23,18,5,-5,8,-5,4,0]),
}
def peak():
    if sys.platform.startswith('linux'):
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2)
    class Counter(ctypes.Structure):_fields_=[('cb',ctypes.c_uint32),('fault',ctypes.c_uint32),('peak',ctypes.c_size_t),('rest',ctypes.c_size_t*7)]
    m=Counter();assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(m),ctypes.sizeof(m));return round(m.peak/1048576,2)
def execute(g):
    globals().update(g)
    for case in (CASES if cases=='all' else cases.split(',')):
        male,degrees,dense,inp=CASES[case];v=np.array(inp)*.01
        ob,a,ctrl,w,rings=build(male,np.deg2rad(degrees),dense);me=ob.data
        edges=np.array([list(e.vertices) for e in me.edges]);tri=np.array([list(t.vertices) for t in me.loop_triangles]);faces=[list(f.vertices) for f in me.polygons]
        def checksum():
            uv=np.empty(2*len(me.loops),'f');me.uv_layers.active.data.foreach_get('uv',uv)
            return hashlib.sha256(uv.tobytes()+str([tuple(p.vertices) for p in me.polygons]).encode()+str([(x.index,gr.group,gr.weight) for x in me.vertices for gr in x.groups]).encode()).hexdigest()
        sha=checksum();ref=engine.distortion_reference(a,edges,tri);sg=smooth.prepare(a,edges);protect=np.zeros(len(a));protect[a[:,2]>1.68]=1 if not any(inp[9:]) else 0
        c=dict(base=a,triangles=tri,geometry_ref=dict(base=a,faces=faces,edges=edges,diag=np.linalg.norm(np.ptp(a,axis=0))))
        graph=addon.weight_graph(c,True);query=addon.overlap_query(c);full=addon.overlap_query(c,True);before=c['geometry_ref']['baseline_overlap_pairs'];plans=quality.prepare(a,ctrl,0,w,graph)
        print(case,len(a),len(tri),'initial BVH',len(before),'example',[(a[tri[i]].mean(0).round(3),a[tri[j]].mean(0).round(3)) for i,j in sorted(before)[:2]],flush=True)
        if mode=='model':continue
        if mode=='diag':
            from diagnose import diagnose
            x=np.load(root/'results/base'/f'{case}.npz')['x'];diagnose(locals());continue
        assert not before
        if mode=='trace':
            import linecache
            def track(frame,event,arg):
                if frame.f_code is quality.solve.__code__ and event=='line' and 907<=frame.f_lineno<=948:
                    z=frame.f_locals;mm=z.get('mm') or {};print(frame.f_lineno,linecache.getline(frame.f_code.co_filename,frame.f_lineno).strip()[:30],mm.get('normalized_roughness'),mm.get('normalized_transition_p95'))
                return track if frame.f_code is quality.solve.__code__ else None
            sys.settrace(track)
        stem=out/case;t=time.perf_counter();m={}
        if mode=='audit':
            cached=json.loads(stem.with_suffix('.json').read_text(encoding='utf8'));npz=np.load(stem.with_suffix('.npz'));assert np.array_equal(a,npz['a']) and cached['mesh_hash']==sha and cached['input']==inp
            x=npz['x'];m=cached['solver'];elapsed=cached['solver_seconds']
        else:
            if v.any():x,m=quality.solve(a,plans,v,protect,c['seam_batches'],ref,sg,query,tri,full,front=-1)
            else:x=a.copy()
            elapsed=time.perf_counter()-t
        print(case,'solver',round(elapsed,3),m.get('method'),m.get('factor'),m.get('query_calls'),flush=True)
        addon.detail_key_write(ob,'CK '+case,x);key=me.shape_keys.key_blocks[-1];assert checksum()==sha
        data=dict(version=bpy.app.version_string,case=case,input=inp,male=male,angle=degrees,mesh_hash=sha,vertices=len(a),triangles=len(tri),base_contacts=len(before),solver_seconds=elapsed,peak_MiB=peak(),solver=m)
        if mode=='audit':data=cached
        save(stem.with_suffix('.json'),data)
        np.savez_compressed(stem.with_suffix('.npz'),a=a,x=x,tri=tri,edges=edges,**rings)
        if mode!='solve':
            from audit import evaluate
            evaluate(locals(),g);save(stem.with_suffix('.json'),data)
        print('SAVED',stem,flush=True)
