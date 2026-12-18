import bpy, numpy as np
from mathutils.kdtree import KDTree
from character_kit import adaptive_engine as engine,surface_smooth as sm

def norm(x):return np.linalg.norm(x,axis=-1)
def normal(x,t):
    p=x[t];return np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
def band(x,ids):
    p=x[np.array(ids)];centers=p.mean(1);q=np.roll(p,-1,axis=1)
    areas=norm(np.cross(p-centers[:,None],q-centers[:,None]).sum(1))*.5
    # Capped ring strip volume; fan caps, same fixed material vertices.
    def vol(i,j,k):return (np.cross(i,j)*k).sum()/6
    V=vol(p[:-1],q[:-1],q[1:])+vol(p[:-1],q[1:],p[1:])+vol(centers[-1],p[-1],q[-1])-vol(centers[0],p[0],q[0])
    return np.array([areas[len(p)//2],np.sqrt(areas[len(p)//2]/np.pi),abs(V)])
def proxy(a,x,plan,angle):
    y=x.copy();rot=np.zeros((len(a),3));theta=np.zeros(len(a))
    for region in ('legs','arms'):
        for p,j,q,mask in plan[region]:
            d=q-j;l=norm(d);d=d/l;t=(a-j)@d
            near=(np.abs(t)<.024)&(mask>.75);center=j+(x[near]-a[near]).mean(0)
            axis=np.cross(d,[0,1 if region=='legs' else -1,0]);axis/=norm(axis)
            u=np.clip((t+.12*l)/(.24*l),0,1);w=u**3*(10-15*u+6*u*u)*mask
            h=np.deg2rad(angle)*.5;r=2*np.arctan2(w*np.sin(h),1-w+w*np.cos(h));s=np.sin(r)[:,None];c=np.cos(r)[:,None];v=x-center
            y+=(c-1)*v+s*np.cross(axis,v)+(1-c)*(v@axis)[:,None]*axis
            rot+=r[:,None]*axis
    return y,rot

def bend_report(x,y,rot,tri,rings,full):
    ans=dict(contacts=len(full(y)))
    for label,ids in rings.items():
        t=tri[np.isin(tri,ids).all(1)]
        assert len(t)==2*(len(ids)-1)*len(ids[0]), ('incomplete material strip',label,len(t))
        n=normal(x,t);ny=normal(y,t);v=rot[t].mean(1);r=norm(v)[:,None];axis=v/np.maximum(r,1e-12)
        rn=np.cos(r)*n+np.sin(r)*np.cross(axis,n)+(1-np.cos(r))*(n*axis).sum(1)[:,None]*axis
        ratio=norm(ny)/norm(n);ans[label]=dict(area_p05=np.percentile(ratio,5),min_area=ratio.min(),folds=int(((ny*rn).sum(1)<=0).sum()),volume=band(y,ids)[2]/band(x,ids)[2],section=band(y,ids)[0]/band(x,ids)[0])
    return ans

def evaluate(env,g):
    globals().update(env);globals().update(g)
    tree=KDTree(len(a))
    for i,p in enumerate(a):tree.insert(p,i)
    tree.balance();opposite=np.array([tree.find(p)[1] for p in a*[-1,1,1]])
    assert norm(a[opposite]-a*[-1,1,1]).max()<1e-5
    def evaluated(u):
        key.value=u;bpy.context.view_layer.update();mesh=ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        coords=np.empty(a.size,np.float32);mesh.vertices.foreach_get('co',coords);return coords.reshape(-1,3).astype(float)
    data['samples']=[];e,l,t,ar=ref;plan=plans[1];rest_n=normal(a,t)
    for u in [0,.25,.5,.75,1]:
        y=evaluated(u);n=normal(y,t);er=norm(y[e[:,0]]-y[e[:,1]])/l;area=norm(n)/ar
        res=norm((y-a)-sm.average(y-a,sg));head=a[:,2]>1.63;delta=(y-a)[head]
        row=dict(u=u,edge_ratio=[er.min(),er.max()],area_ratio=[area.min(),area.max()],flips=int(((rest_n*n).sum(1)<=0).sum()),degenerate=int((norm(n)<1e-12).sum()),violations=engine.distortion_counts(y,ref),new_BVH=len(full(y)),symmetry_mm=1000*norm(y[opposite]-y*[-1,1,1]).max(),head_nonrigid_mm=norm(delta-delta.mean(0)).max()*1000,protected_mm=norm(y-a)[protect>0].max(initial=0)*1000,residual_p95_mm=1000*np.percentile(res,95),junction_mm=1000*np.percentile(res[(a[:,2]>.735)&(a[:,2]<1.)],95),blend_error=norm(y-(a+u*(x-a))).max())
        for label,ids in rings.items():row[label+'_section_radius_volume']=band(y,ids)/band(a,ids)
        data['samples'].append(row)
    data['neutral_error']=norm(evaluated(0)-a).max();data['preserved']=checksum()==sha
    data['bends']={};extra={}
    for angle in (45,90,120):
        y,rot=proxy(a,x,plan,angle);data['bends'][str(angle)]=bend_report(x,y,rot,tri,rings,full)
        if angle==90:extra['bend']=y
    if hasattr(addon,'CK_OT_bend_key'):
        from character_kit import bend_key
        data['standalone']={}
        for angle in (45,90,120):
            try:
                y,rot,aux=bend_key.solve_path(a,x,plan,angle,-1,protect,c['seam_batches'],ref,full,allow_corrective=True)
                result=bend_report(x,y,rot,tri,rings,full)
                main,helper=addon.write_bend_path(ob,'Pose '+str(angle),y,aux)
                result['corrective']=helper is not None
                result['max_eval_error']=0.
                for u in np.linspace(0.,1.,17 if helper is not None else 9):
                    main.value=float(u)
                    bpy.context.view_layer.update()
                    buf=np.empty(a.size,np.float32)
                    ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices.foreach_get('co',buf)
                    actual=buf.reshape(-1,3).astype(float)
                    expected=a+u*(y-a)
                    if helper is not None:expected+=(aux-a)*(4*u*(1-u))
                    err=float(norm(actual-expected).max())
                    assert err<1e-6 and not any(engine.distortion_counts(actual,ref)) and not full(actual),(case,angle,u,err)
                    assert np.array_equal(actual[protect>0],a[protect>0])
                    result['max_eval_error']=max(err,result['max_eval_error'])
                main.value=0.
                bpy.context.view_layer.update()
                assert checksum()==sha
                if angle==90:extra['corrected']=y
                if angle==120:extra['corrected120']=y
            except ValueError as exc:
                y,rot=bend_key.transport(a,x,plan,angle,-1,protect>0,c['seam_batches']);result=dict(rejected=str(exc),raw=bend_report(x,y,rot,tri,rings,full),strain=engine.distortion_counts(y,ref))
            data['standalone'][str(angle)]=result
            print('KEY',case,angle,result,flush=True)
    print('AUDIT',case,'hip residual',row['junction_mm'],'bend90',data['bends']['90'],flush=True)
    np.savez_compressed(out/(case+'_pose.npz'),**extra)
    if not dense:
        key.value=1.;ob.show_wire=True;ob.show_all_edges=True
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(stem.with_suffix('.blend')),compress=True,copy=True)
    assert data['neutral_error']<1e-6 and data['preserved'] and all(not any(z['violations']) and not z['new_BVH'] and z['blend_error']<1e-6 for z in data['samples'])
    if mode=='test':
        assert len(data['standalone'])==3
        for angle,row in data['standalone'].items():
            assert 'rejected' not in row and not row['contacts'] and not row['knee']['folds'] and not row['elbow']['folds'],(case,angle,row)
