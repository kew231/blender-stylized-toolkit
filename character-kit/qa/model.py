"""Procedural, manifold half-body loft with shared armpit and crotch boundaries."""
import bpy,bmesh,numpy as np
from math import pi,cos,sin

def subdivided_rings(a, rings, factor=4):
    """Recover the actual material grid in a two-level SIMPLE subdiv fixture.

    The original coarse ring IDs exist but no longer share triangles. Map
    each bilinear quad grid to the dense mesh, including the closing edge.
    """
    from mathutils.kdtree import KDTree
    tree=KDTree(len(a))
    for i,point in enumerate(a):tree.insert(point,i)
    tree.balance();result={}
    for name,coarse in rings.items():
        p=a[np.asarray(coarse)];q=np.roll(p,-1,axis=1)
        across=np.arange(factor)[None,None,:,None]/factor
        rows=(p[:,:,None,:]*(1-across)+q[:,:,None,:]*across).reshape(len(p),-1,3)
        along=np.arange(factor)[None,:,None,None]/factor
        grid=rows[:-1,None]*(1-along)+rows[1:,None]*along
        grid=np.concatenate((grid.reshape(-1,rows.shape[1],3),rows[-1:]))
        ids=np.array([tree.find(point)[1] for point in grid.reshape(-1,3)]).reshape(grid.shape[:2])
        assert np.max(np.linalg.norm(a[ids]-grid,axis=-1))<2e-6 and len(np.unique(ids))==ids.size
        assert np.array_equal(ids[::factor,::factor],coarse)
        result[name]=ids.tolist()
    return result

def build(male,angle,dense):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    vs=[];fs=[];rings={};ctrl={};mirror={}
    def vert(x,y,z):
        vs.append((x if abs(x)>1e-8 else 0,y,z));return len(vs)-1
    def bridge(a,b,skip=()):
        m=len(a)
        for i in range(m):
            if i not in skip:fs.append((a[i],a[(i+1)%m],b[(i+1)%m],b[i]))
    def anchor(name,x,y,z):
        for side in ((-1,1) if x else (0,)):
            mat=np.eye(4);mat[:3,3]=[side*x,y,z];ctrl[name+str(side)]=dict(rest=mat.tolist(),region=name,weight_method='ARM_CHAIN',weight_source='AUTO')
    def profile(t,knots):return [np.interp(t,k[0],v) for k in [np.array(knots).T] for v in k[1:]]
    anchor('PELVIS_VOLUME',0,0,.927);anchor('WAIST',0,0,1.09);anchor('NECK',0,0,1.536)
    anchor('ANKLE',.111,0,.095);anchor('KNEE',.111,-.009,.488)
    hip=.182 if male else .195; chest=.19 if male else .165; waist=.147 if male else .123; shoulder=.213 if male else .193
    body=[(.812,.175,.085,.017),(.91,hip,.123,.017),(1.0,hip*.9,.112,.012),(1.09,waist,.093,0),(1.22,chest*.93,.114,0),(1.30,chest,.13,-.008),(1.37,chest,.109,0),(1.44,shoulder,.088,.006),(1.48,.157,.075,.006),(1.515,.063,.058,0),(1.56,.055,.06,0),(1.58,.058,.085,-.02),(1.64,.084,.10,-.012),(1.725,.09,.102,0),(1.786,.062,.071,0),(1.806,.025,.038,0)]
    rows=[];zz=np.r_[np.linspace(.812,1.33,23),np.linspace(1.36,1.45,4),np.linspace(1.47,1.806,21)]
    for i,z in enumerate(zz):
        rx,ry,cy=profile(z,body);row=[]
        for j,t in enumerate(np.linspace(-pi/2,pi/2,17)):
            if 22<i<26 and 6<j<10:row.append(None);continue
            y=cy+ry*sin(t)-.023*np.exp(-((z-1.665)/.019)**2-((t+pi/2)/.20)**2)
            if not male:y-=.029*np.exp(-((z-1.288)/.048)**2-((t+1.02)/.34)**2)
            row.append(vert(rx*cos(t),y,z))
        if i:bridge(rows[-1],row,[16]+(list(range(6,10)) if 22<i<=26 else []))
        rows.append(row)
    top=vert(0,0,1.812)
    for i in range(16):fs.append((row[i],row[i+1],top))
    root=rows[0]+[vert(0,y,.794) for y in (.055,.014,-.028)]
    leg=[(.009,.046,.115,-.064),(.041,.054,.139,-.073),(.065,.045,.097,-.035),(.095,.036,.044,0),(.165,.039,.043,.006),(.30,.060,.067,.015),(.37,.056,.065,.009),(.447,.047,.054,-.004),(.488,.051,.057,-.009),(.53,.053,.059,-.004),(.64,.071,.078,.004),(.745,.083,.093,.008),(.79,.085,.093,.012)]
    last=None;rings['knee']=[]
    for z in np.r_[np.linspace(.009,.095,6),np.linspace(.11465,.488,20),np.linspace(.508,.788,15)]:
        rx,ry,cy=profile(z,leg);row=[]
        for j,t in enumerate(np.linspace(-pi/2,3*pi/2,20,endpoint=False)):
            blend=np.clip((z-.69)/.12,0,1);u=t+blend*(min(j,16)*pi/16-pi/2-t)*.75
            x=.111-.019*blend+(rx+(.005 if not male else 0)*blend)*cos(u)
            y=cy+ry*sin(u)-.009*np.exp(-((z-.488)/.019)**2)*max(0,-sin(u))**6
            row.append(vert(x,y,z))
        if last is not None:bridge(last,row)
        else:fs.append(tuple(row))
        last=row
        if abs(z-.488)<.081:rings['knee'].append(row)
    bridge(last,root)
    opening=rows[22][6:10]+[rows[i][10] for i in range(22,26)]+rows[26][10:6:-1]+[rows[i][6] for i in range(26,22,-1)]
    d=np.array([cos(angle),0,-sin(angle)]);v=np.array([sin(angle),0,cos(angle)]);p=np.array([shoulder,0,1.395]);
    for name,t in zip(('SHOULDER','ELBOW','WRIST'),(0,.312,.584)):anchor(name,*(p+t*d))
    arm=[(.0,.068,.074),(.053,.069,.076),(.12,.054,.059),(.19,.055,.06),(.276,.039,.043),(.312,.041,.041),(.37,.047,.048),(.47,.036,.037),(.584,.024,.032),(.645,.022,.044),(.72,.016,.039),(.754,.009,.029)]
    rings['elbow']=[];last=opening
    for t in np.r_[np.linspace(.029,.312,16),np.linspace(.329,.584,16),np.linspace(.604,.754,9)]:
        ry,rv=profile(t,arm);scale=(1 if male else .91);row=[vert(*(p+t*d+v*rv*scale*sin(u)+np.array([0,ry*scale*cos(u),0]))) for u in np.arange(16)*pi/8-3*pi/4];bridge(last,row);last=row
        if abs(t-.312)<.076:rings['elbow'].append(row)
    fs.append(tuple(last))
    for i,(x,y,z) in enumerate(list(vs)):mirror[i]=vert(-x,y,z) if x else i
    fs.extend([tuple(mirror[i] for i in reversed(f)) for f in list(fs)])
    mesh=bpy.data.meshes.new('Synthetic loft');mesh.from_pydata(vs,[],fs);mesh.update();bm=bmesh.new();bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));assert all(e.is_manifold for e in bm.edges)
    for _ in range(3):bmesh.ops.smooth_vert(bm,verts=list(bm.verts),factor=.46,use_axis_x=True,use_axis_y=True,use_axis_z=True)
    if bm.calc_volume(signed=True)<0:bmesh.ops.reverse_faces(bm,faces=list(bm.faces))
    bm.to_mesh(mesh);bm.free();ob=bpy.data.objects.new('CK synthetic | '+('M' if male else 'F'),mesh);bpy.context.collection.objects.link(ob);bpy.context.view_layer.objects.active=ob;ob.select_set(True)
    if dense:
        mod=ob.modifiers.new('Fixture density','SUBSURF');mod.levels=2;mod.subdivision_type='SIMPLE';bpy.ops.object.modifier_apply(modifier=mod.name)
    mesh=ob.data;mesh.uv_layers.new(name='FixtureUV');a=np.empty(len(mesh.vertices)*3,np.float32);mesh.vertices.foreach_get('co',a);a=a.reshape(-1,3).astype(float)
    ids=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',ids);mesh.uv_layers.active.data.foreach_set('uv',((a[ids][:,[0,2]]+[1,0])*.5).astype('f').ravel())
    ob.vertex_groups.new(name='Manual.test').add(np.flatnonzero(a[:,2]>1.68).tolist(),.75,'REPLACE')
    ob.shape_key_add(name='Basis');ob['landmarks']=__import__('json').dumps(ctrl)
    weights={}
    for side in (-1,1):
        t=np.clip((side*a[:,0]-shoulder+.066)/.135,0,1);t=t*t*(3-2*t);t*=np.clip((a[:,2]-1.16)/.16,0,1) if not angle else np.clip((a[:,2]+side*a[:,0]*np.tan(angle)-1.22)/.18,0,1)
        weights['SHOULDER'+str(side)]=t
    if dense:rings=subdivided_rings(a,rings)
    return ob,a,ctrl,weights,rings
