# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference Boot - custom geometry traced from the supplied turnaround.
Geometry is in metres. X lateral, Y heelward, Z up. No external dependencies.
"""
from math import cos, pi, sin, sqrt, isfinite
bl_info={'name':'원화 맞춤 부츠 2.5','author':'OpenAI','version':(2,5,0),'blender':(3,6,0),'location':'View3D > N > 원화 부츠','category':'Add Mesh','description':'원화 삼면도 기준 카툰 부츠 생성'}
def add(a,b): return tuple(x+y for x,y in zip(a,b))
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def mul(a,s): return tuple(x*s for x in a)
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def norm(a): return sqrt(dot(a,a))
def unit(a): return mul(a,1/max(norm(a),1e-12))
def mix(a,b,t): return add(mul(a,1-t),mul(b,t))
# Side outline traced against x=684..830, ground y=994 of supplied image.
# Front outline width / length ~0.46. Heel narrows; cuff hidden by trousers is inferred.
# Every row runs toe centre -> outside -> heel centre, then mirrored.
# Slim adult lace-up work boot, measured in metres. Toe = -Y.
# Half-rings are ordered from toe centre to heel centre.
# Refined adult last: low tapered vamp, defined ball/waist/heel and tall cuff.
# Stations deliberately separate the toe box from the rising instep.
BASE=[(0,-.139,.019),(.023,-.137,.019),(.040,-.126,.019),(.050,-.105,.019),(.050,-.072,.019),(.042,-.030,.021),(.033,.021,.026),(.035,.057,.027),(.036,.100,.027),(.023,.130,.026),(0,.139,.026)]
ROWS=[BASE,
[(0,-.137,.034),(.022,-.135,.034),(.040,-.125,.034),(.049,-.104,.034),(.049,-.071,.035),(.042,-.028,.037),(.034,.023,.042),(.036,.058,.043),(.036,.100,.043),(.023,.129,.042),(0,.137,.042)],
[(0,-.119,.047),(.021,-.118,.048),(.036,-.109,.048),(.044,-.093,.048),(.045,-.061,.049),(.038,-.020,.055),(.033,.026,.061),(.035,.059,.066),(.035,.100,.067),(.022,.127,.066),(0,.134,.066)],
[(0,-.066,.067),(.021,-.065,.068),(.033,-.055,.068),(.037,-.039,.069),(.038,-.014,.073),(.034,.013,.080),(.031,.041,.088),(.032,.070,.093),(.032,.100,.094),(.020,.123,.094),(0,.131,.094)],
[(0,-.013,.108),(.017,-.011,.108),(.027,-.002,.106),(.030,.010,.104),(.031,.027,.104),(.030,.044,.108),(.030,.061,.114),(.032,.079,.121),(.031,.100,.126),(.020,.118,.127),(0,.128,.127)],
[(0,.023,.177),(.015,.025,.177),(.026,.032,.175),(.031,.044,.174),(.033,.059,.173),(.033,.074,.172),(.032,.088,.171),(.030,.101,.170),(.025,.113,.170),(.015,.124,.170),(0,.130,.170)]
]
def anatomic(p):
    """Subtle medial forefoot offset, mirrored by the left/right builder."""
    x,y,z=p
    t=max(0.,min(1.,(-.025-y)/.105))
    t=t*t*(3-2*t)
    return (x+.0035*t,y,z)
PALETTE={'가죽':(.25,.28,.31),'밑창':(.18,.19,.21),'굽':(.18,.19,.21),'안감':(.19,.21,.24),'혀':(.21,.24,.27),'끈 덧댐':(.23,.26,.29),'뒤꿈치 패널':(.22,.25,.28),'끈':(.065,.072,.085),'아일렛':(.40,.42,.45),'절개선':(.15,.17,.19)}
def cubic(a,b,c,d,t):
    # Catmull-Rom midpoint / profile, retaining every original station.
    return tuple(.5*((2*y)+(-x+z)*t+(2*x-5*y+4*z-w)*t*t+
                     (-x+3*y-3*z+w)*t*t*t) for x,y,z,w in zip(a,b,c,d))

def ring(row, detail):
    """Mirror a half-ring and resample at one of three mesh densities."""
    if detail not in (0, 1, 2):
        raise ValueError('detail must be 0, 1 or 2')
    full = row + [(-x, y, z) for x, y, z in row[-2:0:-1]]
    if detail == 0:
        return full[::2]
    if detail == 1:
        return full
    n=len(full)
    return [p for i,a in enumerate(full)
            for p in (a,cubic(full[(i-1)%n],a,full[(i+1)%n],full[(i+2)%n],.5))]
def part(name,mat,v,f): return {'name':name,'mat':mat,'v':v,'f':f}
def stripfaces(n,rows): return [(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(rows-1) for i in range(n)]
def shellpart(name,mat,rings,capbottom=False,captop=False):
    n=len(rings[0]); v=[p for r in rings for p in r]; f=stripfaces(n,len(rings))
    if capbottom:f.append(tuple(reversed(range(n))))
    if captop:f.append(tuple(range((len(rings)-1)*n,len(rings)*n)))
    p=part(name,mat,v,f);p['grid']=(n,len(rings),True)
    return p
def make_upper(detail):
    stations=[ring(r,detail) for r in ROWS]
    n=len(stations[0]); rr=[]
    subdivisions=(1,2,3)[detail]
    for i in range(len(stations)-1):
        for step in range(subdivisions):
            t=step/subdivisions
            rr.append([cubic(stations[max(0,i-1)][j],stations[i][j],
                             stations[i+1][j],stations[min(len(stations)-1,i+2)][j],t)
                       for j in range(n)] if step else stations[i])
    rr.append(stations[-1])
    cuff=rr[-1];cy=sum(p[1] for p in cuff)/n
    # Rounded cuff lip and inner wall, without a bulky extra collar.
    lip=[(x*.975,cy+(y-cy)*.975,z+.0008) for x,y,z in cuff]
    inner=[(x*.92,cy+(y-cy)*.93,z-.0015) for x,y,z in cuff]
    low=[(x*.98,y,z-.043) for x,y,z in inner]
    p=shellpart('외피 및 입구 안감','가죽',rr+[lip,inner,low])
    return rr,p
def sole(detail):
    # Single connected outsole. Insert transverse stations around the arch
    # so the cut-out is not a stack of overlapping sole blocks.
    r=ring(BASE,detail)
    def interp(a,b,y):return mix(a,b,(y-a[1])/(b[1]-a[1]))
    cuts=(.029,.044,.065,.073)
    out=[]
    for i,a in enumerate(r):
        b=r[(i+1)%len(r)];out.append(a)
        for y in sorted((y for y in cuts if min(a[1],b[1])+1e-8<y<max(a[1],b[1])-1e-8),reverse=b[1]<a[1]):out.append(interp(a,b,y))
    r=out;n=len(r)
    def arch(y):
        if y<=.029 or y>=.073:return 0.
        if y<.044:return .012*(y-.029)/.015
        if y<=.065:return .012
        return .012*(.073-y)/.008
    # Support loops round the sole shoulder without subdividing its caps.
    def ground(y):
        # Subtle toe spring; heel and ball still contact Z=0.
        t=max(0.,min(1.,(-y-.105)/.034))
        return arch(y)+.004*t*t
    top=[(x*1.035,y*1.010,z+.0006) for x,y,z in r]
    shoulder=[(x*1.055,y*1.016,z-.0018) for x,y,z in r]
    lower=[(x*1.052,y*1.015,ground(y)+.0022) for x,y,z in r]
    bottom=[(x*1.028,y*1.009,ground(y)) for x,y,z in r]
    p=shellpart('일체형 고무창 · 아치 홈','밑창',[bottom,lower,shoulder,top])
    # Pair the two sides longitudinally for quad caps. Only toe/heel tips
    # need triangles. Symmetry ensures the bottom cap follows the arch.
    h=n//2
    cap=[(0,n-1,1)]+[(i,n-i,n-i-1,i+1) for i in range(1,h-1)]+[(h-1,h+1,h)]
    p['f']+=cap+[tuple(3*n+i for i in reversed(f)) for f in cap]
    return [p]

def part_uv(p):
    """Unwrap the generator's structured rows; return one UV tuple per face.
    Closed strips split at a longitudinal seam. End caps get separate islands.
    This is a starter atlas, not a production texel-density guarantee.
    """
    cols,rows,cyclic=p['grid']
    verts=p['v']; result=[]
    side_limit=(rows-1)*(cols if cyclic else cols-1)
    has_caps=len(p['f'])>side_limit
    # Put the seam at the back of the upper; hide it under the heel.
    seam=cols//2 if p['mat']=='가죽' and cyclic else 0
    side_height=.66 if has_caps else 1.
    for fi,face in enumerate(p['f']):
        if fi<side_limit:
            ids=[(i%cols-seam)%cols for i in face]
            if cyclic and min(ids)==0 and max(ids)==cols-1:
                ids=[cols if u==0 else u for u in ids]
            result.append(tuple((u/(cols if cyclic else cols-1),
                                 side_height*(i//cols)/(rows-1))
                                for i,u in zip(face,ids)))
        else:
            # Sole cap faces span a shared planar footprint. Tube end caps
            # are mapped as small regular polygons in two separate islands.
            row=face[0]//cols
            left=.02 if row==0 else .52
            if p['mat']=='밑창':
                ring=verts[row*cols:(row+1)*cols]
                lo=[min(v[k] for v in ring) for k in (0,1)]
                hi=[max(v[k] for v in ring) for k in (0,1)]
                result.append(tuple((left+.46*(verts[i][0]-lo[0])/max(hi[0]-lo[0],1e-12),
                                     .70+.28*(verts[i][1]-lo[1])/max(hi[1]-lo[1],1e-12))
                                    for i in face))
            else:
                result.append(tuple((left+.23+.22*cos(2*pi*(i%cols)/cols),
                                     .84+.14*sin(2*pi*(i%cols)/cols))
                                    for i in face))
    return result

def atlas_uv(parts):
    """Give the upper most space, sole its own chart, and trim separate tiles."""
    from math import ceil
    result=[]
    trim=max(0,len(parts)-2)
    cols=max(1,ceil(sqrt(trim))) if trim else 1
    rows=max(1,ceil(trim/cols))
    for j,p in enumerate(parts):
        if j==0: x,y,w,h=.015,.015,.55,.97
        elif j==1: x,y,w,h=.585,.015,.40,.31
        else:
            i=j-2
            cellw=.40/cols;cellh=.64/rows
            x=.585+(i%cols)*cellw+.003
            y=.345+(i//cols)*cellh+.003
            w=cellw-.006;h=cellh-.006
        result.append([tuple((x+w*u,y+h*v) for u,v in face) for face in part_uv(p)])
    return result

# Surface sampler: use exact triangle interpolation of the loft grid.
class Surface:
    def __init__(self,rr): self.rr=rr;self.n=len(rr[0]);self.vscale=(len(rr)-1)/(len(ROWS)-1)
    def p(self,u,v):
        n=self.n; u=u%n; i=int(u); a=u-i; v=max(0,min(len(self.rr)-1-1e-8,v*self.vscale)); j=int(v); b=v-j
        A=self.rr[j][i]; B=self.rr[j][(i+1)%n]; C=self.rr[j+1][(i+1)%n]; D=self.rr[j+1][i]
        if b<=a:return add(A,add(mul(sub(B,A),a-b),mul(sub(C,A),b)))
        return add(A,add(mul(sub(C,A),a),mul(sub(D,A),b-a)))
    def normal(self,u,v):return unit(cross(sub(self.p(u+.08,v),self.p(u-.08,v)),sub(self.p(u,v+.04),self.p(u,v-.04))))
    def at(self, u, v, offset=0):
        point = self.p(u, v)
        return add(point, mul(self.normal(u, v), offset)) if offset else point

    def sample(self, u, v, offset):
        """Return an offset point and its normal without recomputing the normal."""
        point = self.p(u, v)
        normal = self.normal(u, v)
        return add(point, mul(normal, offset)), normal
    def front_u(self,x,v):
        # monotonic front quarter: find surface coordinate for physical lateral distance
        lo=0;hi=self.n/4
        for _ in range(25):
            m=(lo+hi)/2
            if self.p(m,v)[0]<abs(x):lo=m
            else:hi=m
        return (lo+hi)/2*(1 if x>=0 else -1)
    def front(self,x,v,off=0):return self.at(self.front_u(x,v),v,off)
def panel_strip(name,mat,s,sections,offset,across=2):
    # Ordered (u0,v0,u1,v1) cross-sections; continuous editable quad ribbon.
    verts=[]
    for u0,v0,u1,v1 in sections:
        for k in range(across+1):
            t=k/across;verts.append(s.at(u0+(u1-u0)*t,v0+(v1-v0)*t,offset))
    w=across+1
    faces=[(j*w+k,j*w+k+1,(j+1)*w+k+1,(j+1)*w+k) for j in range(len(sections)-1) for k in range(across)]
    # Normal points outward for increasing u then v; heel band reverses.
    if sections[0][0]==sections[0][2]:faces=[tuple(reversed(f)) for f in faces]
    p=part(name,mat,verts,faces);p['grid']=(w,len(sections),False)
    return p
def ribbon(name,mat,points,normals,width,section=4,thick=.0011):
    vv=[]; ff=[]
    for i,p in enumerate(points):
        t=unit(sub(points[min(i+1,len(points)-1)],points[max(0,i-1)])); n=normals[i]; w=unit(cross(n,t))
        if norm(w)<.1:w=unit(cross((0,0,1),t))
        n=unit(cross(t,w));
        if section==2: vv.extend([add(p,mul(w,-width/2)),add(p,mul(w,width/2))])
        else:
            for j in range(section):
                a=2*pi*j/section+pi/4 if section==4 else 2*pi*j/section
                scale=sqrt(2) if section==4 else 1
                vv.append(add(p,add(mul(w,cos(a)*width/2*scale),mul(n,sin(a)*thick/2*scale))))
    for i in range(len(points)-1):
        for j in range(1 if section==2 else section):ff.append((i*section+j,i*section+(j+1)%section,(i+1)*section+(j+1)%section,(i+1)*section+j))
    if section>2:ff.extend([tuple(reversed(range(section))),tuple(range((len(points)-1)*section,len(points)*section))])
    else:ff=[tuple(reversed(f)) for f in ff]
    p=part(name,mat,vv,ff);p['grid']=(section,len(points),section>2)
    return p
def generate(detail=1,lace_rows=5,laces=True,eyelets=False,seams=True,panels=True,
             toe_width=1., cuff_width=1., sole_height=1., lace_width=1.,
             lace_style='CROSS'):
    for name, value, lo, hi in (
        ('toe_width', toe_width, .65, 1.45),
        ('cuff_width', cuff_width, .65, 1.6),
        ('sole_height', sole_height, .6, 1.6),
        ('lace_width', lace_width, .5, 1.5),
    ):
        if not lo <= value <= hi:
            raise ValueError(f'{name} must be between {lo} and {hi}')
    if lace_style not in ('CROSS', 'BAR'):
        raise ValueError('invalid lace_style')
    if detail not in (0, 1, 2):
        raise ValueError('detail must be 0, 1 or 2')
    if laces and (not isinstance(lace_rows, int) or not 2 <= lace_rows <= 8):
        raise ValueError('lace_rows must be an integer between 2 and 8')
    rr, upper = make_upper(detail)
    n = len(rr[0])
    s = Surface(rr)
    parts = [upper] + sole(detail)
    vstart=2.97;vend=4.80
    def halfwidth(v):return .0185-(v-vstart)/(vend-vstart)*.0025
    if panels:
        vs=[2.76+(4.98-2.76)*i/([8,12,18][detail]) for i in range([8,12,18][detail]+1)]
        def front_panel(name,mat,lo,hi,offset):
            secs=[(s.front_u(lo*halfwidth(v),v),v,s.front_u(hi*halfwidth(v),v),v) for v in vs]
            return panel_strip(name,mat,s,secs,offset,([3,4,6][detail] if lo<0<hi else [1,2,3][detail]))
        parts.append(front_panel('혀','혀',-1.06,1.06,.0013))
        parts.append(front_panel('끈 덧댐.L','끈 덧댐',.83,1.43,.0023))
        parts.append(front_panel('끈 덧댐.R','끈 덧댐',-1.43,-.83,.0023))
        # A fine U-shaped heel seam instead of a raised, bulky heel overlay.
        steps=n if detail>0 else 12
        us=[n*(.26+.48*i/steps) for i in range(steps+1)]
        vs=[.13+3.05*sin(pi*i/steps)**.67 for i in range(steps+1)]
        samples = [s.sample(u, v, .0008) for u, v in zip(us, vs)]
        points, normals = zip(*samples)
        parts.append(ribbon('뒤꿈치 U자 절개', '뒤꿈치 패널', points, normals, .0009, 2))
        # Narrow fitted quarter seams follow the real shell. They suggest
        # cut leather panels without inflated overlay blocks.
        for sign in (-1,1):
            stations=[(sign*n*(.16+.19*i/12),2.50+1.72*i/12) for i in range(13)]
            q=[s.sample(u,v,.0007) for u,v in stations]
            qp,qn=zip(*q)
            parts.append(ribbon('측면 가죽 절개','절개선',qp,qn,.0007,2))
    if laces:
        vs=[vstart+(vend-vstart)*i/(lace_rows-1) for i in range(lace_rows)]
        def lace(x0,v0,x1,v1,raised,label):
            steps=[6,10,12][detail];ps=[];ns=[]
            for i in range(steps+1):
                t=i/steps;v=v0+(v1-v0)*t;x=x0+(x1-x0)*t;u=s.front_u(x,v)
                point, normal = s.sample(u, v, (.0028 if panels else .0010) + (.0019 + raised) * sin(pi*t)**.75)
                ps.append(point)
                ns.append(normal)
            parts.append(ribbon(label,'끈',ps,ns,.0031*lace_width,[2,4,6][detail],.0016))
        lace(-halfwidth(vs[0]),vs[0],halfwidth(vs[0]),vs[0],0,'하단 가로끈')
        if lace_style == 'CROSS':
            for i in range(lace_rows-1):
                a,b=vs[i:i+2];lace(-halfwidth(a),a,halfwidth(b),b,.0001,'교차끈 A%d'%i);lace(halfwidth(a),a,-halfwidth(b),b,.0017,'교차끈 B%d'%i)
        else:
            for i,v in enumerate(vs[1:], 1):
                lace(-halfwidth(v),v,halfwidth(v),v,.0003,'가로끈 %d'%i)
        if eyelets:
            for v in vs:
                for sign in [-1,1]:
                    u = s.front_u(sign*halfwidth(v), v)
                    p, no = s.sample(u, v, .0024 if panels else .0007)
                    a = unit(cross(no, (0, 0, 1)))
                    b = unit(cross(no, a))
                    count = [6,8,10][detail]
                    vv=[]
                    # A small raised metal ring; open underside saves hidden faces.
                    for rad, lift in ((.0027,0),(.0025,.00065),(.0015,.00065),(.0014,0)):
                        vv.extend([add(add(p,mul(no,lift)),add(mul(a,rad*cos(2*pi*i/count)),mul(b,rad*sin(2*pi*i/count)))) for i in range(count)])
                    eye=part('작은 아일렛','아일렛',vv,stripfaces(count,4));eye['grid']=(count,4,True)
                    parts.append(eye)
    if seams:
        us=[-n*.17+n*.34*i/8 for i in range(9)];v=2.12
        samples = [s.sample(u, v+.12*abs(u)/(n*.17), .0007) for u in us]
        points, normals = zip(*samples)
        parts.append(ribbon('앞코 절개선','절개선',points,normals,.0008,2))
    # Apply the same last deformation to every part, preserving attachment.
    for p in parts:
        p['v']=[anatomic(v) for v in p['v']]
    # Deform every component together so laces, panels and sole follow the fit.
    if (toe_width, cuff_width, sole_height) != (1., 1., 1.):
        def smooth(t):
            t=max(0.,min(1.,t))
            return t*t*(3-2*t)
        def fit(p):
            x,y,z=p
            toe=smooth((-.015-y)/.10)
            cuff=smooth((z-.085)/.065)
            dz=.024*(sole_height-1)*min(max(z/.024,0.),1.)
            return (x*(1+(toe_width-1)*toe)*(1+(cuff_width-1)*cuff),y,z+dz)
        for p in parts:
            p['v']=[fit(v) for v in p['v']]
    return parts

def triangles(parts):return sum(len(f)-2 for p in parts for f in p['f'])

try:
    import bpy
    from bpy.props import BoolProperty,EnumProperty,FloatProperty,IntProperty
except ImportError:
    bpy=None

if bpy:
    def material(key):
        name='원화부츠 · '+key; m=bpy.data.materials.get(name)
        if m is None:
            m=bpy.data.materials.new(name);m.diffuse_color=(*PALETTE[key],1);m.use_nodes=True
            bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*PALETTE[key],1);bs.inputs['Roughness'].default_value=.82 if key=='밑창' else (.50 if key=='가죽' else (.38 if key=='아일렛' else .68));bs.inputs['Metallic'].default_value=.65 if key=='아일렛' else 0
        return m
    def build(context,detail=1,lace_rows=5,laces=True,eyelets=False,seams=True,panels=True,length=.28,width=1.,height=1.,spacing=.205,pair=True,combine=False,
              toe_width=1.,cuff_width=1.,sole_height=1.,lace_width=1.,lace_style='CROSS'):
        if not all(map(isfinite,(length,width,height,spacing))) or not (length>0 and width>0 and height>0 and spacing>=0):
            raise ValueError('Invalid boot dimensions')
        geometry=generate(detail,lace_rows,laces,eyelets,seams,panels,
                          toe_width,cuff_width,sole_height,lace_width,lace_style)
        charts=atlas_uv(geometry)
        factor=length/.28
        coll=bpy.data.collections.new('원화 맞춤 부츠');context.scene.collection.children.link(coll)
        cursor=context.scene.cursor.location.copy();created=[]
        for side in (1, -1) if pair else (1,):
            vv, ff, keys, uvs = [], [], [], []
            shift = spacing / 2 * side if pair else 0
            pivot = cursor.copy()
            pivot.x += shift
            for p,chart in zip(geometry,charts):
                xx = [(x * factor * width * side, y * factor,
                       z * factor * height) for x, y, z in p['v']]
                fs = [tuple(reversed(f)) for f in p['f']] if side < 0 else p['f']
                face_uv=[tuple(reversed(f)) for f in chart] if side<0 else chart
                part_keys = [p['mat']] * len(fs)
                if combine:
                    offset = len(vv)
                    vv.extend(xx)
                    ff.extend(tuple(i + offset for i in f) for f in fs)
                    keys.extend(part_keys)
                    uvs.extend(face_uv)
                else:
                    ob = mesh_object(coll, p['name'] + ('.L' if side > 0 else '.R'),
                                     xx, fs, part_keys, pivot, face_uv)
                    created.append(ob)
            if combine:created.append(mesh_object(coll,'부츠'+('.L' if side>0 else '.R'),vv,ff,keys,pivot,uvs))
        for ob in list(context.selected_objects):ob.select_set(False)
        for ob in created:ob.select_set(True)
        if created:context.view_layer.objects.active=created[0]
        return created
    def mesh_object(coll,name,verts,faces,keys,cursor,uvs):
        mesh=bpy.data.meshes.new(name);mesh.from_pydata(verts,[],faces);mesh.update()
        ob=bpy.data.objects.new(name,mesh);coll.objects.link(ob);ob.location=cursor
        layer=mesh.uv_layers.new(name='BootUV')
        for poly,coords in zip(mesh.polygons,uvs):
            for li,uv_coord in zip(poly.loop_indices,coords):layer.data[li].uv=uv_coord
        unique = list(dict.fromkeys(keys))
        material_indices = {key: index for index, key in enumerate(unique)}
        smooth_materials = {'가죽', '혀', '끈 덧댐', '뒤꿈치 패널', '끈'}
        for key in unique:
            mesh.materials.append(material(key))
        for poly, key in zip(mesh.polygons, keys):
            poly.material_index = material_indices[key]
            # Smooth the sole's vertical wall but keep its ground/contact caps flat.
            poly.use_smooth = key in smooth_materials or (key=='밑창' and abs(poly.normal.z)<.75)
        # Explicitly separate flat sole contact faces from smooth wall normals.
        edge_sides={}
        for poly,key in zip(mesh.polygons,keys):
            if key!='밑창':continue
            for edge_key in poly.edge_keys:
                edge_sides.setdefault(tuple(sorted(edge_key)),set()).add(bool(poly.use_smooth))
        for edge in mesh.edges:
            if len(edge_sides.get(tuple(sorted(edge.vertices)),()))>1:
                edge.use_edge_sharp=True
        mesh.update()
        return ob
    class REFBOOT2_OT_build(bpy.types.Operator):
        bl_idname='mesh.reference_boot_v2_build';bl_label='원화 부츠 생성';bl_options={'REGISTER','UNDO'}
        quality:EnumProperty(name='폴리곤 밀도',items=[('0','저폴리','둘레 10점 / 쿼드 외피'),('1','성인 워커 기본','둘레 20점 / 곡면 외피 / 입체 끈'),('2','정밀','둘레 40점 / 입체 끈')],default='1')
        length:FloatProperty(name='신발 길이 (m)',default=.28,min=.03,max=10,unit='NONE')
        width:FloatProperty(name='너비 배율',default=1,min=.4,max=2.5)
        height:FloatProperty(name='높이 배율',default=1,min=.4,max=2.5)
        spacing:FloatProperty(name='좌우 중심 간격 (m)',default=.205,min=0,max=10)
        pair:BoolProperty(name='좌우 한 켤레',default=True)
        combine:BoolProperty(name='신발당 메시 1개',default=True)
        laces:BoolProperty(name='신발 끈',default=True)
        eyelets:BoolProperty(name='작은 아일렛',default=False)
        seams:BoolProperty(name='앞코 절개선',default=True)
        panels:BoolProperty(name='혀 및 가죽 패널',default=True)
        rows:IntProperty(name='끈 줄 수',default=5,min=2,max=8)
        toe_width:FloatProperty(name='앞코 너비',default=1,min=.65,max=1.45)
        cuff_width:FloatProperty(name='발목 입구 너비',default=1,min=.65,max=1.6)
        sole_height:FloatProperty(name='밑창 높이',default=1,min=.6,max=1.6)
        lace_width:FloatProperty(name='끈 너비',default=1,min=.5,max=1.5)
        lace_style:EnumProperty(name='끈 패턴',items=[('CROSS','교차','X자 끈'),('BAR','가로','평행 끈')],default='CROSS')
        def invoke(self,context,event):return context.window_manager.invoke_props_dialog(self,width=380)
        def draw(self,context):
            l=self.layout
            for prop in ['quality','length','width','height','toe_width','cuff_width','sole_height','pair','combine','panels','seams','laces']:
                l.prop(self,prop)
            if self.pair:l.prop(self,'spacing')
            if self.laces:
                for prop in ['rows','lace_style','lace_width','eyelets']:l.prop(self,prop)
            l.label(text='발끝 -Y / 바닥 Z=0 / 커서 기준 생성')
        def execute(self,context):
            if context.mode!='OBJECT':self.report({'ERROR'},'오브젝트 모드에서 실행하세요.');return {'CANCELLED'}
            if self.pair and self.spacing<self.length/.28*.113*self.width*max(1.,self.toe_width,self.cuff_width):self.report({'WARNING'},'좌우 신발이 겹칠 수 있습니다.')
            obs=build(context,int(self.quality),self.rows,self.laces,self.eyelets,self.seams,self.panels,self.length,self.width,self.height,self.spacing,self.pair,self.combine,self.toe_width,self.cuff_width,self.sole_height,self.lace_width,self.lace_style)
            self.report({'INFO'},f'생성 완료: {len(obs)}개 오브젝트');return {'FINISHED'}
    class REFBOOT2_PT_panel(bpy.types.Panel):
        bl_label='원화 맞춤 부츠 2.5';bl_idname='REFBOOT2_PT_panel';bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='원화 부츠'
        def draw(self,context):
            self.layout.label(text='삼면도 맞춤 전용 모델')
            self.layout.operator('mesh.reference_boot_v2_build',icon='MESH_CUBE')
            self.layout.label(text='생성 뒤 S/G/R로 발에 맞추세요.')
    classes=(REFBOOT2_OT_build,REFBOOT2_PT_panel)
    def register():
        for cls in classes:bpy.utils.register_class(cls)
    def unregister():
        for cls in reversed(classes):bpy.utils.unregister_class(cls)
    if __name__=='__main__':
        # Running as a script creates the default model without installing the add-on.
        if bpy.context.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
        build(bpy.context,detail=1,lace_rows=5,length=.28,width=1.,height=1.,spacing=.205,pair=True,combine=True)
