# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference Boot - custom geometry traced from the supplied turnaround.
Geometry is in metres. X lateral, Y heelward, Z up. No external dependencies.
"""
bl_info={'name':'원화 부츠 기본 외형','author':'OpenAI','version':(2,4,0),'blender':(3,6,0),'location':'View3D > N > 원화 부츠','category':'Add Mesh','description':'원화 삼면도 기준 카툰 부츠 생성'}
def add(a,b): return tuple(x+y for x,y in zip(a,b))
def mul(a,s): return tuple(x*s for x in a)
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
    return part(name,mat,v,f)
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

# Blender Text Editor -> Run Script. Change parameters here if necessary.
DETAIL = 1 # 0 low, 1 standard, 2 high
LENGTH = 0.28
WIDTH = 1.0
HEIGHT = 1.0
SPACING = 0.205
PAIR = True
import bpy
def create():
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    parts = [make_upper(DETAIL)[1]] + sole(DETAIL)
    coll = bpy.data.collections.new('Reference Boot Plain')
    bpy.context.scene.collection.children.link(coll)
    origin = bpy.context.scene.cursor.location.copy()
    result = []
    factor = LENGTH / .28
    for side in (1, -1) if PAIR else (1,):
        for p, name in zip(parts, ('Upper', 'Sole')):
            label = 'Boot_' + name + ('.L' if side==1 else '.R')
            verts = [(x*factor*WIDTH*side,y*factor,z*factor*HEIGHT) for x,y,z in map(anatomic,p['v'])]
            faces = [f if side==1 else f[::-1] for f in p['f']]
            mesh = bpy.data.meshes.new(label)
            mesh.from_pydata(verts,[],faces)
            mesh.update()
            obj = bpy.data.objects.new(label,mesh)
            coll.objects.link(obj)
            obj.location = origin
            if PAIR: obj.location.x += side*SPACING/2
            for poly in mesh.polygons: poly.use_smooth = name=='Upper' or abs(poly.normal.z)<.75
            result.append(obj)
    for obj in list(bpy.context.selected_objects): obj.select_set(False)
    for obj in result: obj.select_set(True)
    bpy.context.view_layer.objects.active = result[0]
create()
