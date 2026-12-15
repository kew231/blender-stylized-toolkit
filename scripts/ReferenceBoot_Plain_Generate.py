# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference Boot - custom geometry traced from the supplied turnaround.
Geometry is in metres. X lateral, Y heelward, Z up. No external dependencies.
"""
import math
from math import sin,cos,pi,sqrt
bl_info={'name':'원화 부츠 기본 외형','author':'OpenAI','version':(2,0,0),'blender':(3,6,0),'location':'View3D > N > 원화 부츠','category':'Add Mesh','description':'원화 삼면도 기준 카툰 부츠 생성'}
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
BASE=[(0,-.139,.024),(.026,-.136,.024),(.045,-.124,.022),(.053,-.102,.021),(.053,-.066,.021),(.045,-.025,.023),(.039,.025,.028),(.040,.058,.031),(.040,.100,.031),(.027,.130,.030),(0,.139,.030)]
ROWS=[BASE,
[(0,-.137,.040),(.025,-.134,.040),(.043,-.123,.039),(.052,-.101,.038),(.052,-.065,.039),(.045,-.025,.041),(.040,.025,.047),(.041,.058,.049),(.041,.100,.049),(.027,.130,.047),(0,.137,.046)],
[(0,-.118,.057),(.024,-.116,.057),(.041,-.107,.055),(.048,-.089,.055),(.048,-.057,.055),(.042,-.018,.060),(.037,.027,.067),(.040,.061,.073),(.039,.101,.073),(.025,.128,.071),(0,.135,.070)],
[(0,-.057,.074),(.023,-.057,.074),(.037,-.047,.073),(.041,-.030,.072),(.040,-.007,.073),(.037,.016,.078),(.035,.042,.088),(.037,.071,.098),(.036,.100,.099),(.023,.125,.097),(0,.132,.096)],
[(0,-.009,.109),(.019,-.006,.108),(.029,.001,.105),(.034,.013,.103),(.035,.029,.103),(.035,.045,.108),(.035,.063,.114),(.036,.080,.120),(.034,.100,.124),(.022,.119,.125),(0,.129,.124)],
[(0,.025,.163),(.016,.027,.162),(.027,.034,.160),(.033,.045,.158),(.035,.059,.157),(.035,.074,.157),(.034,.088,.156),(.032,.101,.155),(.027,.114,.154),(.016,.125,.154),(0,.131,.154)]
]

def ring(row,detail):
    full=row+ [(-x,y,z) for x,y,z in row[-2:0:-1]]
    if detail==0: return [full[i] for i in range(0,len(full),2)]
    if detail==1: return full
    return [p for i,a in enumerate(full) for p in (a,mix(a,full[(i+1)%len(full)],.5))]
def part(name,mat,v,f): return {'name':name,'mat':mat,'v':v,'f':f}
def stripfaces(n,rows): return [(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(rows-1) for i in range(n)]
def shellpart(name,mat,rings,capbottom=False,captop=False):
    n=len(rings[0]); v=[p for r in rings for p in r]; f=stripfaces(n,len(rings))
    if capbottom:f.append(tuple(reversed(range(n))))
    if captop:f.append(tuple(range((len(rings)-1)*n,len(rings)*n)))
    return part(name,mat,v,f)
def make_upper(detail):
    rr=[ring(r,detail) for r in ROWS]; n=len(rr[0]); cuff=rr[-1]; cy=sum(p[1] for p in cuff)/n
    inner=[(x*.88,cy+(y-cy)*.89,z-.0015) for x,y,z in cuff]
    low=[(x*.99,y,z-.024) for x,y,z in inner]
    p=shellpart('외피 및 입구 안감','가죽',rr+[inner,low])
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
    top=[(x*1.045,y*1.012,z+.0005) for x,y,z in r]
    lower=[(x*1.052,y*1.014,arch(y)+.003) for x,y,z in r]
    bottom=[(x*1.028,y*1.008,arch(y)) for x,y,z in r]
    p=shellpart('일체형 고무창 · 아치 홈','밑창',[bottom,lower,top])
    # Pair the two sides longitudinally for quad caps. Only toe/heel tips
    # need triangles. Symmetry ensures the bottom cap follows the arch.
    h=n//2
    cap=[(0,n-1,1)]+[(i,n-i,n-i-1,i+1) for i in range(1,h-1)]+[(h-1,h+1,h)]
    p['f']+=cap+[tuple(2*n+i for i in reversed(f)) for f in cap]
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
    for side in ([1,-1] if PAIR else [1]):
        for p, name in zip(parts, ['Upper','Sole']):
            label = 'Boot_' + name + ('.L' if side==1 else '.R')
            verts = [(x*factor*WIDTH*side,y*factor,z*factor*HEIGHT) for x,y,z in p['v']]
            faces = [f if side==1 else f[::-1] for f in p['f']]
            mesh = bpy.data.meshes.new(label)
            mesh.from_pydata(verts,[],faces)
            mesh.update()
            obj = bpy.data.objects.new(label,mesh)
            coll.objects.link(obj)
            obj.location = origin
            if PAIR: obj.location.x += side*SPACING/2
            for poly in mesh.polygons: poly.use_smooth = name=='Upper'
            result.append(obj)
    for obj in list(bpy.context.selected_objects): obj.select_set(False)
    for obj in result: obj.select_set(True)
    bpy.context.view_layer.objects.active = result[0]
create()
