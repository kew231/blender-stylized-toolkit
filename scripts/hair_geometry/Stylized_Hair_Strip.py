# SPDX-License-Identifier: GPL-3.0-or-later
"""Editable quad hair strips from an ordered guide. No external dependencies."""
from math import sqrt, isfinite

bl_info = {
    'name': 'Stylized Hair Strip', 'author': 'OpenAI', 'version': (1, 0, 0),
    'blender': (3, 6, 0), 'location': 'View3D > N > Hair Strip',
    'category': 'Mesh', 'description': 'Build a tapered hair strip from selected guide edges',
}

def add(a,b): return tuple(x+y for x,y in zip(a,b))
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def mul(a,s): return tuple(x*s for x in a)
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def length(a): return sqrt(dot(a,a))
def unit(a):
    n=length(a)
    if n<1e-9: raise ValueError('Degenerate direction')
    return mul(a,1/n)
def mix(a,b,t): return add(mul(a,1-t),mul(b,t))

def ordered_chain(edges, root=None):
    """Reject branches, cycles, duplicate edges and disconnected selections."""
    graph={}
    for a,b in edges:
        if a==b or b in graph.get(a,[]): raise ValueError('Invalid guide edge')
        graph.setdefault(a,[]).append(b)
        graph.setdefault(b,[]).append(a)
    ends=sorted(k for k,v in graph.items() if len(v)==1)
    if len(ends)!=2 or any(len(v)>2 for v in graph.values()):
        raise ValueError('Select a single open, unbranched edge chain')
    if root is not None and root not in ends:
        raise ValueError('Active root must be an endpoint')
    path=[ends[0] if root is None else root]
    seen=set(path)
    while True:
        nxt=[v for v in graph[path[-1]] if v not in seen]
        if not nxt: break
        if len(nxt)!=1: raise ValueError('Ambiguous guide')
        path.append(nxt[0]);seen.add(nxt[0])
    if len(path)!=len(graph): raise ValueError('Disconnected guide')
    return path

def resample(points, segments):
    """Arc-length spacing while retaining original endpoints."""
    distances=[0.]
    for a,b in zip(points,points[1:]):
        d=length(sub(b,a))
        if d<1e-8: raise ValueError('Consecutive coincident guide points')
        distances.append(distances[-1]+d)
    total=distances[-1];out=[points[0]];j=0
    for i in range(1,segments):
        target=total*i/segments
        while j+1<len(points)-1 and distances[j+1]<target:j+=1
        out.append(mix(points[j],points[j+1],(target-distances[j])/(distances[j+1]-distances[j])))
    return out+[points[-1]]

def generate(points, segments=12, across=4, root_width=.035, tip_width=.003,
             roundness=.35, thickness=0., reference_normal=(0,0,1)):
    """Return vertices, faces and per-face UVs. Back is open at zero thickness.
    Guide coordinates and dimensions are in the same local units.
    """
    points=[tuple(map(float,p)) for p in points]
    if len(points)<2 or any(len(p)!=3 or not all(map(isfinite,p)) for p in points):
        raise ValueError('Need two or more finite 3D points')
    if not isinstance(segments,int) or not 1<=segments<=128 or not isinstance(across,int) or not 2<=across<=32:
        raise ValueError('Invalid subdivision count')
    if not all(map(isfinite,(root_width,tip_width,roundness,thickness))) or not (
        root_width>0 and tip_width>0 and 0<=roundness<=1 and 0<=thickness<=min(root_width,tip_width)*.5):
        raise ValueError('Invalid width, roundness or thickness')
    reference_normal=unit(reference_normal)
    path=resample(points,segments)
    verts=[];normals=[];uv=[];faces=[];side=None
    for i,p in enumerate(path):
        tangent=unit(sub(path[min(i+1,segments)],path[max(i-1,0)]))
        if side is None:
            raw=cross(reference_normal,tangent)
        else:
            raw=sub(side,mul(tangent,dot(side,tangent)))
        if length(raw)<1e-8:
            axis=min(((1,0,0),(0,1,0),(0,0,1)),key=lambda a:abs(dot(a,tangent)))
            raw=cross(axis,tangent)
        side=unit(raw)
        normal=unit(cross(tangent,side))
        t=i/segments
        # Smoothstep taper, no tip collapse; retain the centre guide exactly.
        blend=t*t*(3-2*t)
        width=root_width+(tip_width-root_width)*blend
        for j in range(across+1):
            u=2*j/across-1
            verts.append(add(p,add(mul(side,u*width*.5),mul(normal,-roundness*width*.5*u*u))))
            normals.append(normal)
            uv.append((j/across,t))
    stride=across+1
    for i in range(segments):
        for j in range(across):
            a=i*stride+j
            faces.append((a,a+stride,a+stride+1,a+1))
    # With positive thickness, close the rear, both sides, root and tip.
    # Thickness is explicit rather than duplicating hidden faces by default.
    if thickness:
        count=len(verts);front=list(faces)
        verts += [sub(p,mul(n,thickness)) for p,n in zip(verts,normals)]
        uv += list(uv)
        faces += [tuple(count+k for k in reversed(f)) for f in front]
        boundary=list(range(stride))+[i*stride+across for i in range(1,segments+1)]+list(range(segments*stride+across-1,segments*stride-1,-1))+[i*stride for i in range(segments-1,0,-1)]
        for a,b in zip(boundary,boundary[1:]+boundary[:1]):
            faces.append((a,b,b+count,a+count))
    return verts,faces,[tuple(uv[k] for k in f) for f in faces]

try:
    import bpy
    import bmesh
    from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty
except ImportError:
    bpy=None

if bpy:
    def build(context, points, matrix=None, **params):
        verts,faces,uvs=generate(points,**params)
        mesh=bpy.data.meshes.new('Hair Strip')
        mesh.from_pydata(verts,[],faces)
        mesh.update()
        layer=mesh.uv_layers.new(name='HairUV')
        for poly,coords in zip(mesh.polygons,uvs):
            poly.use_smooth=True
            for li,uv in zip(poly.loop_indices,coords):
                layer.data[li].uv=uv
        obj=bpy.data.objects.new('Hair Strip',mesh)
        context.collection.objects.link(obj)
        if matrix is not None:obj.matrix_world=matrix
        for old in list(context.selected_objects):old.select_set(False)
        obj.select_set(True);context.view_layer.objects.active=obj
        return obj

    class HAIRSTRIP_OT_generate(bpy.types.Operator):
        bl_idname='mesh.stylized_hair_strip'
        bl_label='Create Hair Strip'
        bl_options={'REGISTER','UNDO'}
        segments:IntProperty(name='Length segments',min=1,max=128,default=12)
        across:IntProperty(name='Width segments',min=2,max=32,default=4)
        root_width:FloatProperty(name='Root width',min=.0001,max=5,default=.035)
        tip_width:FloatProperty(name='Tip width',min=.0001,max=5,default=.003)
        roundness:FloatProperty(name='Roundness',min=0,max=1,default=.35)
        thickness:FloatProperty(name='Back thickness (0 = open)',min=0,max=1,default=0)
        reverse:BoolProperty(name='Reverse root / tip',default=False)
        axis:EnumProperty(name='Front reference',items=[('X','X',''),('Y','Y',''),('Z','Z','')],default='Z')
        @classmethod
        def poll(cls,context):
            return context.mode=='EDIT_MESH' and context.edit_object is not None
        def invoke(self,context,event):
            return context.window_manager.invoke_props_dialog(self,width=340)
        def execute(self,context):
            source=context.edit_object
            bm=bmesh.from_edit_mesh(source.data)
            bm.verts.index_update()
            edges=[tuple(v.index for v in e.verts) for e in bm.edges if e.select and not e.hide]
            active=bm.select_history.active
            root=active.index if isinstance(active,bmesh.types.BMVert) and sum(root_v==active.index for edge in edges for root_v in edge)==1 else None
            try:
                order=ordered_chain(edges,root)
                if self.reverse:order.reverse()
                bm.verts.ensure_lookup_table()
                points=[tuple(bm.verts[i].co) for i in order]
                params=dict(segments=self.segments,across=self.across,root_width=self.root_width,
                    tip_width=self.tip_width,roundness=self.roundness,thickness=self.thickness,
                    reference_normal={'X':(1,0,0),'Y':(0,1,0),'Z':(0,0,1)}[self.axis])
                generate(points,**params) # Validate before leaving edit mode.
            except ValueError as exc:
                self.report({'ERROR'},str(exc));return {'CANCELLED'}
            matrix=source.matrix_world.copy()
            bpy.ops.object.mode_set(mode='OBJECT')
            build(context,points,matrix,**params)
            return {'FINISHED'}

    class HAIRSTRIP_PT_panel(bpy.types.Panel):
        bl_label='Stylized Hair Strip'
        bl_idname='HAIRSTRIP_PT_panel'
        bl_space_type='VIEW_3D'
        bl_region_type='UI'
        bl_category='Hair Strip'
        def draw(self,context):
            self.layout.label(text='Select one open edge chain')
            self.layout.operator('mesh.stylized_hair_strip')

    classes=(HAIRSTRIP_OT_generate,HAIRSTRIP_PT_panel)
    def register():
        for cls in classes:bpy.utils.register_class(cls)
    def unregister():
        for cls in reversed(classes):bpy.utils.unregister_class(cls)
    if __name__=='__main__':register()
