"""Actual Blender end-to-end editing, recovery, local weights and pivot tests."""
import bpy,bmesh,numpy as np,sys,pathlib,json
from mathutils import Vector
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import character_kit
from character_kit import addon as ck
character_kit.register();ctx=bpy.context;s=ctx.scene.ck;s.live=False;s.wizard_auto_focus=False
bpy.ops.mesh.primitive_uv_sphere_add(segments=48,ring_count=32)
source=ctx.object;old_source=ck.basis(source).copy()
assert bpy.ops.ck.register_model()=={'FINISHED'}
b=s.body;s.wizard_head_only=True;s.wizard_profile='QUICK_FACE'
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
assert bpy.ops.ck.wizard_next()=={'FINISHED'}
first=set(ck.meta(b)['controls'])
assert bpy.ops.ck.wizard_next()=={'FINISHED'}
d=ck.meta(b);assert len(d['controls'])==3
for cid,info in d['controls'].items():
    w=ck.weight_array(b,info['group'])
    assert np.isfinite(w).all() and np.count_nonzero(w)>1
    side=info.get('weight_side',0)
    if side:assert np.all(w[side*ck.basis(b)[:,0]<=0]==0)
assert bpy.ops.ck.wizard_delete('EXEC_DEFAULT')=={'FINISHED'}
assert set(ck.meta(b)['controls'])==first and s.region=='JAW'
assert bpy.ops.ck.wizard_next()=={'FINISHED'}
assert bpy.ops.ck.wizard_stop()=={'FINISHED'}
prior=set(ck.meta(b)['controls'])
assert bpy.ops.ck.wizard_start()=={'FINISHED'}
assert bpy.ops.ck.wizard_next()=={'FINISHED'}
assert len(ck.meta(b)['controls'])==5
assert bpy.ops.ck.wizard_cancel('EXEC_DEFAULT')=={'FINISHED'}
assert set(ck.meta(b)['controls'])==prior and s.wizard_index==-1
assert all(not o.hide_select for o in ck.objects_for(b,ck.CID).values())
# Edit Basis while preserving old weights and landmark identity.
d=ck.meta(b);before=ck.basis(b).copy();weights={i:ck.weight_array(b,v['group']).copy() for i,v in d['controls'].items()}
assert bpy.ops.ck.edit_master()=={'FINISHED'}
assert b.mode=='EDIT' and s.edit_owner==b
bm=bmesh.from_edit_mesh(b.data)
for v in bm.verts:v.co.z+=.04
bmesh.update_edit_mesh(b.data)
assert bpy.ops.ck.rebase_master('EXEC_DEFAULT')=={'FINISHED'}
assert b.mode=='OBJECT' and s.edit_owner is None
assert ck.meta(b)['topology']==d['topology'] and ck.meta(b)['basis_hash']!=d['basis_hash']
np.testing.assert_allclose(ck.basis(b),before+[0,0,.04],atol=1e-6)
for i,v in ck.meta(b)['controls'].items():
    np.testing.assert_array_equal(ck.weight_array(b,v['group']),weights[i])
    np.testing.assert_allclose(np.array(v['rest'])[:3,3],np.array(d['controls'][i]['rest'])[:3,3]+[0,0,.04],atol=1e-6)
np.testing.assert_array_equal(ck.basis(source),old_source)
# Refine between two points and adjust an existing pivot without deformation.
h=ck.objects_for(b,ck.CID);s.control_filter='ALL';s.control_search='';ck.apply_visibility(ctx,b)
ids=list(h);ck.activate(ctx,h[ids[0]]);h[ids[1]].select_set(True)
assert bpy.ops.ck.refine_pivot()=={'FINISHED'}
d=ck.meta(b);assert len(d['controls'])==4
cid=ck.active_id(ctx,b,d);assert cid not in prior
h=ck.objects_for(b,ck.CID);p=np.array(d['controls'][cid]['rest'])[:3,3]
ctx.scene.cursor.location=b.matrix_world@Vector(p+[0,0,.02])
assert bpy.ops.ck.adjust_pivot()=={'FINISHED'}
np.testing.assert_allclose(np.array(ck.meta(b)['controls'][cid]['rest'])[:3,3],p+[0,0,.02],atol=1e-6)
assert bpy.ops.ck.auto_weights()=={'FINISHED'}
w=ck.weight_array(b,ck.meta(b)['controls'][cid]['group']);assert np.count_nonzero(w)>1
d=ck.meta(b);d['controls'][cid]['weight_source']='MANUAL';ck.put(b,d)
assert bpy.ops.ck.rebuild_weights('EXEC_DEFAULT')=={'FINISHED'}
np.testing.assert_array_equal(ck.weight_array(b,d['controls'][cid]['group']),w)
assert ck.meta(b)['blend_mode']=='DIRECT'
# Single-handle move then reset should remain finite and leave Basis intact.
h[cid].location.z+=.005;result=ck.evaluate(b,ctx,True,False)
assert np.isfinite(result).all() and np.max(np.abs(result-ck.basis(b)))>0
assert bpy.ops.ck.reset('EXEC_DEFAULT',all=True)=={'FINISHED'}
np.testing.assert_allclose(ck.evaluate(b,ctx,True,False),ck.basis(b),atol=1e-8,rtol=0)
# Selected-region extra pivot and its bounded patch.
ck.activate(ctx,b)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='DESELECT')
bm=bmesh.from_edit_mesh(b.data);bm.verts.ensure_lookup_table()
for v in bm.verts:
    v.select=(v.co.z>.75 and v.co.x>0)
bmesh.update_edit_mesh(b.data)
s.custom_name='Custom patch';s.kind='SURFACE'
assert bpy.ops.ck.add_patch_pivot()=={'FINISHED'}
d=ck.meta(b);patch=ck.active_id(ctx,b,d)
assert d['controls'][patch]['weight_source']=='PATCH'
assert np.count_nonzero(ck.weight_array(b,d['controls'][patch]['group']))>0
assert bpy.ops.ck.remove_control('EXEC_DEFAULT')=={'FINISHED'}
assert len(ck.meta(b)['controls'])==4
# Topology modification must not silently rebind existing controls.
assert bpy.ops.ck.edit_master()=={'FINISHED'}
bm=bmesh.from_edit_mesh(b.data);bm.edges.ensure_lookup_table();bmesh.ops.subdivide_edges(bm,edges=[bm.edges[0]],cuts=1);bmesh.update_edit_mesh(b.data)
try:assert bpy.ops.ck.rebase_master('EXEC_DEFAULT')=={'CANCELLED'}
except RuntimeError as exc:assert '정점 연결 구조' in str(exc)
assert len(ck.meta(b)['controls'])==4
nverts=len(b.data.vertices);expected=ck.basis(b).copy()
ordinary=b.vertex_groups.new(name='ordinary_rig');ordinary.add([0],.6,'REPLACE')
assert bpy.ops.ck.clean_copy()=={'FINISHED'}
n=ctx.object
assert n!=b and len(n.data.vertices)==nverts and ck.META not in n
assert n.data.shape_keys is None
np.testing.assert_array_equal(ck.basis(n),expected)
assert n.vertex_groups.get('ordinary_rig') and abs(n.vertex_groups['ordinary_rig'].weight(0)-.6)<1e-6
assert not any(g.name.startswith('CK_') for g in n.vertex_groups)
assert len(ck.meta(b)['controls'])==4 and s.edit_owner is None
assert bpy.ops.ck.register_model()=={'FINISHED'}
assert len(ck.meta(s.body)['controls'])==0
print('CK023_EDIT_DELETE_CANCEL_PIVOT_WEIGHTS_PASS',nverts)
character_kit.unregister()
