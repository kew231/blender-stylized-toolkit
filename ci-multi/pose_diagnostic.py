"""Blender armature bend diagnostics on independent disposable mesh copies.
This measures a controlled two-bone rig, not an existing artist rig or
a guarantee of automatic skeletal retargeting by Character Kit.
"""
import bpy
import numpy as np
from mathutils import Vector,Quaternion
from character_kit.large_body_quality import triangle_measure

def mapped_landmark(base,coords,point,mask,height):
    dist=np.linalg.norm(base-point,axis=1)
    ids=np.flatnonzero(mask>.7)
    if len(ids)<8:raise ValueError('insufficient limb support')
    ids=ids[np.argsort(dist[ids])[:min(64,len(ids))]]
    weight=np.exp(-(dist[ids]/max(.035*height,1e-8))**2)
    weight/=max(weight.sum(),1e-15)
    return point+np.sum((coords[ids]-base[ids])*weight[:,None],axis=0)

def evaluate_joint(base,coords,faces,chain,front,region,volume):
    a=np.asarray(base,float);x=np.asarray(coords,float);p,j,q,mask=chain
    height=float(np.ptp(a[:,2]));u=q-j;length=np.linalg.norm(u)
    if length<1e-8:raise ValueError('invalid distal length')
    direction=u/length
    t=(a-j)@direction
    blend=np.clip((t+.12*length)/(.24*length),0.,1.)
    blend=blend**3*(10+blend*(-15+6*blend))
    blend*=np.clip(mask,0.,1.)
    scene=bpy.context.scene;view=bpy.context.view_layer
    active=view.objects.active;selected=list(bpy.context.selected_objects)
    arm=None;mesh=None;obj=None;ad=None
    try:
        points=[mapped_landmark(a,x,v,mask,height) for v in (p,j,q)]
        ad=bpy.data.armatures.new('CK diagnostic skeleton')
        arm=bpy.data.objects.new('CK diagnostic skeleton',ad);scene.collection.objects.link(arm)
        for o in selected:o.select_set(False)
        arm.select_set(True);view.objects.active=arm
        bpy.ops.object.mode_set(mode='EDIT')
        parent=ad.edit_bones.new('proximal');parent.head=Vector(points[0]);parent.tail=Vector(points[1])
        child=ad.edit_bones.new('distal');child.head=parent.tail;child.tail=Vector(points[2]);child.parent=parent;child.use_connect=True
        bpy.ops.object.mode_set(mode='OBJECT')
        mesh=bpy.data.meshes.new('CK diagnostic mesh');mesh.from_pydata(x.tolist(),[],faces);mesh.update()
        obj=bpy.data.objects.new('CK diagnostic mesh',mesh);scene.collection.objects.link(obj)
        g0=obj.vertex_groups.new(name='proximal');g1=obj.vertex_groups.new(name='distal')
        # Uniform endpoints assigned in batches, only the transition per vertex.
        stationary=np.flatnonzero(blend<=1e-8);rigid=np.flatnonzero(blend>=1-1e-8)
        if len(stationary):g0.add(stationary.tolist(),1.,'REPLACE')
        if len(rigid):g1.add(rigid.tolist(),1.,'REPLACE')
        for i in np.flatnonzero((blend>1e-8)&(blend<1-1e-8)):
            g0.add([int(i)],float(1-blend[i]),'REPLACE');g1.add([int(i)],float(blend[i]),'REPLACE')
        mod=obj.modifiers.new('Controlled bend','ARMATURE');mod.object=arm;mod.use_deform_preserve_volume=volume
        mesh.calc_loop_triangles()
        tri=np.array([tuple(t.vertices) for t in mesh.loop_triangles],int)
        radius=.18*min(length,np.linalg.norm(j-p))
        band=(np.abs(t)<radius)&(np.linalg.norm(a-j,axis=1)<2.5*radius)&(mask>.65)
        joint_tri=tri[np.all(band[tri],axis=1)]
        if len(joint_tri)<8:raise ValueError('insufficient joint triangles')
        area,quality=triangle_measure(x[joint_tri]);good=(area>1e-15)&(quality>1e-8)
        joint_tri=joint_tri[good];area=area[good];quality=quality[good]
        if len(joint_tri)<8:raise ValueError('insufficient nondegenerate triangles')
        axis=np.cross(points[2]-points[1],np.array([0.,front if region=='elbow' else -front,0.]))
        axis/=max(np.linalg.norm(axis),1e-12)
        bone=arm.pose.bones['distal'];bone.rotation_mode='QUATERNION'
        local=bone.bone.matrix_local.to_3x3().inverted()@Vector(axis)
        out={};last=None
        for angle in (0,30,45,60,90,120):
            bone.rotation_quaternion=Quaternion(local,float(np.deg2rad(angle)));view.update()
            ev=obj.evaluated_get(bpy.context.evaluated_depsgraph_get());me=ev.to_mesh()
            try:
                arr=np.empty(len(me.vertices)*3,np.float32);me.vertices.foreach_get('co',arr)
                y=arr.reshape(-1,3).astype(float)
            finally:ev.to_mesh_clear()
            assert y.shape==x.shape and np.isfinite(y).all()
            assert np.max(np.linalg.norm(y[stationary]-x[stationary],axis=1))<2e-5
            if angle==0:np.testing.assert_allclose(y,x,atol=2e-5,rtol=0)
            ar,qu=triangle_measure(y[joint_tri])
            out[str(angle)]={'area_compression_p95':float(np.percentile(np.maximum(-np.log(np.maximum(ar/area,1e-12)),0.),95)),
                             'aspect_loss_p95':float(np.percentile(np.maximum(-np.log(np.maximum(qu/quality,1e-12)),0.),95)),
                             'joint_triangles':len(joint_tri),'max_displacement_mm':float(np.max(np.linalg.norm(y-x,axis=1))*1000)}
            if angle==90:last=y
        assert out['90']['max_displacement_mm']>1.
        return out,last
    finally:
        if arm is not None and bpy.context.object is arm and arm.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
        if obj is not None:bpy.data.objects.remove(obj,do_unlink=True)
        if mesh is not None and mesh.users==0:bpy.data.meshes.remove(mesh)
        if arm is not None:bpy.data.objects.remove(arm,do_unlink=True)
        if ad is not None and ad.users==0:bpy.data.armatures.remove(ad)
        for o in selected:
            if o.name in view.objects:o.select_set(True)
        if active is not None and active.name in view.objects:view.objects.active=active

def compare(base,coords,faces,plan,front):
    report={};renders={}
    for region,chain in (('knee',plan['legs'][1]),('elbow',plan['arms'][1])):
        report[region]={}
        for label,x in (('original',base),('morph',coords)):
            report[region][label]={}
            for volume in (False,True):
                metrics,bent=evaluate_joint(base,x,faces,chain,front,region,volume)
                method='preserve_volume' if volume else 'linear'
                report[region][label][method]=metrics
                if volume:renders[region+'_'+label]=bent
    return report,renders
