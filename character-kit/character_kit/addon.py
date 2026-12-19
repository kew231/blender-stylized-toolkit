"""Blender integration. All stored transforms are in master object local space."""
import bpy
from . import runtime_i18n as _i18n
from bpy.props import (StringProperty, BoolProperty, FloatProperty, IntProperty,
                       EnumProperty, PointerProperty)
from bpy.types import Operator, Panel, PropertyGroup, AddonPreferences
from bpy_extras import view3d_utils
from bpy_extras.io_utils import ImportHelper
from bpy.app.handlers import persistent
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import json, os, uuid, time, traceback
from pathlib import Path
import numpy as np
from . import core, precision, eye, face, volume, wizard, surface_smooth, landmark_guide, landmark_weights, arm_support, auto_detail, detail_link, adaptive_engine, body_chain, mesh_audit, final_solver, structure, quick_shape, shape_quality, proportion, silhouette, detail_shapes, large_body, large_body_quality

META='ck_metadata_v1'; OWNER='ck_owner'; CID='ck_control_id'; PID='ck_part_id'; KIT='ck_kit_collection'
FOLLOW='ck_detail_follow_offset'
FOLLOW_ROT='ck_detail_follow_rotation'
KEY='CK_PREVIEW'; MASK='CK_PROTECT'; VERSION='0.13.1'; GUIDE='ck_socket_guide'
CACHE={}; GEOMETRY_CACHE={}; WIZ_GEOM={}; BUSY=False; LAST_ERROR=''; PAINT=None; MODES={}; FAILED_POLLS={}
CENTER_DRAW=None; CENTER_SHADER=None; CENTER_BATCH=None; CENTER_BATCH_KEY=None; CENTER_DRAW_COUNT=0; CENTER_DRAW_ERROR=''
I4=Matrix.Identity(4)
REGIONS=[('CUSTOM','직접 이름 지정',''),('CHIN','턱 중심',''),('JAW','턱 옆',''),('JAW_HINGE','턱관절 회전 중심',''),('CHEEK','광대',''),('CHEEK_PAD','볼살',''),('NASOLABIAL','팔자/입 주변',''),('TEMPLE','관자놀이',''),('FOREHEAD','이마',''),('EYE_BAG','눈 밑',''),('ORBIT','안와 중심',''),('EYE_IN','눈 안쪽',''),('EYE_OUT','눈꼬리',''),('EYE_UP','위 눈꺼풀',''),('EYE_LOW','아래 눈꺼풀',''),('BROW','눈썹 중심',''),('BROW_IN','눈썹 안쪽',''),('BROW_OUT','눈썹 꼬리',''),('BROW_ARCH','눈썹 굴곡',''),('NOSE_ROOT','미간/코 시작',''),('NOSE_BRIDGE','콧대',''),('NOSE','코끝',''),('NOSTRIL','콧방울',''),('NOSE_WING','콧볼',''),('COLUMELLA','비주',''),('PHILTRUM','인중',''),('MOUTH_CENTER','입 중심',''),('MOUTH','입꼬리',''),('LIP','입술 중앙',''),('LIP_UP','윗입술 중심',''),('LIP_LOW','아랫입술 중심',''),('LIP_BOW','입술 산',''),('LIP_EDGE','입술 외곽',''),('CHIN_CREASE','턱 아래 입술 경계',''),('EAR','귀',''),('HEAD','두상',''),('NECK','목',''),('SHOULDER','어깨',''),('ELBOW','팔꿈치',''),('WRIST','손목',''),('HAND','손',''),('FINGER','손가락',''),('CHEST','가슴',''),('WAIST','허리',''),('HIP','골반',''),('KNEE','무릎',''),('ANKLE','발목',''),('FOOT','발','')]
REGIONS += [(r[0],r[1],'독립 볼륨 조작점') for r in volume.REGIONS]
KINDS=[('SURFACE','표면',''),('JOINT','관절',''),('VOLUME','볼륨',''),('SCALE','크기',''),('ROTATION','회전',''),('FREE','이동·회전·크기','')]


def uid(): return uuid.uuid4().hex[:12]
def matlist(m): return [[float(x) for x in row] for row in m]
def arr(m): return np.array(matlist(m), dtype=float)
def meta(body): return json.loads(body[META])
def put(body,d): body[META]=json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False); invalidate(body)
def invalidate(body=None):
    if body is None: CACHE.clear(); GEOMETRY_CACHE.clear(); WIZ_GEOM.clear(); FAILED_POLLS.clear()
    else: CACHE.pop(body.as_pointer(),None); FAILED_POLLS.pop(body.as_pointer(),None)
def body_for(context):
    ob=context.object
    if ob and META in ob:return ob
    b=context.scene.ck.body
    valid=b if b and META in b and context.scene.objects.get(b.name)==b else None
    if ob and OWNER in ob:
        owner=ob.get(OWNER)
        # Registered pivot selections normally belong to the last master.
        # Avoid a full-scene scan, which grows with unrelated game assets.
        if valid and valid.get(OWNER)==owner:return valid
        for candidate in context.scene.objects:
            if META in candidate and candidate.get(OWNER)==owner:return candidate
    return valid

def require_body(context):
    b=body_for(context)
    if not b: raise ValueError('먼저 마스터 모델을 등록하거나 불러오세요.')
    if b.type!='MESH': raise ValueError('마스터는 Mesh여야 합니다.')
    context.scene.ck.body=b
    return b

def coll_for(b):
    for c in b.users_collection:
        if c.get(KIT)==b.get(OWNER): return c
    raise ValueError('Character Kit 컬렉션이 없습니다.')

def objects_for(b, prop):
    items=[o for o in coll_for(b).objects if prop in o and o.get(OWNER)==b.get(OWNER)]
    result={o[prop]:o for o in items}
    if len(items)!=len(result): raise ValueError('중복 ID: 애드온 기능으로 복제/등록하세요.')
    return result

def basis(b):
    sk=b.data.shape_keys
    source=sk.reference_key.data if sk else b.data.vertices
    a=np.empty(len(source)*3,dtype=np.float32); source.foreach_get('co',a)
    return a.reshape(-1,3).astype(float)

def edges_faces(b):
    return [tuple(e.vertices) for e in b.data.edges],[tuple(p.vertices) for p in b.data.polygons]

def topo(b):
    e,f=edges_faces(b); return core.topology_hash(len(b.data.vertices),f,e)

def base_hash(a):
    import hashlib
    return hashlib.sha256(np.asarray(a,dtype='<f4').tobytes()).hexdigest()

def activate(context,o,solo=True):
    if context.object and context.object.mode!='OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
    if solo:
        for x in context.selected_objects: x.select_set(False)
    o.hide_set(False); o.select_set(True); context.view_layer.objects.active=o

def setup_key(b):
    keys=b.data.shape_keys
    if keys and not keys.use_relative: raise ValueError('Absolute Shape Keys는 지원하지 않습니다.')
    if not keys: b.shape_key_add(name='Basis',from_mix=False)
    k=b.data.shape_keys.key_blocks.get(KEY)
    if not k: k=b.shape_key_add(name=KEY,from_mix=False)
    k.relative_key=b.data.shape_keys.reference_key; k.mute=False; k.value=1.0; k.slider_min=0; k.slider_max=1
    return k

def weight_array(b, group):
    n=len(b.data.vertices); result=np.zeros(n,dtype=float)
    g=b.vertex_groups.get(group)
    if not g: return result
    idx=g.index
    for v in b.data.vertices:
        for w in v.groups:
            if w.group==idx: result[v.index]=w.weight; break
    return result

def weight_arrays(b,names):
    result={name:np.zeros(len(b.data.vertices),dtype=np.float32) for name in names}
    by_index={g.index:result[name] for name in result if (g:=b.vertex_groups.get(name)) is not None}
    for v in b.data.vertices:
        for w in v.groups:
            arr=by_index.get(w.group)
            if arr is not None:arr[v.index]=w.weight
    return result

def write_weights(b,name,weights):
    if b.mode!='OBJECT': raise ValueError('Weight Paint 종료 후 실행하세요.')
    weights=np.asarray(weights,dtype=float)
    if weights.shape != (len(b.data.vertices),) or not np.isfinite(weights).all():
        raise ValueError('정점 수 또는 웨이트 값이 올바르지 않습니다.')
    g=b.vertex_groups.get(name)
    if g is None:g=b.vertex_groups.new(name=name)
    else:
        idx=g.index
        old=[v.index for v in b.data.vertices if any(w.group==idx for w in v.groups)]
        if old:g.remove(old)
    # 1/4096 quantization reduces RNA calls, retains sufficient precision.
    quant=np.rint(np.clip(weights,0,1)*4096).astype(int)
    nonzero=np.flatnonzero(quant)
    if not len(nonzero):return g
    order=nonzero[np.argsort(quant[nonzero],kind='stable')];sorted_q=quant[order];bounds=np.r_[0,np.flatnonzero(np.diff(sorted_q))+1,len(order)]
    for start,end in zip(bounds[:-1],bounds[1:]):
        if end>start and sorted_q[start]: g.add(order[start:end].tolist(),float(sorted_q[start])/4096,'REPLACE')
    return g

def active_id(context,b,d=None):
    d=d or meta(b); o=context.object
    if o and o.get(OWNER)==b.get(OWNER) and o.get(CID) in d['controls']: return o[CID]
    name=context.scene.ck.control_group
    cid=next((cid for cid,v in d['controls'].items() if v['group']==name),None)
    if cid and context.scene.ck.section=='MORPH' and (context.scene.ck.control_filter!='ALL' or context.scene.ck.control_search):
        if cid not in wizard.filter_ids(d['controls'],REGION_LABELS,context.scene.ck.control_filter,context.scene.ck.control_search):return None
    return cid

def require_control(context,b,d=None):
    d=d or meta(b); cid=active_id(context,b,d)
    if not cid: raise ValueError('조작점을 선택하거나 목록에서 CK 그룹을 선택하세요.')
    return cid

def select_control(context,b,cid):
    d=meta(b); h=objects_for(b,CID).get(cid)
    context.scene.ck.control_group=d['controls'][cid]['group']
    context.scene.ck.strength=d['controls'][cid]['strength']; context.scene.ck.enabled=d['controls'][cid].get('enabled',True); context.scene.ck.kind=d['controls'][cid]['kind']
    if 'weight_radius_pct' in d['controls'][cid]:context.scene.ck.radius=d['controls'][cid]['weight_radius_pct']
    if 'weight_hardness' in d['controls'][cid]:context.scene.ck.hardness=d['controls'][cid]['weight_hardness']
    if h: activate(context,h)

def control_basis(o):
    if o.get(FOLLOW_ROT):
        # Reconstruct the user's channels, excluding the display-only frame.
        if o.rotation_mode=='QUATERNION':q=o.rotation_quaternion
        elif o.rotation_mode=='AXIS_ANGLE':
            from mathutils import Quaternion
            aa=o.rotation_axis_angle;q=Quaternion(Vector(aa[1:]),aa[0])
        else:q=o.rotation_euler.to_quaternion()
        return Matrix.LocRotScale(o.location,q,o.scale)
    m=o.matrix_basis
    if o.get(FOLLOW):
        m=m.copy();m.translation=o.location
    return m

def clear_detail_rotation(o):
    if o.get(FOLLOW_ROT):
        o.delta_rotation_euler=(0.,0.,0.);o.delta_rotation_quaternion=(1.,0.,0.,0.);del o[FOLLOW_ROT]

def clear_detail_offset(o):
    clear_detail_rotation(o)
    if o.get(FOLLOW):
        o.delta_location=(0.,0.,0.);del o[FOLLOW]

def local_matrix(o,b):
    if o.parent==b: return o.matrix_parent_inverse @ control_basis(o)
    if o.parent and o.parent.get(CID) and o.parent.get(OWNER)==b.get(OWNER):
        return local_matrix(o.parent,b) @ o.matrix_parent_inverse @ control_basis(o)
    return b.matrix_world.inverted_safe() @ o.matrix_world

def set_local(o,b,m):
    m=Matrix(m)
    offset=o.delta_location.copy() if o.get(FOLLOW) else None
    rotation=(o.delta_rotation_euler.copy(),o.delta_rotation_quaternion.copy()) if o.get(FOLLOW_ROT) else None
    if offset is not None:o.delta_location=(0.,0.,0.)
    if rotation is not None:o.delta_rotation_euler=(0.,0.,0.);o.delta_rotation_quaternion=(1.,0.,0.,0.)
    try:
        if o.parent==b: o.matrix_basis=o.matrix_parent_inverse.inverted_safe() @ m
        elif o.parent and o.parent.get(CID) and o.parent.get(OWNER)==b.get(OWNER):
            o.matrix_basis=o.matrix_parent_inverse.inverted_safe() @ local_matrix(o.parent,b).inverted_safe() @ m
        else: o.matrix_world=b.matrix_world @ m
    finally:
        if offset is not None:o.delta_location=offset
        if rotation is not None:o.delta_rotation_euler=rotation[0];o.delta_rotation_quaternion=rotation[1]

def parent_local(o,parent,b,m):
    clear_detail_offset(o)
    o.parent=parent; o.matrix_parent_inverse=Matrix.Identity(4); set_local(o,b,m)

def mirror_mapping(b,c,d):
    key=(float(d.get('plane',0.)),float(d.get('mirror_tol',.001)))
    if c.get('mirror_key')==key and 'mirror' in c:return c['mirror']
    ref=c.get('geometry_ref',c)
    cache=ref.setdefault('mirror_maps',{})
    if key in cache:
        c['mirror_key']=key;c['mirror']=cache[key];return c['mirror']
    a=c['base']; tree=KDTree(len(a))
    for i,p in enumerate(a): tree.insert(Vector(p),i)
    tree.balance(); plane=d.get('plane',0.)
    q=a.copy(); q[:,0]=2*plane-q[:,0]
    found=[tree.find(Vector(v)) for v in q]
    c['mirror']=core.mutual_mirror_map(a,[x[1] for x in found],[x[2] for x in found],max(c['diag']*d.get('mirror_tol',.001),1e-7))
    c['mirror_key']=key;keep_recent(cache,key,c['mirror'])
    return c['mirror']

def keep_recent(cache,key,value,limit=2):
    cache.pop(key,None);cache[key]=value
    # A large cached master should never sit beside a second master, even
    # when the next selection is small. Mirror-map caches contain arrays
    # rather than geometry dictionaries and keep their usual policy.
    if any(isinstance(v,dict) and 'base' in v and len(v['base'])>=50000 for v in cache.values()):
        limit=1
    while len(cache)>limit:cache.pop(next(iter(cache)))
    return value

def geometry_reference(b,d,a,e,f):
    # Validate hashes before reusing geometry; metadata edits cannot hide topology changes.
    signature=(b.data.as_pointer(),d['topology'],d['basis_hash'])
    ref=GEOMETRY_CACHE.get(signature)
    if ref is None:
        b.data.calc_loop_triangles()
        triangles=[tuple(t.vertices) for t in b.data.loop_triangles]
        ref={'base':a,'edges':e,'faces':f,'triangles':triangles,
             'diag':max(float(np.linalg.norm(np.ptp(a,axis=0))),1e-6),
             'smooth_graph':surface_smooth.prepare(a,e)}
        ref['quality_reference']=face.quality_reference(a,e,triangles)
    return keep_recent(GEOMETRY_CACHE,signature,ref,limit=1 if len(a)>=50000 else 2)

def build_cache(b):
    d=meta(b); a=basis(b); e,f=edges_faces(b)
    if core.topology_hash(len(a),f,e)!=d['topology'] or base_hash(a)!=d['basis_hash']:
        raise ValueError('마스터 Basis 또는 토폴로지가 변경됨. 원본 복구 또는 새로 등록 필요.')
    ref=geometry_reference(b,d,a,e,f)
    a,e,f=ref['base'],ref['edges'],ref['faces']
    handles=objects_for(b,CID); parts=objects_for(b,PID)
    if set(handles)!=set(d['controls']) or set(parts)!=set(d['parts']):
        raise ValueError('조작점/파츠 데이터 누락. 삭제 대신 애드온의 제거 기능을 사용하세요.')
    core.depths(d['controls'])
    for cid,v in d['controls'].items():
        if not b.vertex_groups.get(v['group']): raise ValueError('변형 그룹 누락: '+v['label'])
        expected=handles[v['parent']] if v.get('parent') else b
        if handles[cid].parent!=expected: raise ValueError('조작점 부모 연결이 변경됨: '+v['label'])
    w={cid:np.zeros(len(a),dtype=np.float32) for cid in d['controls']}
    protect=np.zeros(len(a),dtype=float)
    by_index={b.vertex_groups[v['group']].index:w[cid] for cid,v in d['controls'].items()}
    if b.vertex_groups.get(MASK): by_index[b.vertex_groups[MASK].index]=protect
    for vert in b.data.vertices:
        for group in vert.groups:
            if group.group in by_index: by_index[group.group][vert.index]=group.weight
    w=core.inherited_weights(d['controls'],w,copy=False)
    for cid,info in d['controls'].items():
        side=int(info.get('volume_side',0))
        if side: w[cid]=volume.restrict_weights(a,w[cid],d['plane'],side,float(info.get('volume_feather',0)))
    detail_link.augment(d['controls'],w,a,d['plane'],d.get('detail_support',0.))
    influence=np.zeros(len(a))
    for value in w.values():np.maximum(influence,value,out=influence)
    c={**ref,'geometry_ref':ref,'d':d,'handles':handles,'parts':parts,'weights':w,'protect':protect,'influence':influence,
       'prepared':core.prepare_deform(a,d['controls'],w,protect),
       'last':None,'locals':{cid:arr(control_basis(o)) for cid,o in handles.items()},'result':a.copy(),'smooth':False}
    return keep_recent(CACHE,b.as_pointer(),c,limit=1 if len(a)>=50000 else 2)

def get_cache(b):
    c=CACHE.get(b.as_pointer())
    return keep_recent(CACHE,b.as_pointer(),c,limit=1 if len(c['base'])>=50000 else 2) if c is not None else build_cache(b)

def sync_mirror_controls(b,c,context):
    d=c['d']; h=c['handles']; now={cid:arr(control_basis(o)) for cid,o in h.items()}
    before=c.get('locals'); c['locals']=now
    if before is None or not context.scene.ck.mirror_move: return
    active=context.object; active_cid=active.get(CID) if active else None
    done=set()
    for cid,v in d['controls'].items():
        pair=v.get('pair')
        if not pair or pair not in h or cid in done: continue
        done.update((cid,pair))
        changed=[k for k in (cid,pair) if k in before and not np.allclose(now[k],before[k],atol=1e-7)]
        if not changed: continue
        source=active_cid if active_cid in changed else changed[0]
        dest=pair if source==cid else cid
        # mirror relative to rest in body coordinates; handles must be in corresponding hierarchies.
        t=arr(local_matrix(h[source],b)) @ np.linalg.inv(np.array(d['controls'][source]['rest']))
        m=core.mirror_delta(t,d.get('plane',0.)) @ np.array(d['controls'][dest]['rest'])
        set_local(h[dest],b,m)
    c['locals']={cid:arr(control_basis(o)) for cid,o in h.items()}

def active_shapes(b):
    sk=b.data.shape_keys
    if not sk:return []
    return [k for k in sk.key_blocks if k.name not in {KEY,REF_KEY,sk.reference_key.name} and not k.mute and abs(k.value)>1e-8]

def shape_signature(b):
    return tuple((k.name,float(k.value),k.relative_key.name,k.vertex_group) for k in active_shapes(b))

def key_coords(k):
    a=np.empty(len(k.data)*3,np.float32); k.data.foreach_get('co',a);return a.reshape(-1,3).astype(float)

def visible_shapes(b,preview):
    records=[]
    for k in active_shapes(b):
        ref=preview if k.relative_key.name==KEY else key_coords(k.relative_key)
        w=weight_array(b,k.vertex_group) if k.vertex_group and b.vertex_groups.get(k.vertex_group) else None
        records.append((key_coords(k),ref,k.value,w))
    return face.mix_relative_shapes(preview,records) if records else preview

def require_no_mixed_shapes(b):
    if active_shapes(b): raise ValueError('먼저 일반 Shape Key 값을 0으로 되돌리세요. 조작점 변형만 캡처/확정합니다.')

def socket_pose(c,result,p):
    if p.get('socket'):
        return face.socket_tree(c['base'],result,c['d'].get('sockets',{}))[p['socket']]
    ids=p['indices']
    if p.get('fit')=='MULTI':
        return eye.fit_socket(c['base'][ids],result[ids],p['mode'])
    return core.socket_frame(result[ids],p.get('mode')=='SCALE',p['lengths'])[0]

def part_transforms(c,result):
    # Compute all socket frames before changing any mesh or part; fail as a unit.
    plans=[]
    sockets=face.socket_tree(c['base'],result,c['d'].get('sockets',{}))
    for pid,p in c['d']['parts'].items():
        if p.get('mode') in {'SURFACE','CURVE_FIT'}: continue
        indices=p['indices']
        try:
            frame=sockets[p['socket']] if p.get('socket') else socket_pose(c,result,p)
        except ValueError as exc:
            raise ValueError('파츠 소켓 붕괴: '+p['label']+' / '+str(exc)) from exc
        plans.append((c['parts'][pid],frame @ np.array(p['offset'])))
    return plans

def legacy_deform_geometry(c,currents):
    d=c['d']
    structural=c['base']; active=[]
    if d.get('structure_scale',False):
        if 'structure_plans' not in c:c['structure_plans']=structure.prepare(c['base'],d['controls'],d['plane'],c['protect'])
        structural,currents,active=structure.separate(c['base'],d['controls'],currents,c['structure_plans'])
    result=core.deform_prepared(c['base'],currents,c['prepared'],d.get('blend_mode','BALANCED'))
    raw=result
    if d.get('smooth',0)>0 and not np.array_equal(result,c['base']):
        # Only changed controls contribute to the regularizer. Keep anchors exact.
        inf=precision.active_influence(c['base'],d['controls'],currents,c['weights'])
        if d.get('smooth_mode','LEGACY')=='LOCAL':
            result=surface_smooth.smooth_local(c['base'],result,inf,c['smooth_graph'],d.get('iterations',6),d['smooth'],c['protect'])
        else:
            result=precision.refine(c['base'],result,c['edges'],inf,d.get('iterations',4),d['smooth'],c['protect'])
    if d.get('smooth',0)>0 and not np.array_equal(raw,c['base']):
        # Do not let unequal mesh connectivity split coherent UV seams.
        weight_seams(c)
        result=landmark_weights.synchronize_displacement_batched(c['base'],raw,result,c['seam_batches'],c['protect'],c['diag']*1e-6)
    if d.get('quality_guard',True) and d.get('smooth',0)>0 and not np.array_equal(raw,c['base']):
        result=face.select_regularized_cached(c['base'],raw,result,inf,c['quality_reference'])
    if active:result=result+(structural-c['base'])
    return result

def guard_distortion(c,result):
    ref=c['geometry_ref']
    if 'distortion_reference' not in ref:
        ref['distortion_reference']=adaptive_engine.distortion_reference(c['base'],c['edges'],c['triangles'])
    weight_seams(c)
    reference=ref['distortion_reference']
    old=adaptive_engine.repair_distortion(c['base'],result,reference,c['smooth_graph'],c['protect'],c['seam_batches'],c['diag']*1e-6)
    if old[1]==1. and not old[2]:return old
    active=np.any(result!=c['base'],axis=1)
    return final_solver.constrained_strain(c['base'],result,adaptive_engine.active_reference(reference,active),c['smooth_graph'],c['protect'],c['seam_batches'],adaptive_engine.distortion_counts,old)


def deform_geometry(c,currents):
    d=c['d']
    if d.get('morph_engine','LEGACY')!='ADAPTIVE':
        return legacy_deform_geometry(c,currents)
    if 'adaptive' not in c:
        c['adaptive']=adaptive_engine.prepare(c['base'],c['triangles'],d['controls'],c['weights'],c['protect'],d['plane'])
    p=c['adaptive']
    if p is None:return legacy_deform_geometry(c,currents)
    key=tuple((k,tuple(currents[k].ravel())) for k in p['primary'])
    cached=c.get('adaptive_field')
    if cached is None or cached[0]!=key:
        main=dict(c, d=dict(d,controls=p['primary']), prepared=p['main'],
                  weights={k:c['weights'][k] for k in p['primary']})
        primary=legacy_deform_geometry(main,{k:currents[k] for k in p['primary']})
        factor=1.;local=False
        if d.get('strain_guard',False) and not np.array_equal(primary,c['base']):
            primary,factor,local=guard_distortion(c,primary)
        offsets={k:adaptive_engine.follow(c['base'],primary,b) for k,b in p['bindings'].items()}
        frames={k:final_solver.surface_rotation(c['base'],primary,b) for k,b in p['bindings'].items()} if d.get('surface_frame',False) else {}
        cached=(key,primary,offsets,factor,local,frames)
        c['adaptive_field']=cached
    primary=cached[1]
    c['primary_strain']=cached[3:5]
    if all(np.array_equal(currents[k],np.asarray(v['rest'])) for k,v in p['secondary'].items()):
        return primary.copy()
    residual_currents={}
    for k,v in p['secondary'].items():
        offset=cached[2].get(k,np.zeros(3)) if d.get('detail_follow',True) else np.zeros(3)
        if d.get('detail_follow',True) and k in cached[5]:
            residual_currents[k]=final_solver.transport_frame(v['rest'],currents[k],offset,cached[5][k])
        else:residual_currents[k]=adaptive_engine.transport_current(v['rest'],currents[k],offset)
    raw=core.deform_prepared(primary,residual_currents,p['residual'],'DIRECT')
    if np.array_equal(raw,primary):return raw
    # Regularize only the residual displacement, not the already deformed face.
    inf=precision.active_influence(c['base'],p['secondary'],residual_currents,p['weights'])
    refined=raw
    if d.get('smooth',0)>0:
        refined=surface_smooth.smooth_local(primary,raw,inf,c['smooth_graph'],d.get('iterations',6),d['smooth'],c['protect'])
        weight_seams(c)
        refined=landmark_weights.synchronize_displacement_batched(primary,raw,refined,c['seam_batches'],c['protect'],c['diag']*1e-6)
        if d.get('quality_guard',True):
            refined=face.select_regularized_cached(c['base'],raw,refined,inf,c['quality_reference'])
            refined=adaptive_engine.area_guard(primary,raw,refined,c['triangles'],inf)
    return refined

def detail_follow_positions(b,c,currents,result):
    """Use main-only surface displacement, not a second mesh transform.
    Cache the field when only secondary points change. No double deformation."""
    d=c['d'];h=c['handles'];controls=d['controls']
    if not d.get('detail_follow',True):
        return {}
    if d.get('morph_engine','LEGACY')=='ADAPTIVE' and c.get('adaptive_field') is not None:
        return c['adaptive_field'][2]
    samples=c.get('detail_samples')
    if samples is None:
        samples={}
        child_parents={v.get('parent') for v in controls.values()}
        for cid,info in controls.items():
            if not detail_link.eligible(info) or cid in child_parents or h[cid].parent!=b:continue
            if not any(k in controls and not controls[k].get('detail_key') for k in info['detail_anchors']):continue
            ix=detail_link.sample_index(c['base'],np.asarray(info['rest'])[:3,3],c['weights'][cid])
            if ix is not None:samples[cid]=ix
        c['detail_samples']=samples
    if not samples:return {}
    secondary={i for i,v in controls.items() if v.get('detail_key')}
    rest={i:np.asarray(controls[i]['rest'],float) for i in secondary}
    # If an advanced user has made a hierarchy under a secondary control,
    # don't isolate that hierarchy; this feature supports free surface details.
    if any(v.get('parent') in secondary for v in controls.values()):return {}
    key=tuple((i,tuple(m.ravel())) for i,m in currents.items() if i not in secondary)
    cached=c.get('detail_follow_field')
    if cached is not None and cached[0]==key:field=cached[1]
    else:
        if all(np.allclose(currents[i],rest[i],rtol=0,atol=1e-7) for i in secondary):
            primary=result
        else:
            primary=deform_geometry(c,{**currents,**rest})
        # Store only sampled offsets, not another full-size vertex array.
        field={cid:np.asarray(primary[ix]-c['base'][ix],float) for cid,ix in samples.items()}
        c['detail_follow_field']=(key,field)
    return field

def apply_detail_follow(b,c,offsets):
    field=c.get('adaptive_field');frames=field[5] if field is not None and len(field)>5 and c['d'].get('detail_follow',True) else {}
    frames=c.pop('display_frames',frames)
    for cid,o in c['handles'].items():
        if cid not in offsets:
            clear_detail_offset(o);continue
        v=offsets[cid]
        frame=frames.get(cid)
        if frame is None or np.allclose(frame,np.eye(3),atol=1e-8) or o.rotation_mode=='AXIS_ANGLE':clear_detail_rotation(o)
        else:
            # Generated residual handles are directly parented to the master.
            parent_rotation=o.matrix_parent_inverse.to_3x3().normalized()
            q=(parent_rotation.inverted_safe() @ Matrix(frame.tolist()) @ parent_rotation).to_quaternion()
            if not o.get(FOLLOW_ROT):o[FOLLOW_ROT]=True
            if o.rotation_mode=='QUATERNION':
                if o.delta_rotation_quaternion.rotation_difference(q).angle>1e-7:o.delta_rotation_quaternion=q
            else:
                e=q.to_euler('XYZ',o.delta_rotation_euler)
                if (Vector(e)-Vector(o.delta_rotation_euler)).length>1e-7:o.delta_rotation_euler=e
        if np.max(np.abs(v))<=1e-12:
            if o.get(FOLLOW):o.delta_location=(0.,0.,0.);del o[FOLLOW]
            continue
        # delta_location is reserved for generated surface controls only.
        # It changes the displayed location, not the stored morph transform.
        delta=o.matrix_parent_inverse.to_3x3().inverted_safe() @ Vector(v)
        if not o.get(FOLLOW):o[FOLLOW]=True
        if (o.delta_location-delta).length>1e-9:o.delta_location=delta

def overlap_query(c,force_full=False):
    ref=c['geometry_ref'];tri=np.asarray(c['triangles'],dtype=np.intp).reshape(-1,3);base=c['base']
    if len(tri)>mesh_audit.MAX_TRIANGLES:raise ValueError(f'교차 검사는 삼각형 {mesh_audit.MAX_TRIANGLES:,}개 이하에서 지원합니다.')
    groups=weight_seams(c);rep=mesh_audit.representatives(len(base),groups)
    if 'overlap_indices' not in ref:ref['overlap_indices']=tri.tolist()
    indices=ref['overlap_indices']
    def full(a):
        tree=BVHTree.FromPolygons([Vector(v) for v in a],indices,all_triangles=True,epsilon=0.)
        return mesh_audit.nonadjacent_pairs(tree.overlap(tree),tri,rep)
    if 'baseline_overlap_pairs' not in ref:ref['baseline_overlap_pairs']=full(base)
    baseline=ref['baseline_overlap_pairs']
    def compact(ids):
        selected=tri[ids];vertices,local=np.unique(selected.ravel(),return_inverse=True)
        return vertices,local.reshape(-1,3).tolist()
    def tree(a,vertices,polys):
        return BVHTree.FromPolygons([Vector(v) for v in a[vertices]],polys,all_triangles=True,epsilon=0.)
    memo=ref.setdefault('recent_overlap_full' if force_full else 'recent_overlap_queries',[])
    def query(a):
        a=np.asarray(a)
        for old,pairs,ignored in memo:
            if np.array_equal(old,a):
                ref['last_rigid_overlap_candidates']=ignored
                return set(pairs)
        if force_full:pairs=full(a)-baseline
        else:
            active=np.any(np.any(a!=base,axis=1)[tri],axis=1)
            count=int(active.sum())
            if not count:pairs=set()
            elif count>len(tri)*.28 or len(tri)<256:pairs=full(a)-baseline
            else:
                plan=ref.get('overlap_local_plan')
                if plan is None or np.any(active&~plan[0]):
                    mask=active.copy()
                    if plan is not None and np.count_nonzero(active|plan[0])<=len(tri)*.28:mask|=plan[0]
                    local_ids=np.flatnonzero(mask);static_ids=np.flatnonzero(~mask)
                    lv,lp=compact(local_ids);sv,sp=compact(static_ids)
                    plan=(mask,local_ids,static_ids,lv,lp,tree(base,sv,sp));ref['overlap_local_plan']=plan
                _,local_ids,static_ids,lv,lp,static_tree=plan
                moving=tree(a,lv,lp)
                one=moving.overlap(moving);two=moving.overlap(static_tree)
                if len(one)+len(two)>mesh_audit.MAX_PAIRS:raise ValueError('겹침 후보가 너무 많습니다.')
                one=np.asarray(one,np.intp).reshape(-1,2);two=np.asarray(two,np.intp).reshape(-1,2)
                combined=np.concatenate([local_ids[one],np.column_stack([local_ids[two[:,0]],static_ids[two[:,1]]])])
                pairs=mesh_audit.nonadjacent_pairs(combined,tri,rep)-baseline
        pairs,ignored=mesh_audit.exclude_exact_translations(base,a,tri,pairs)
        ref['last_rigid_overlap_candidates']=ignored
        memo.insert(0,(a.copy(),frozenset(pairs),ignored));del memo[2:]
        return pairs
    return query

def eye_proxy_points(c,pid,result):
    p=c['d']['parts'][pid];o=c['parts'][pid]
    if p.get('mode') not in {'EYE','EYE_SCALE'} or p.get('socket') or p.get('fit')!='MULTI':raise ValueError('독립 다점 안구 소켓만 지원')
    if any(m.show_viewport or m.show_render for m in o.modifiers) or o.data.shape_keys:raise ValueError('안구 원본의 모디파이어/Shape Key를 확정하세요.')
    return eye.transform_points(basis(o),socket_pose(c,result,p) @ np.asarray(p['offset'],float))


def eye_surface_query(c,pid,points):
    center,radius,res=eye.sphere_proxy(points)
    if res>.12:raise ValueError('안구 중심 근사 불안정')
    faces=[tuple(p.vertices) for p in c['parts'][pid].data.polygons]
    tree=BVHTree.FromPolygons([Vector(v) for v in points],faces,all_triangles=False,epsilon=0.)
    def radius_for(directions):
        out=[]
        for direction in directions:
            loc,normal,index,distance=tree.ray_cast(Vector(center),Vector(direction),radius*1.65)
            if index is None or not radius*.45<=distance<=radius*1.55:raise ValueError('안구 표면 방사 교차 실패: 구형 근사 모드 또는 눈꺼풀 선택 확인')
            # Reject a second distinct surface (inner shell / double wall).
            step=radius*1e-4
            loc2,normal2,index2,distance2=tree.ray_cast(loc+Vector(direction)*step,Vector(direction),max(radius*1.65-distance-step,step))
            if index2 is not None and distance2>step:raise ValueError('안구 방사 교차가 여러 개: 단일 표면 필요')
            out.append(float(distance))
        return np.asarray(out,float)
    return radius_for

def correct_eye_rims(c,result):
    d=c['d'];a=c['base'];notes=[];c['rim_metrics']={}
    if not any(p.get('lid_rim') for p in d['parts'].values()) or np.array_equal(a,result):return result,notes
    if d.get('physical_volume',False):return result,['안구 간격 보정 생략: 체적 보존 모드']
    locked=np.zeros(len(a),bool)
    for p in d['parts'].values():
        if p.get('mode') not in {'SURFACE','CURVE_FIT'}:locked[np.asarray(p.get('indices',[]),int)]=True
    for k,v in d['controls'].items():
        if v.get('weight_source')!='AUTO':locked|=c['weights'][k]>1e-8
    weight_seams(c);ref=c['geometry_ref']
    if 'distortion_reference' not in ref:ref['distortion_reference']=adaptive_engine.distortion_reference(a,c['edges'],c['triangles'])
    try:query=overlap_query(c)
    except ValueError as exc:return result,['안구 간격 보정 생략: '+str(exc)]
    for pid,p in d['parts'].items():
        ids=p.get('lid_rim')
        if not ids:continue
        try:
            rest_eye=eye_proxy_points(c,pid,a);current_eye=eye_proxy_points(c,pid,result)
            contacts=query(result)
            def valid(x):return np.isfinite(x).all() and not any(adaptive_engine.distortion_counts(x,ref['distortion_reference'])) and query(x)<=contacts
            rest_surface=eye_surface_query(c,pid,rest_eye) if p.get('lid_surface',False) else None
            current_surface=eye_surface_query(c,pid,current_eye) if p.get('lid_surface',False) else None
            local_locked=locked.copy()
            for other,node in d['parts'].items():
                if other!=pid and node.get('lid_rim'):local_locked[np.asarray(node['lid_rim'],int)]=True
            result,used,before,after=eye.correct_rim(a,result,rest_eye,current_eye,ids,c['smooth_graph'],c['protect'],local_locked,c['seam_batches'],valid,rest_surface,current_surface)
            c['rim_metrics'][pid]=(used,before,after)
            notes.append(f"안구 {'표면' if p.get('lid_surface',False) else '구형 근사'} 간격 {p['label']}: {before*1000:.3f}→{after*1000:.3f} mm"+(' / 기존 유지' if not used else ''))
        except ValueError as exc:notes.append('안구 간격 보정 생략: '+str(exc))
    return result,notes

def final_constraints(c,currents,result):
    d=c['d'];ref=c['geometry_ref'];a=c['base'];c['final_status']='';c['collision_target_rms']=0.
    if not (d.get('physical_volume',False) or d.get('collision_repair',False)):return result
    if np.array_equal(a,result):return result
    weight_seams(c);tri=np.asarray(c['triangles'],dtype=np.intp).reshape(-1,3)
    if 'distortion_reference' not in ref:ref['distortion_reference']=adaptive_engine.distortion_reference(a,c['edges'],tri)
    reference=ref['distortion_reference']
    def valid(x):return np.isfinite(x).all() and (not d.get('strain_guard',False) or not any(adaptive_engine.distortion_counts(x,reference)))
    notes=[];components=[]
    if d.get('physical_volume',False):
        intentional=False
        for k,v in d['controls'].items():
            if not v.get('enabled',True) or v.get('strength',1.)==0:continue
            r=np.asarray(v['rest']);m=currents[k]
            if np.allclose(r,m,rtol=0,atol=1e-8):continue
            dr=float(np.linalg.det(r[:3,:3]));dm=float(np.linalg.det(m[:3,:3]))
            if v['kind'] in {'VOLUME','SCALE'} or not np.isfinite([dr,dm]).all() or abs(dr)<1e-12 or abs(dm/dr-1.)>1e-5:intentional=True;break
        if intentional:notes.append('의도적 볼륨·크기 변형: 체적 보정 생략')
        else:
            if 'closed_shells' not in ref:
                reps=mesh_audit.representatives(len(a),c['seam_groups'])
                ref['closed_shells']=final_solver.closed_components(a,tri,reps)
            components=ref['closed_shells']
            if not components:notes.append('닫힌 방향 일관 메시 없음: 체적 보정 생략')
            else:result,_=final_solver.preserve_volume(a,result,components,c['protect'],c['seam_batches'],valid)
    if d.get('collision_repair',False):
        try:
            query=overlap_query(c);pairs=query(result)
            if pairs:
                solver=final_solver.resolve_collisions_regional if d.get('structure_scale',False) or d.get('face_polish',False) else final_solver.resolve_collisions
                desired=result.copy();result,left,factor=solver(a,result,tri,pairs,query,c['smooth_graph'],c['protect'],c['seam_batches'],valid)
                c['collision_target_rms']=float(np.sqrt(np.mean(np.sum((result-desired)**2,axis=1))))
                notes.append(f'신규 겹침 {len(pairs)}→{left} / 전체 배율 {factor:.0%}')
                if left:notes.append('미해결: 변형량을 줄이세요')
            else:notes.append('신규 비인접 겹침 없음')
        except ValueError as exc:
            # A topology change or pair cap must not freeze the live preview.
            notes.append('교차 복구 생략 (검사 실패): '+str(exc))
    if components:
        error=max(abs(final_solver.volume_value(result,t,o)-v)/abs(v) for t,_,o,v in components)
        notes.append(f'닫힌 셸 {len(components)}개 / 최대 체적 오차 {error:.2%}'+(' (미해결)' if error>.002 else ''))
    c['final_status']=' | '.join(notes)
    return result

def evaluate(b,context,force=False,mirror=True):
    global BUSY
    if BUSY: return None
    if b.mode not in {'OBJECT'}: return None
    BUSY=True
    try:
        c=get_cache(b); d=c['d']; h=c['handles']
        if mirror: sync_mirror_controls(b,c,context)
        currents={cid:arr(local_matrix(o,b)) for cid,o in h.items()}
        signature=(tuple((cid,tuple(np.round(m.ravel(),8))) for cid,m in sorted(currents.items())),shape_signature(b) if d.get('follow_shape_keys',True) else ())
        if not force and c['last']==signature: return c['result']
        c.pop('primary_strain',None)
        result=deform_geometry(c,currents)
        raw_result=result
        main_factor,main_local=c.get('primary_strain',(1.,False))
        c['strain_factor']=main_factor;c['strain_local']=main_local;c['residual_strain_factor']=1.
        if d.get('morph_engine')=='ADAPTIVE' and d.get('strain_guard',False) and not np.array_equal(result,c['base']):
            field=c.get('adaptive_field')
            if field is None or not np.array_equal(result,field[1]):
                result,factor,local=guard_distortion(c,result)
                c['strain_factor']=min(main_factor,factor)
                c['residual_strain_factor']=factor;c['strain_local']=main_local or local
        result=final_constraints(c,currents,result)
        if d.get('free_layers'):
            result=free_stack(b,c,result,strict=force)
        c['polish_status']='';c['polish_metrics']=None
        if d.get('face_polish',False) and not d.get('physical_volume',False) and not np.array_equal(result,c['base']):
            masks=shape_quality.influence(d['controls'],currents,c['weights'],c['base'])
            if masks is not None:
                ref=c['geometry_ref']
                if 'distortion_reference' not in ref:ref['distortion_reference']=adaptive_engine.distortion_reference(c['base'],c['edges'],c['triangles'])
                try:
                    query=overlap_query(c);contacts=query(result)
                    candidate,used,before,after=shape_quality.polish(c['base'],result,ref['distortion_reference'],c['smooth_graph'],*masks,c['protect'],c['seam_batches'],lambda x:query(x)<=contacts)
                    result=candidate;c['polish_metrics']=(used,before,after)
                    c['polish_status']='얼굴 경계 보정 적용' if used else '얼굴 경계: 기존 결과 유지'
                except ValueError as exc:c['polish_status']='경계 보정 생략: '+str(exc)
        if c['polish_status']:c['final_status']=(c.get('final_status','')+' | '+c['polish_status']).strip(' |')
        if active_shapes(b):c['rim_metrics']={}
        else:
            result,rim_notes=correct_eye_rims(c,result)
            if rim_notes:c['final_status']=' | '.join(filter(None,[c.get('final_status',''),*rim_notes]))
        if d.get('reject_extreme',True) and not np.array_equal(result,c['base']):
            q=face.severe_quality_cached(c['base'],result,c['quality_reference'])
            if sum(q.values()): raise ValueError(f"극단적 변형 차단: 단축 {q['short']} / 신장 {q['long']} / 붕괴 {q['collapsed']}. 조작량을 줄이거나 정밀 설정에서 제한을 해제하세요.")
        if force and d.get('free_layers') and not d.get('free_hidden') and any(r['on'] for r in d['free_layers']):
            if overlap_query(c,True)(np.asarray(result,np.float32).astype(float)):
                raise ValueError('최종 표면에 겹침이 있습니다.')
        visible=visible_shapes(b,result) if d.get('follow_shape_keys',True) else result
        plans=part_transforms(c,visible)
        curve_plans=curve_transforms(b,c,visible)
        offsets=detail_follow_positions(b,c,currents,raw_result)
        if (d.get('free_layers') or d.get('structure_scale',False) or d.get('face_polish',False) or any(p.get('lid_rim') for p in d['parts'].values())) and offsets and c.get('adaptive') and c.get('adaptive_field'):
            primary=c['adaptive_field'][1]; corrected=primary+(result-raw_result)
            bindings=c['adaptive']['bindings']
            offsets={i:adaptive_engine.follow(c['base'],corrected,bindings[i]) if i in bindings else v for i,v in offsets.items()}
            if d.get('surface_frame',False):
                c['display_frames']={i:final_solver.surface_rotation(c['base'],corrected,binding) for i,binding in bindings.items()}
        elif c.get('residual_strain_factor',1.)<1.:
            offsets={i:v*c['residual_strain_factor'] for i,v in offsets.items()}
        k=setup_key(b); k.data.foreach_set('co',np.asarray(result,dtype=np.float32).ravel()); b.data.update()
        for obj,matrix in plans: set_local(obj,b,matrix)
        for obj,coords in curve_plans: write_curve_key(obj,coords)
        apply_detail_follow(b,c,offsets)
        c['result']=result; c['visible']=visible; c['last']=signature
        try: update_socket_guide(b,c,visible,context.scene.ck.socket_id)
        except Exception as exc: print('[Character Kit] Socket guide update:',exc)
        c['locals']={cid:arr(control_basis(o)) for cid,o in h.items()}
        return result
    finally: BUSY=False

def sync_weights(b,source):
    c=get_cache(b); d=c['d']; v=d['controls'][source]; pair=v.get('pair')
    if not pair: raise ValueError('대칭 쌍이 없습니다.')
    target=d['controls'][pair]['group']; m=mirror_mapping(b,c,d)
    result=core.mirrored_weights(weight_array(b,v['group']),m,weight_array(b,target))
    write_weights(b,target,result);d['controls'][pair]['weight_source']='MANUAL';put(b,d)
    return int(np.sum(m>=0)),len(m)

def restore_paint_settings(b,old):
    for k,v in old['mesh'].items(): setattr(b.data,k,v)
    for vg in b.vertex_groups:
        if vg.name in old.get('locks',{}): vg.lock_weight=old['locks'][vg.name]
    old['scene'].tool_settings.use_auto_normalize=old['normalize']

def finish_paint(context):
    global PAINT
    if not PAINT: return
    b,source,mirror,old=PAINT
    try: missing=not b or b.name not in bpy.data.objects
    except ReferenceError:missing=True
    if missing:
        PAINT=None; return
    if b.mode!='OBJECT':
        if context.object!=b: raise ValueError('브러시 편집 중인 마스터를 활성화한 후 종료하세요.')
        bpy.ops.object.mode_set(mode='OBJECT')
    try:restore_paint_settings(b,old)
    finally:
        PAINT=None;invalidate(b)
    if source:
        d=meta(b); info=d['controls'].get(source,{})
        if info.get('volume_side'):
            w=volume.restrict_weights(basis(b),weight_array(b,info['group']),d['plane'],info['volume_side'],info.get('volume_feather',0)); write_weights(b,info['group'],w)
    if mirror and source and meta(b)['controls'].get(source,{}).get('pair'): sync_weights(b,source)
    if source:
        d=meta(b)
        if source in d['controls']:
            d['controls'][source]['weight_source']='MANUAL'
            pair=d['controls'][source].get('pair')
            if mirror and pair in d['controls']:d['controls'][pair]['weight_source']='MANUAL'
            put(b,d)
    evaluate(b,context,True,False)

def poll_signature(b,c,ctx):
    handles=c['handles'] if c is not None else objects_for(b,CID)
    return (tuple((i,tuple(v for row in o.matrix_basis for v in row)) for i,o in sorted(handles.items())),shape_signature(b),ctx.scene.ck.mirror_move)

def timer():
    if FREE_DRAG:return .1
    global LAST_ERROR, PAINT
    key=None; snap=None
    try:
        ctx=bpy.context
        if not getattr(ctx,'scene',None) or not hasattr(ctx.scene,'ck'): return .2
        if PAINT:
            try:
                if PAINT[0].mode=='OBJECT': finish_paint(ctx)
            except ReferenceError: PAINT=None
        b=body_for(ctx)
        if b:
            key=b.as_pointer(); old=MODES.get(key); MODES[key]=b.mode
            if old is not None and old!=b.mode: invalidate(b)
            c=CACHE.get(key)
            if c and (len(b.data.vertices)!=len(c['base']) or len(coll_for(b).objects)<1+len(c['handles'])+len(c['parts'])): invalidate(b)
        # Linked display follows viewport selection even when live morphing
        # is paused. Avoid scanning controls on every unchanged timer tick.
        st=ctx.scene.ck
        if b and getattr(st,'detail_display','ALL')=='LINKED' and b.mode=='OBJECT' and not PAINT and st.wizard_index<0 and not st.edit_owner:
            ob=getattr(ctx,'object',None)
            token=str(ob.get(CID,'')) if ob and ob.get(OWNER)==b.get(OWNER) else ''
            if st.detail_active_seen!=token:
                st.detail_active_seen=token;apply_visibility(ctx,b)
        if not b or getattr(ctx.scene.ck,'edit_owner',None) or not ctx.scene.ck.live or b.mode!='OBJECT' or PAINT or ctx.scene.ck.wizard_index>=0 or b.data.is_editmode:return .2
        c=CACHE.get(key); snap=poll_signature(b,c,ctx)
        if FAILED_POLLS.get(key)==snap:return .25
        if c is not None and c.get('poll_snapshot')==snap and c.get('last') is not None:return {'ECO':.18,'NORMAL':.10,'FAST':.05}.get(getattr(ctx.scene.ck,'live_rate','NORMAL'),.10)
        started=time.perf_counter()
        evaluate(b,ctx); LAST_ERROR='';FAILED_POLLS.pop(key,None)
        elapsed=time.perf_counter()-started
        c=CACHE.get(key)
        if c is not None:
            c['poll_snapshot']=poll_signature(b,c,ctx);c['last_eval_ms']=elapsed*1000
        period={'ECO':.125,'NORMAL':1/15,'FAST':1/30}.get(getattr(ctx.scene.ck,'live_rate','NORMAL'),1/15)
        # Timers run on the main thread. Bound CPU duty and maximum update rate.
        return max(.015,period-elapsed,min(.20,elapsed*.45))
    except Exception as exc:
        msg=str(exc)
        if LAST_ERROR!=msg: print('[Character Kit]',msg)
        LAST_ERROR=msg
        if key is not None and snap is not None:FAILED_POLLS[key]=snap
        return .25
    return .12

@persistent
def clear_cache(*args):
    global PAINT,LAST_ERROR
    if PAINT:
        try: restore_paint_settings(PAINT[0],PAINT[3])
        except (ReferenceError, RuntimeError, AttributeError): pass
    invalidate(); MODES.clear(); PAINT=None; LAST_ERROR=''


def root(context):
    path=context.scene.ck.library
    if not path:
        pref=context.preferences.addons.get(__package__)
        path=pref.preferences.library if pref else ''
    if not path: path=bpy.utils.extension_path_user(__package__, path='library', create=True)
    return Path(bpy.path.abspath(path)).expanduser().resolve()

class CK_Preferences(AddonPreferences):
    bl_idname=__package__
    library:StringProperty(name=_i18n.english('기본 라이브러리'),subtype='DIR_PATH',default='')
    def draw(self,context): self.layout.prop(self,'library')

def filter_update(self,ctx):
    self.control_page=1
    visibility_update(self,ctx)

def visibility_update(self,ctx):
    if not ctx or not getattr(ctx,'scene',None) or PAINT or self.wizard_index>=0:return
    try:
        b=body_for(ctx)
        if b:apply_visibility(ctx,b)
    except (RuntimeError,ValueError,ReferenceError,AttributeError) as exc:print('[Character Kit] Visibility:',exc)

def wizard_visibility_update(self,ctx):
    if not ctx or not getattr(ctx,'scene',None) or self.wizard_index<0:return
    try:
        b=self.wizard_owner
        if b and META in b:apply_visibility(ctx,b)
    except (RuntimeError,ValueError,ReferenceError,AttributeError) as exc:print('[Character Kit] Wizard visibility:',exc)

class CK_Settings(PropertyGroup):
    free_guides:BoolProperty(name=_i18n.english('영향선'),default=True)
    ui_free_more:BoolProperty(default=False)
    free_filter:StringProperty(name=_i18n.english('이름 검색'),options={'SKIP_SAVE'},update=lambda self,ctx:setattr(self,'free_page',0))
    free_page:IntProperty(default=0,min=0,options={'SKIP_SAVE'})
    free_mode:EnumProperty(name=_i18n.english('변형 방식'),items=_i18n.items([('MOVE','이동',''),('INFLATE','볼륨',''),('SCALE','크기',''),('TWIST','비틀기','')]))
    free_axis:EnumProperty(name=_i18n.english('회전축'),items=_i18n.items([(x,x,'') for x in 'XYZ']),default='Z')
    free_radius:FloatProperty(name=_i18n.english('반경 (% 대각선)'),min=.01,max=100,default=4,precision=3)
    free_hard:FloatProperty(name=_i18n.english('중심 강도 범위'),min=0,max=.95,default=.12)
    free_mirror:BoolProperty(name=_i18n.english('X 대칭'),default=False)
    free_label:StringProperty(name=_i18n.english('레이어 이름'),maxlen=64)
    body:PointerProperty(type=bpy.types.Object)
    wizard_profile:EnumProperty(name=_i18n.english('등록 범위'),items=_i18n.items([('ESSENTIAL','핵심 전체 (14단계)',''),('QUICK','빠른 전체 (25단계)',''),('QUICK_FACE','빠른 얼굴',''),('QUICK_BODY','빠른 몸체',''),('FACE','얼굴 상세',''),('BODY','몸체 상세',''),('FULL','전체 상세','')]),default='ESSENTIAL')
    wizard_head_only:BoolProperty(name=_i18n.english('머리만 있는 메시'),default=False)
    wizard_front:EnumProperty(name=_i18n.english('모델 앞 방향'),items=_i18n.items([('NEG','-Y',''),('POS','+Y','')]),default='NEG')
    wizard_bust_fraction:FloatProperty(name=_i18n.english('두상 영역 비율 (목·어깨 제외)'),min=.4,max=1.,default=1.,subtype='FACTOR')
    wizard_head_fraction:FloatProperty(name=_i18n.english('머리 높이 비율'),min=.1,max=.55,default=.20,subtype='FACTOR')
    wizard_index:IntProperty(default=-1,min=-1)
    wizard_marker:PointerProperty(type=bpy.types.Object)
    wizard_owner:PointerProperty(type=bpy.types.Object)
    wizard_saved_live:BoolProperty(default=True)
    wizard_auto_focus:BoolProperty(name=_i18n.english('부위 전환 시 자동 확대'),default=True)
    wizard_show_confirmed:BoolProperty(name=_i18n.english('확정점 계속 표시'),default=True,update=wizard_visibility_update)
    wizard_show_guide:BoolProperty(name=_i18n.english('부위별 예시 그림'),default=True)
    wizard_centerline:BoolProperty(name=_i18n.english('청록색 중심선'),default=True)
    wizard_manage:BoolProperty(name=_i18n.english('등록점 관리'),default=False)
    wizard_manage_page:IntProperty(name=_i18n.english('관리 페이지'),min=1,default=1)
    wizard_history:StringProperty(default='[]')
    wizard_initial:StringProperty(default='')
    edit_owner:PointerProperty(type=bpy.types.Object)
    edit_saved_live:BoolProperty(default=True)
    arm_support_enabled:BoolProperty(name=_i18n.english('팔 전체 연결 웨이트'),default=True)
    body_chain_enabled:BoolProperty(name=_i18n.english('목·하체 연결 웨이트'),default=True)
    adaptive_weights:BoolProperty(name=_i18n.english('자동 국소 웨이트'),default=True)
    ui_maintenance:BoolProperty(name=_i18n.english('마스터 편집·복구'),default=False)
    ui_quick_shape:BoolProperty(name=_i18n.english('수치 형태 조절'),default=False)
    ui_auto_detail:BoolProperty(name=_i18n.english('자동 세밀 피벗 생성'),default=False)
    detail_density:EnumProperty(name=_i18n.english('세밀화 수준'),items=_i18n.items([('LIGHT','가볍게 (최대 24개)',''),('NORMAL','균형 (최대 48개)',''),('HIGH','상세 (최대 80개)','')]),default='NORMAL')
    detail_scope:EnumProperty(name=_i18n.english('생성 범위'),items=_i18n.items([('ALL','전체',''),('FACE','얼굴',''),('CONTOUR','얼굴 윤곽·볼·턱선',''),('JAW_DETAIL','턱선·하악부 집중',''),('CHEEK_DETAIL','볼살·광대·관자놀이 집중',''),('EYES','눈 주변 집중',''),('TORSO','몸통 집중',''),('LIMBS','팔다리 집중',''),('BODY','몸체','')]),default='ALL')
    detail_support:FloatProperty(name=_i18n.english('중심 연동 보강'),min=0,max=.65,default=.45,subtype='FACTOR')
    detail_report:StringProperty(default='')
    detail_report_owner:StringProperty(default='')
    ui_pivot:BoolProperty(name=_i18n.english('추가 피벗·웨이트'),default=False)
    weights_include_legacy:BoolProperty(name=_i18n.english('이전 버전의 미분류 웨이트 포함'),default=False)
    weights_use_direct:BoolProperty(name=_i18n.english('활성 조작점 정밀 혼합 적용'),default=True)
    wizard_snap:BoolProperty(name=_i18n.english('표면에 맞추기'),default=True)
    advanced:BoolProperty(name=_i18n.english('고급 설정'),default=False)
    ui_display:BoolProperty(name=_i18n.english('표시·검색'),default=False)
    ui_surface:BoolProperty(name=_i18n.english('표면 스무딩'),default=False)
    ui_shape:BoolProperty(name=_i18n.english('쉐이프키 제작'),default=False)
    ui_registration:BoolProperty(name=_i18n.english('등록 추천 설정'),default=False)
    ui_library:BoolProperty(name=_i18n.english('라이브러리 경로·프리셋'),default=False)
    control_filter:EnumProperty(name=_i18n.english('표시 부위'),items=_i18n.items([('ALL','전체',''),('FACE','얼굴 윤곽',''),('EYES','눈/눈썹',''),('NOSE','코',''),('MOUTH','입',''),('TORSO','몸통',''),('LIMBS','팔/다리',''),('OTHER','기타','')]),default='ALL',update=filter_update)
    control_search:StringProperty(name=_i18n.english('조작점 검색'),update=filter_update)
    detail_display:EnumProperty(name=_i18n.english('세밀점 표시'),items=_i18n.items([('ALL','전체 표시',''),('PRIMARY','기본점만',''),('LINKED','관련 세밀점','')]),default='ALL',update=filter_update)
    detail_active_seen:StringProperty(default='')
    control_page:IntProperty(name=_i18n.english('페이지'),min=1,default=1)
    show_labels:BoolProperty(name=_i18n.english('조작점 이름 표시'),default=False,update=visibility_update)
    show_only_selected:BoolProperty(name=_i18n.english('선택 조작점만 표시'),default=False,update=visibility_update)
    handle_size:FloatProperty(name=_i18n.english('조작점 크기'),min=.25,max=3,default=1.,update=visibility_update)
    volume_region:EnumProperty(name=_i18n.english('볼륨 부위'),items=_i18n.items([(r[0],r[1],'') for r in volume.REGIONS]),default='CHEST_VOLUME')
    volume_side:EnumProperty(name=_i18n.english('등록할 방향 (로컬 X)'),items=_i18n.items([('POS','+X',''),('NEG','-X',''),('CENTER','전체/중앙','')]),default='POS')
    volume_pair:BoolProperty(name=_i18n.english('반대편 조작점 자동 등록'),default=True)
    volume_independent:BoolProperty(name=_i18n.english('등록 후 좌우 독립 조절'),default=True)
    volume_feather:FloatProperty(name=_i18n.english('선택 경계 감쇠 (% 대각선)'),min=0,max=10,default=1.5,precision=2)
    volume_midline:FloatProperty(name=_i18n.english('중앙선 감쇠 (% 대각선)'),min=0,max=10,default=1.,precision=2)
    volume_pivot_y:FloatProperty(name=_i18n.english('피벗 깊이 (로컬 Y, % 대각선)'),min=-15,max=15,default=0,precision=2)
    volume_pivot_z:FloatProperty(name=_i18n.english('피벗 높이 (로컬 Z, % 대각선)'),min=-15,max=15,default=0,precision=2)
    volume_pivot_x:FloatProperty(name=_i18n.english('피벗 너비 (로컬 X, % 대각선)'),min=-15,max=15,default=0,precision=2)
    library:StringProperty(name=_i18n.english('라이브러리 경로'),subtype='DIR_PATH')
    kit_name:StringProperty(name=_i18n.english('저장 이름'),default='MyCharacter')
    region:EnumProperty(name=_i18n.english('신체 부위'),items=_i18n.items(REGIONS),default='CHIN')
    custom_name:StringProperty(name=_i18n.english('이름'),default='Control')
    guided:BoolProperty(name=_i18n.english('등록 후 다음 부위'),default=True)
    radius:FloatProperty(name=_i18n.english('영향 반경 (전체 대각선 %)'),min=.1,max=100,default=5,precision=2)
    hardness:FloatProperty(name=_i18n.english('중심 강도 범위'),min=0,max=.95,default=.15,subtype='FACTOR')
    make_pair:BoolProperty(name=_i18n.english('대칭 쌍 등록'),default=True)
    mirror_move:BoolProperty(name=_i18n.english('대칭 이동'),default=True)
    mirror_paint:BoolProperty(name=_i18n.english('대칭 페인트 (X 실시간 / 종료 동기화)'),default=True)
    hide_source:BoolProperty(name=_i18n.english('복제 후 원본 숨기기'),default=True)
    live:BoolProperty(name=_i18n.english('실시간 미리보기'),default=True)
    live_rate:EnumProperty(name=_i18n.english('실시간 계산 제한'),items=_i18n.items([('ECO','절전 (최대 8회/초)',''),('NORMAL','균형 (최대 15회/초)',''),('FAST','빠르게 (최대 30회/초)','')]),default='NORMAL')
    ui_performance:BoolProperty(name=_i18n.english('성능·메모리'),default=False)
    control_group:StringProperty(name=_i18n.english('조작 그룹'))
    kind:EnumProperty(name=_i18n.english('유형'),items=_i18n.items(KINDS),default='SURFACE')
    enabled:BoolProperty(name=_i18n.english('변형 활성'),default=True)
    strength:FloatProperty(name=_i18n.english('변형 강도'),min=0,max=1,default=1,subtype='FACTOR')
    smooth_mode:EnumProperty(name=_i18n.english('형태 보정 방식'),items=_i18n.items([('LOCAL','국소 스무딩','변형량만 반복 보정, 원본 디테일 보존'),('LEGACY','기존 정밀 보정','이전 버전 호환')]),default='LOCAL')
    preview_subdiv:IntProperty(name=_i18n.english('미리보기 세분화'),min=0,max=2,default=1)
    smooth:FloatProperty(name=_i18n.english('스무딩 강도'),min=0,max=1,default=.65,subtype='FACTOR')
    iterations:IntProperty(name=_i18n.english('보정 반복'),min=0,max=12,default=6)
    plane:FloatProperty(name=_i18n.english('대칭 평면 X'),default=0,precision=4)
    mirror_tol:FloatProperty(name=_i18n.english('대칭 허용 오차 (% 대각선)'),min=.0001,max=5,default=.1,precision=4)
    part_source:PointerProperty(name=_i18n.english('파츠 오브젝트'),type=bpy.types.Object)
    part_name:StringProperty(name=_i18n.english('파츠 이름'),default='Eye')
    part_mode:EnumProperty(name=_i18n.english('파츠 연동'),items=_i18n.items([('RIGID','위치·회전 유지',''),('SCALE','위치·회전·균일 크기',''),('SURFACE','표면 변형 (실험)',''),('EYE','안구: 시선 유지 / 위치 연동',''),('EYE_SCALE','안구: 시선 유지 / 균일 크기 연동','')]),default='RIGID')
    part_id:StringProperty(name=_i18n.english('파츠 ID'))
    section:EnumProperty(name=_i18n.english('작업 모드'),items=_i18n.items([('SETUP','등록',''),('MORPH','변형',''),('PARTS','파츠',''),('LIB','보관/출력','')]),default='SETUP')
    status:StringProperty(name=_i18n.english('상태'),default='')
    blend_mode:EnumProperty(name=_i18n.english('조작점 겹침 방식'),items=_i18n.items([('BALANCED','균형 (기존)','모든 겹치는 웨이트를 정규화'),('DIRECT','정밀 (활성 조작점)','움직이지 않은 조작점은 영향력 합산에서 제외하고 연속 전환')]),default='DIRECT')
    quality_guard:BoolProperty(name=_i18n.english('엣지 왜곡 증가 방지 (보정 선택)'),default=True)
    reject_extreme:BoolProperty(name=_i18n.english('극단적인 엣지/면 변형 차단'),default=True)
    socket_name:StringProperty(name=_i18n.english('새 소켓 이름'),default='Eye Center')
    socket_id:StringProperty(name=_i18n.english('선택 소켓'))
    socket_parent_id:StringProperty(name=_i18n.english('부모 후보'))
    socket_child:BoolProperty(name=_i18n.english('선택 소켓의 하위로 생성'),default=False)
    socket_mode:EnumProperty(name=_i18n.english('소켓 변형'),items=_i18n.items([('RIGID','위치/회전',''),('SCALE','위치/회전/균일 크기',''),('EYE','위치만 / 시선 유지',''),('EYE_SCALE','위치/균일 크기 / 시선 유지',''),('FOLLOW','부모만 추종','')]),default='EYE')
    curve_gap:FloatProperty(name=_i18n.english('표면 간격 (% 대각선)'),min=0,max=2,default=.04,precision=3)
    curve_range:FloatProperty(name=_i18n.english('최대 투영 거리 (% 대각선)'),min=.01,max=20,default=2,precision=2)
    curve_strength:FloatProperty(name=_i18n.english('표면 밀착 강도'),min=0,max=1,default=1,subtype='FACTOR')
    curve_depth:BoolProperty(name=_i18n.english('기존 두께 보존'),default=True)
    shape_name:StringProperty(name=_i18n.english('쉐이프키 이름'),default='MyExpression')
    shape_delta:BoolProperty(name=_i18n.english('기준 스냅샷 대비 차이만 저장'),default=False)
    shape_reset:BoolProperty(name=_i18n.english('전체 형태 저장 후 조작점 초기화'),default=True)
    follow_shape_keys:BoolProperty(name=_i18n.english('표준 Shape Key에도 파츠 연동'),default=True)
    patch_feather:FloatProperty(name=_i18n.english('선택 영역 경계 감쇠 (% 대각선)'),min=0,max=5,default=.2,precision=3)

class SafeOp:
    wizard_safe = False
    edit_safe = False
    def run(self,context): raise NotImplementedError
    def execute(self,context):
        try:
            if context.scene.ck.wizard_index>=0 and not self.wizard_safe:raise ValueError('등록 마법사를 종료한 후 실행하세요.')
            if getattr(context.scene.ck,'edit_owner',None) and not self.edit_safe:raise ValueError('마스터 편집을 완료하거나 일반 메시로 분리하세요.')
            self.run(context); context.scene.ck.status='완료: '+self.bl_label; return {'FINISHED'}
        except Exception as e:
            context.scene.ck.status='오류: '+str(e); self.report({'ERROR'},_i18n.display(str(e))); traceback.print_exc(); return {'CANCELLED'}

class CK_OT_register_model(SafeOp,Operator):
    bl_idname='ck.register_model'; bl_label=_i18n.english('선택 모델 복제 및 등록'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        if ctx.scene.ck.wizard_index>=0:raise ValueError('등록 마법사를 종료한 후 새 모델을 등록하세요.')
        source=ctx.object
        if not source or source.type!='MESH' or source.mode!='OBJECT': raise ValueError('Object Mode에서 메시를 선택하세요.')
        if META in source: raise ValueError('이미 등록된 모델입니다.')
        if not len(source.data.vertices): raise ValueError('빈 메시입니다.')
        if source.vertex_groups.get(MASK): raise ValueError('예약 그룹 CK_PROTECT 이름 충돌. 원본 그룹 이름을 바꾸세요.')
        if source.library or source.data.library: raise ValueError('링크된 모델은 먼저 로컬 복사본을 만드세요.')
        keys=source.data.shape_keys
        if keys and (not keys.use_relative or keys.key_blocks.get(KEY) or keys.key_blocks.get(REF_KEY)): raise ValueError('Absolute Shape Key 또는 예약 이름 CK_PREVIEW 충돌.')
        previous=ctx.scene.ck.body; original_hidden=source.hide_get(); c=None; b=None
        previous_ui={k:getattr(ctx.scene.ck,k) for k in ('section','control_filter','control_search','control_page','show_only_selected','control_group','part_id','socket_id','socket_parent_id')}
        try:
            owner=uid(); c=bpy.data.collections.new('CK_'+source.name); ctx.scene.collection.children.link(c); c[KIT]=owner
            b=source.copy(); b.data=source.data.copy(); c.objects.link(b); b.name='CK_'+source.name
            b.parent=None; b.matrix_world=source.matrix_world.copy(); b.animation_data_clear()
            # Do not let copied constraints or armature pose alter registration geometry.
            for constraint in list(b.constraints): b.constraints.remove(constraint)
            # Existing shape keys stay; neutralize them on the independent clone.
            if b.data.shape_keys:
                if source.data.shape_keys==b.data.shape_keys: raise ValueError('Shape Key 복제가 독립적이지 않습니다.')
                b.data.shape_keys.animation_data_clear()
                for k in b.data.shape_keys.key_blocks: k.value=0
            b[OWNER]=owner; s=ctx.scene.ck
            d={'schema':core.SCHEMA,'template':uid(),'label':source.name,'topology':topo(b),'basis_hash':base_hash(basis(b)),
               'controls':{},'parts':{},'sockets':{},'plane':s.plane,'mirror_tol':s.mirror_tol/100,'smooth':s.smooth,'smooth_mode':s.smooth_mode,'iterations':s.iterations,'blend_mode':s.blend_mode,'quality_guard':s.quality_guard,'reject_extreme':s.reject_extreme,'follow_shape_keys':s.follow_shape_keys}
            put(b,d); setup_key(b); s.body=b; activate(ctx,b); s.section='SETUP';s.control_filter='ALL';s.control_search='';s.control_page=1;s.show_only_selected=False;s.control_group='';s.part_id='';s.socket_id='';s.socket_parent_id=''
            if s.hide_source: source.hide_set(True)
            if any(m.type=='ARMATURE' for m in b.modifiers): self.report({'WARNING'},_i18n.display('원본 Armature modifier 유지됨. 중립 포즈에서 등록하세요. 본 재보정은 미구현.'))
        except Exception:
            if b is not None:
                invalidate(b); data=b.data; bpy.data.objects.remove(b,do_unlink=True)
                if data.users==0:bpy.data.meshes.remove(data)
            if c is not None:bpy.data.collections.remove(c,do_unlink=True)
            ctx.scene.ck.body=previous
            for k,v in previous_ui.items():setattr(ctx.scene.ck,k,v)
            source.hide_set(original_hidden)
            if not original_hidden:activate(ctx,source)
            raise

def kind_locks(h,kind):
    h.lock_location=(kind=='ROTATION',)*3
    h.lock_rotation=(kind not in {'ROTATION','FREE'},)*3
    h.lock_scale=(kind not in {'VOLUME','SCALE','FREE'},)*3

def new_control(b,d,label,point,weights,side='',kind='SURFACE',pair_token=None,diag=None):
    cid=uid(); token=pair_token or cid; group='CK_'+core.safe_name(label)[:25]+'_'+token[:8]+side
    if len(group.encode('utf-8'))>60: group='CK_'+token+side
    g=write_weights(b,group,weights); group=g.name
    h=bpy.data.objects.new('CK • '+label+side,None); coll_for(b).objects.link(h)
    h[OWNER]=b[OWNER]; h[CID]=cid; h.empty_display_type='SPHERE'; h.empty_display_size=max((diag if diag is not None else float(np.linalg.norm(np.ptp(basis(b),axis=0))))*.005,.0001)
    h.show_in_front=True; h.show_name=False; h.color=(.3,.7,1,1); h.hide_render=True
    m=Matrix.Translation(Vector(point)); parent_local(h,b,b,m); kind_locks(h,kind)
    d['controls'][cid]={'label':label+side,'group':group,'rest':matlist(m),'parent':None,'pair':None,'kind':kind,'strength':1.,'enabled':True}
    return cid

def weight_seams(c):
    ref=c.get('geometry_ref',c)
    if 'seam_pairs' not in ref:
        ref['seam_pairs']=landmark_weights.seam_pairs(ref['base'],ref['faces'],ref['diag']*2e-6)
        extra=profile.boundary_pairs(ref['base'],ref['faces'])
        if len(extra):ref['seam_pairs']=np.vstack((ref['seam_pairs'],extra))
        ref['seam_groups']=landmark_weights.seam_groups(len(ref['base']),ref['seam_pairs'])
    if 'seam_batches' not in ref:ref['seam_batches']=landmark_weights.prepare_seam_batches(ref['seam_groups'])
    for key in ('seam_pairs','seam_groups','seam_batches'):c[key]=ref[key]
    return c['seam_groups']

def weight_graph(c,linked=False):
    ref=c.get('geometry_ref',c)
    if 'graph' not in ref:ref['graph']=core.adjacency(ref['base'],ref['edges'])
    c['graph']=ref['graph']
    if not linked:return c['graph']
    weight_seams(c)
    if 'seam_graph' not in ref:
        ref['seam_graph']=landmark_weights.link_graph([list(row) for row in ref['graph']],ref['seam_pairs'])
    c['seam_graph']=ref['seam_graph']
    return c['seam_graph']

def arm_profile(c,plane,side):
    key=(float(plane),int(side))
    cache=c.setdefault('arm_profiles',{})
    if key not in cache:
        profile=arm_support.detect(c['base'],plane,side)
        if profile is None:
            anchors={}
            for info in c.get('d',{}).get('controls',{}).values():
                region=region_of(info)
                if region not in arm_support.REGIONS:continue
                point=np.asarray(info['rest'],float)[:3,3]
                if side*(point[0]-plane)>0:anchors[region]=point
            profile=arm_support.from_landmarks(c['base'],plane,side,anchors)
        cache[key]=profile
    elif cache[key] is None:
        anchors={region_of(info):np.asarray(info['rest'],float)[:3,3] for info in c.get('d',{}).get('controls',{}).values() if region_of(info) in arm_support.REGIONS and side*(float(info['rest'][0][3])-plane)>0}
        if len(anchors)==4:cache[key]=arm_support.from_landmarks(c['base'],plane,side,anchors)
    return cache[key]

def body_chain_mask(c,region,point,plane):
    if region not in body_chain.REGIONS:return None
    profiles=c.setdefault('body_chain_profiles',{})
    if plane not in profiles:profiles[plane]=body_chain.detect(c['base'],plane)
    profile=profiles[plane]
    w=body_chain.weights(c['base'],profile,region,point)
    if w is not None and region!='NECK':
        side=int(np.sign(point[0]-plane))
        components=c.setdefault('body_chain_components',{})
        key=(float(plane),side)
        if key not in components:components[key]=body_chain.leg_component(c['base'],weight_graph(c,True),profile,side)
        allowed=components[key]
        if allowed is None:return None
        w*=allowed
        if np.count_nonzero(w>.95)<4:return None
    if w is not None:
        w=landmark_weights.synchronize_weights(w,weight_seams(c))
        if region!='NECK':
            side=np.sign(point[0]-plane)
            w[side*(c['base'][:,0]-plane)<=0]=0.
    return w


def arm_mask(c,region,point,radius_pct,plane):
    if region not in arm_support.REGIONS:return None
    dx=float(point[0])-plane
    if abs(dx)<1e-8:return None
    profile=arm_profile(c,plane,1 if dx>0 else -1)
    if profile is None:return None
    graph=weight_graph(c,True)
    groups=weight_seams(c)
    w=arm_support.weights(c['base'],graph,profile,region,point,c['diag']*radius_pct/100)
    if w is not None:
        w=landmark_weights.synchronize_weights(w,groups)
        w[profile['side']*(c['base'][:,0]-plane)<=0]=0
    return w

def local_weights(c,seeds,radius_pct,hardness,adaptive=True,side=0,plane=0.,feather=0.,face_scale=None):
    graph=weight_graph(c,adaptive)
    radius=c['diag']*radius_pct/100
    if adaptive:
        groups=weight_seams(c)
        radius=landmark_weights.support_radius(graph,seeds,radius)
    allowed=(side*(c['base'][:,0]-plane)>0) if side else None
    w=core.geodesic_weights(graph,seeds,radius,hardness,allowed)
    if adaptive:w=landmark_weights.synchronize_weights(w,groups)
    if side:
        if adaptive:feather=max(feather,(face_scale or c['diag'])*.004,radius*.40)
        w=landmark_weights.side_cap(c['base'],w,plane,side,feather)
    if not np.any(w>1/4096):raise ValueError('유효한 영향 정점이 없습니다. 점 위치 또는 반경을 조정하세요.')
    return w,radius

def register_point(ctx,b,point,seeds,explicit=False,geometry=None,defer=False):
    d=meta(b); s=ctx.scene.ck; c=geometry if geometry is not None else get_cache(b); a=c['base']
    point=np.asarray(point,dtype=float).copy()
    central=wizard.centered(s.region) or (s.region in volume.SPECS and not volume.SPECS[s.region][1])
    if central:
        point[0]=d['plane']
        if not explicit:
            # Pick a nearby central surface seed; preserve the exact center pivot even without a center vertex.
            distances=np.linalg.norm(a-point,axis=1); nearest=np.argsort(distances)[:min(12,len(a))]
            seeds=[int(nearest[np.argmin(distances[nearest]+2*np.abs(a[nearest,0]-d['plane']))])]
            opposite=mirror_mapping(b,c,d)[seeds[0]]
            if opposite>=0 and opposite!=seeds[0]: seeds.append(int(opposite))
    label=s.custom_name.strip() if s.region in {'CUSTOM','CUSTOM_VOLUME'} else next(v[1] for v in REGIONS if v[0]==s.region)
    if not label: raise ValueError('이름을 입력하세요.')
    dx=point[0]-d['plane']; spec=volume.SPECS.get(s.region); side=0; feather=0.
    mirrored=s.make_pair and not central and abs(dx)>c['diag']*.0001 and (not spec or spec[1])
    adaptive=bool(s.adaptive_weights and not explicit)
    anatomical_pair=bool(wizard.SPECS.get(s.region,(None,None,None,False))[3] or (spec and spec[1]))
    local_side=(1 if dx>0 else -1) if adaptive and not central and (mirrored or anatomical_pair) and abs(dx)>c['diag']*.0001 else 0
    local_feather=max(c['diag']*.004,c['diag']*s.radius/100*.40) if adaptive else max(c['diag']*.002,c['diag']*s.radius/100*.16)
    if explicit:
        w=np.zeros(len(a));w[seeds]=1
        actual_radius=c['diag']*s.radius/100
    else:
        if local_side:
            allowed=np.flatnonzero(local_side*(a[:,0]-d['plane'])>0)
            if not len(allowed):raise ValueError('선택한 쪽에 정점이 없습니다.')
            seeds=[int(allowed[np.argmin(np.linalg.norm(a[allowed]-point,axis=1))])]
        w,actual_radius=local_weights(c,seeds,s.radius,s.hardness,adaptive,local_side,d['plane'],local_feather)
    arm_w=arm_mask(c,s.region,point,s.radius,d['plane']) if adaptive and s.arm_support_enabled else None
    if arm_w is not None:w=arm_w
    chain_w=body_chain_mask(c,s.region,point,d['plane']) if adaptive and not s.wizard_head_only and getattr(s,'body_chain_enabled',True) else None
    if chain_w is not None:w=chain_w
    if adaptive and local_side:local_feather=max(local_feather,actual_radius*.40)
    if spec:
        if spec[1]:
            if abs(dx)<=c['diag']*.0001: raise ValueError('좌우 볼륨은 중앙선에서 떨어진 위치를 지정하세요.')
            side=1 if dx>0 else -1; feather=c['diag']*s.volume_midline/100
            w=volume.restrict_weights(a,w,d['plane'],side,feather)
        s.kind='VOLUME'
    mapping=mirror_mapping(b,c,d) if mirrored else None
    other=None;other_w=None
    if not np.any(w>1/4096):raise ValueError('영향 영역이 비어 있습니다.')
    if mirrored:
        other=np.asarray(point,float).copy();other[0]=2*d['plane']-other[0]
        coverage=float(w[mapping>=0].sum()/max(w.sum(),1e-30))
        opposite_arm=arm_mask(c,s.region,other,s.radius,d['plane']) if arm_w is not None else None
        opposite_chain=body_chain_mask(c,s.region,other,d['plane']) if chain_w is not None else None
        if opposite_chain is not None:
            other_w=opposite_chain
        elif opposite_arm is not None:
            other_w=opposite_arm
        elif coverage>=.98:
            other_w=core.mirrored_weights(w,mapping)
        elif adaptive:
            allowed=np.flatnonzero((-local_side)*(a[:,0]-d['plane'])>0)
            if not len(allowed):raise ValueError('반대쪽 정점이 없습니다. 한쪽 등록을 사용하세요.')
            seed=int(allowed[np.argmin(np.linalg.norm(a[allowed]-other,axis=1))])
            if np.linalg.norm(a[seed]-other)>max(actual_radius*1.5,c['diag']*.01):
                raise ValueError('반대쪽 표면을 찾지 못했습니다. 한쪽 등록을 사용하세요.')
            other_w,_=local_weights(c,[seed],s.radius,s.hardness,True,-local_side,d['plane'],local_feather)
        else:
            if coverage<.8:raise ValueError('대칭 웨이트 대응률이 80% 미만입니다. 한쪽 등록을 사용하세요.')
            other_w=core.mirrored_weights(w,mapping)
        if adaptive:other_w=landmark_weights.synchronize_weights(other_w,weight_seams(c))
        if side:other_w=volume.restrict_weights(a,other_w,d['plane'],-side,feather)
        if local_side and opposite_chain is None:other_w=landmark_weights.side_cap(a,other_w,d['plane'],-local_side,local_feather)
        if not np.any(other_w>1/4096):raise ValueError('반대쪽 영향 영역이 비어 있습니다.')
    token=uid() if mirrored else None
    prior_meta=b[META];prior_groups={g.name for g in b.vertex_groups};prior_objects=set(coll_for(b).objects)
    try:
        cid=new_control(b,d,label,point,w,('.L' if dx>0 else '.R') if mirrored else '',s.kind,token,c['diag'])
        record=dict(region=s.region,weight_radius_pct=float(s.radius),weight_hardness=float(s.hardness),weight_source='PATCH' if explicit else 'AUTO',weight_side=local_side,weight_feather=local_feather)
        d['controls'][cid].update(record)
        if s.region in arm_support.REGIONS:d['controls'][cid]['weight_method']='ARM_CHAIN' if arm_w is not None else 'LOCAL'
        if s.region in body_chain.REGIONS:d['controls'][cid]['weight_method']='BODY_CHAIN' if chain_w is not None else 'LOCAL'
        if spec:d['controls'][cid].update(volume_side=side,volume_feather=feather,volume_region=s.region)
        if mirrored:
            pair=new_control(b,d,label,other,other_w,'.R' if dx>0 else '.L',s.kind,token,c['diag'])
            d['controls'][pair].update(record,weight_side=-local_side)
            if s.region in arm_support.REGIONS:d['controls'][pair]['weight_method']='ARM_CHAIN' if opposite_arm is not None else 'LOCAL'
            if s.region in body_chain.REGIONS:d['controls'][pair]['weight_method']='BODY_CHAIN' if opposite_chain is not None else 'LOCAL'
            d['controls'][cid]['pair']=pair;d['controls'][pair]['pair']=cid
            if spec:d['controls'][pair].update(volume_side=-side,volume_feather=feather,volume_region=s.region)
        put(b,d)
    except Exception:
        for o in list(coll_for(b).objects):
            if o not in prior_objects and o.get(OWNER)==b.get(OWNER) and CID in o:bpy.data.objects.remove(o,do_unlink=True)
        for vg in list(b.vertex_groups):
            if vg.name not in prior_groups:b.vertex_groups.remove(vg)
        b[META]=prior_meta;invalidate(b);raise
    if spec and s.volume_independent and not defer:s.mirror_move=False;s.mirror_paint=False
    if defer: return cid
    select_control(ctx,b,cid); evaluate(b,ctx,True,False)
    if s.guided and s.region!='CUSTOM':
        ids=[r[0] for r in REGIONS]; i=ids.index(s.region)
        if i+1<len(ids): s.region=ids[i+1]
    return cid

class CK_OT_pick(Operator):
    bl_idname='ck.pick'; bl_label=_i18n.english('표면 클릭하여 기준점 등록'); bl_options={'REGISTER','UNDO'}
    def invoke(self,ctx,event):
        try:
            if ctx.scene.ck.wizard_index>=0:raise ValueError('등록 마법사를 종료한 후 수동 등록하세요.')
            if ctx.scene.ck.edit_owner:raise ValueError('마스터 편집을 먼저 완료하세요.')
            b=require_body(ctx)
            if not ctx.area or ctx.area.type!='VIEW_3D': raise ValueError('3D 뷰에서 실행하세요.')
            if b.mode!='OBJECT': raise ValueError('Object Mode에서 실행하세요.')
            c=get_cache(b)
            if any(not np.allclose(arr(local_matrix(o,b)),np.array(c['d']['controls'][i]['rest']),atol=1e-6) for i,o in c['handles'].items()):
                raise ValueError('기준점 등록은 중립 형태에서만 가능합니다. 전체 초기화 후 다시 시도.')
            self.body=b; self.tree=BVHTree.FromPolygons([Vector(v) for v in c['base']],c['faces']); self.faces=c['faces']; self.a=c['base']
            self.region=next((r for r in ctx.area.regions if r.type=='WINDOW'),None); self.rv3d=ctx.space_data.region_3d
            if not self.region: raise ValueError('3D WINDOW 영역을 찾지 못했습니다.')
            ctx.window.cursor_modal_set('CROSSHAIR'); ctx.area.header_text_set('Character Kit: 모델 표면을 클릭 / Esc 취소'); ctx.window_manager.modal_handler_add(self); return {'RUNNING_MODAL'}
        except Exception as e: self.report({'ERROR'},_i18n.display(str(e))); return {'CANCELLED'}
    def close(self,ctx):
        ctx.window.cursor_modal_restore(); ctx.area.header_text_set(None)
    def modal(self,ctx,event):
        if event.type in {'ESC','RIGHTMOUSE'}: self.close(ctx); return {'CANCELLED'}
        if event.type=='LEFTMOUSE' and event.value=='PRESS':
            xy=(event.mouse_x-self.region.x,event.mouse_y-self.region.y)
            if not (0<=xy[0]<self.region.width and 0<=xy[1]<self.region.height): return {'RUNNING_MODAL'}
            try:
                inv=self.body.matrix_world.inverted_safe(); origin=inv @ view3d_utils.region_2d_to_origin_3d(self.region,self.rv3d,xy)
                direction=(inv.to_3x3() @ view3d_utils.region_2d_to_vector_3d(self.region,self.rv3d,xy)).normalized()
                loc,normal,face,dist=self.tree.ray_cast(origin,direction)
                if loc is None: self.report({'WARNING'},_i18n.display('Basis 표면을 클릭하세요.')); return {'RUNNING_MODAL'}
                seed=min(self.faces[face],key=lambda i: (Vector(self.a[i])-loc).length_squared)
                register_point(ctx,self.body,list(loc),[seed]); self.close(ctx); return {'FINISHED'}
            except Exception as e: self.close(ctx); self.report({'ERROR'},_i18n.display(str(e))); traceback.print_exc(); return {'CANCELLED'}
        if event.type in {'MIDDLEMOUSE','WHEELUPMOUSE','WHEELDOWNMOUSE','NDOF_MOTION'}: return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}

class CK_OT_from_selection(SafeOp,Operator):
    bl_idname='ck.from_selection'; bl_label=_i18n.english('선택 정점으로 기준점·영역 등록'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx)
        if ctx.object==b and b.mode=='EDIT': bpy.ops.object.mode_set(mode='OBJECT')
        if b.mode!='OBJECT': raise ValueError('Object/Edit Mode에서 실행하세요.')
        c=get_cache(b)
        if any(not np.allclose(arr(local_matrix(o,b)),np.array(c['d']['controls'][i]['rest']),atol=1e-6) for i,o in c['handles'].items()): raise ValueError('전체 초기화 후 등록하세요.')
        ids=[v.index for v in b.data.vertices if v.select and not v.hide]
        if not ids: raise ValueError('Edit Mode에서 정점을 먼저 선택하세요.')
        register_point(ctx,b,c['base'][ids].mean(axis=0),ids,True)

class CK_OT_select_control(SafeOp,Operator):
    bl_idname='ck.select_control'; bl_label=_i18n.english('조작점 선택'); bl_options={'REGISTER','UNDO'}
    control:StringProperty()
    def run(self,ctx):
        b=require_body(ctx); cid=self.control or require_control(ctx,b); select_control(ctx,b,cid)
        if ctx.scene.ck.show_only_selected or ctx.scene.ck.detail_display=='LINKED':apply_visibility(ctx,b,cid)

class CK_OT_settings(SafeOp,Operator):
    bl_idname='ck.settings'; bl_label=_i18n.english('변형·대칭 설정 적용'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); s=ctx.scene.ck
        if s.plane!=d['plane'] and d['controls']: raise ValueError('조작점 등록 후에는 대칭 평면을 변경할 수 없습니다.')
        d.update(plane=s.plane,mirror_tol=s.mirror_tol/100,smooth=s.smooth,smooth_mode=s.smooth_mode,iterations=s.iterations,blend_mode=s.blend_mode,quality_guard=s.quality_guard,reject_extreme=s.reject_extreme,follow_shape_keys=s.follow_shape_keys)
        cid=active_id(ctx,b,d)
        if cid:
            d['controls'][cid]['strength']=s.strength; d['controls'][cid]['kind']=s.kind; d['controls'][cid]['enabled']=s.enabled
            kind_locks(objects_for(b,CID)[cid],s.kind)
        put(b,d); evaluate(b,ctx,True,False)

class CK_OT_read_settings(SafeOp,Operator):
    bl_idname='ck.read_settings'; bl_label=_i18n.english('선택 설정 불러오기')
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); s=ctx.scene.ck
        s.plane=d['plane']; s.mirror_tol=d['mirror_tol']*100; s.smooth=d['smooth']; s.smooth_mode=d.get('smooth_mode','LEGACY'); s.iterations=d['iterations']; s.blend_mode=d.get('blend_mode','BALANCED'); s.quality_guard=d.get('quality_guard',True); s.reject_extreme=d.get('reject_extreme',True); s.follow_shape_keys=d.get('follow_shape_keys',True)
        cid=active_id(ctx,b,d)
        if cid: s.strength=d['controls'][cid]['strength']; s.kind=d['controls'][cid]['kind']; s.enabled=d['controls'][cid].get('enabled',True)

class CK_OT_paint(SafeOp,Operator):
    bl_idname='ck.paint'; bl_label=_i18n.english('영향 영역 브러시 편집'); bl_options={'REGISTER','UNDO'}
    protect:BoolProperty(default=False)
    def run(self,ctx):
        global PAINT
        if PAINT: raise ValueError('기존 페인트를 종료하세요.')
        b=require_body(ctx); d=meta(b); cid=None if self.protect else require_control(ctx,b,d)
        group=MASK if self.protect else d['controls'][cid]['group']; activate(ctx,b)
        if not self.protect: ctx.scene.ck.control_group=group
        g=b.vertex_groups.get(group) or b.vertex_groups.new(name=group); b.vertex_groups.active_index=g.index
        # CK weights are independent fields, not normalized skin weights.
        s=ctx.scene.ck; fields=('use_mirror_x','use_mirror_y','use_mirror_z','use_mirror_topology','use_mirror_vertex_groups')
        old={'mesh':{k:getattr(b.data,k) for k in fields if hasattr(b.data,k)},'normalize':ctx.scene.tool_settings.use_auto_normalize,
             'locks':{v.name:v.lock_weight for v in b.vertex_groups},'scene':ctx.scene}
        pair=d['controls'][cid].get('pair') if cid else None
        native=s.mirror_paint and abs(d['plane'])<1e-8 and (not cid or bool(pair))
        allowed={group}
        if native and pair: allowed.add(d['controls'][pair]['group'])
        try:
            options={'use_mirror_x':native,'use_mirror_y':False,'use_mirror_z':False,'use_mirror_topology':False,'use_mirror_vertex_groups':bool(native and pair)}
            for k,v in options.items():
                if k in old['mesh']: setattr(b.data,k,v)
            for vg in b.vertex_groups: vg.lock_weight=vg.name not in allowed
            ctx.scene.tool_settings.use_auto_normalize=False
            bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
        except Exception:
            restore_paint_settings(b,old); raise
        PAINT=(b,cid,s.mirror_paint,old)

class CK_OT_finish_paint(SafeOp,Operator):
    bl_idname='ck.finish_paint'; bl_label=_i18n.english('페인트 종료 · 대칭 적용'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        if PAINT: finish_paint(ctx)
        else:
            b=require_body(ctx)
            if b.mode!='OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
            invalidate(b); evaluate(b,ctx,True,False)

class CK_OT_mirror_weights(SafeOp,Operator):
    bl_idname='ck.mirror_weights'; bl_label=_i18n.english('선택 영역 → 반대편 복사'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); cid=require_control(ctx,b); a,n=sync_weights(b,cid); evaluate(b,ctx,True,False); self.report({'INFO'},_i18n.display(f'대칭 대응 {a}/{n} 정점 (미대응은 보존)'))

class CK_OT_auto_weights(SafeOp,Operator):
    bl_idname='ck.auto_weights';bl_label=_i18n.english('선택 웨이트 자동 재생성');bl_options={'REGISTER','UNDO'}
    def invoke(self,ctx,event):return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=c['d'];s=ctx.scene.ck;cid=require_control(ctx,b,d)
        ids=[cid];pair=d['controls'][cid].get('pair')
        if pair and s.mirror_paint:ids.append(pair)
        methods={}
        plans={i:regenerate_control_weights(b,c,i,np.array(d['controls'][i]['rest'])[:3,3],s.radius,s.hardness,s.adaptive_weights,s.arm_support_enabled,s.body_chain_enabled,methods) for i in ids}
        old={i:weight_array(b,d['controls'][i]['group']) for i in ids};before=b[META]
        try:
            for i,w in plans.items():
                write_weights(b,d['controls'][i]['group'],w)
                d['controls'][i].update(weight_radius_pct=float(s.radius),weight_hardness=float(s.hardness),weight_source='AUTO')
                if i in methods:d['controls'][i]['weight_method']=methods[i]
            put(b,d);evaluate(b,ctx,True,False)
        except Exception:
            for i,w in old.items():write_weights(b,d['controls'][i]['group'],w)
            b[META]=before;invalidate(b);raise


class CK_OT_parent(SafeOp,Operator):
    bl_idname='ck.parent_control'; bl_label=_i18n.english('선택 조작점 계층 연결'); bl_options={'REGISTER','UNDO'}
    clear:BoolProperty(default=False)
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); h=objects_for(b,CID); cid=require_control(ctx,b,d)
        parent=None
        if not self.clear:
            candidates=[o.get(CID) for o in ctx.selected_objects if o.get(OWNER)==b[OWNER] and o.get(CID) in h and o.get(CID)!=cid]
            if len(candidates)!=1: raise ValueError('부모 조작점 선택 후 Shift로 자식 조작점을 마지막 선택하세요.')
            parent=candidates[0]
        if any(not np.allclose(arr(local_matrix(o,b)),np.array(d['controls'][i]['rest']),atol=1e-6) for i,o in h.items()): raise ValueError('계층 설정 전 전체 초기화하세요.')
        changes={cid:parent}; pair=d['controls'][cid].get('pair')
        if pair and ctx.scene.ck.mirror_move: changes[pair]=d['controls'][parent].get('pair') or parent if parent else None
        for k,p in changes.items(): d['controls'][k]['parent']=p
        core.depths(d['controls'])
        for k,p in changes.items(): parent_local(h[k],h[p] if p else b,b,d['controls'][k]['rest'])
        put(b,d); evaluate(b,ctx,True,False)

class CK_OT_reset(SafeOp,Operator):
    bl_idname='ck.reset'; bl_label=_i18n.english('변형 초기화'); bl_options={'REGISTER','UNDO'}
    all:BoolProperty(default=True)
    def invoke(self,ctx,event):
        return ctx.window_manager.invoke_confirm(self,event) if self.all else self.execute(ctx)
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); h=objects_for(b,CID); levels=core.depths(d['controls'])
        ids=list(h) if self.all else [require_control(ctx,b,d)]
        if not self.all and ctx.scene.ck.mirror_move:
            p=d['controls'][ids[0]].get('pair'); ids+=([p] if p else [])
        for cid in sorted(ids,key=lambda i:levels[i]):
            p=d['controls'][cid].get('parent'); rest=Matrix(d['controls'][cid]['rest'])
            if p and p not in ids: rest=local_matrix(h[p],b) @ Matrix(d['controls'][p]['rest']).inverted_safe() @ rest
            set_local(h[cid],b,rest)
        if self.all and d.get('free_layers'):
            d['free_layers']=[]
            put(b,d)
        invalidate(b); evaluate(b,ctx,True,False)

class CK_OT_remove_control(SafeOp,Operator):
    bl_idname='ck.remove_control';bl_label=_i18n.english('선택 조작점 제거');bl_options={'REGISTER','UNDO'}
    def invoke(self,ctx,event):return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        b=require_body(ctx);d=meta(b);cid=require_control(ctx,b,d)
        remove_controls(b,[cid]);activate(ctx,b);evaluate(b,ctx,True,False)

# ---- Part / socket operations -------------------------------------------------
def socket_indices(b,c,point):
    b.data.calc_loop_triangles()
    triangles=[tuple(t.vertices) for t in b.data.loop_triangles]
    if not triangles: raise ValueError('소켓 생성에 사용할 면이 없습니다.')
    tree=BVHTree.FromPolygons([Vector(v) for v in c['base']],triangles,all_triangles=True)
    loc,no,idx,dist=tree.find_nearest(Vector(point))
    if idx is None: raise ValueError('소켓 표면을 찾지 못했습니다.')
    tri=triangles[idx]; core.socket_frame(c['base'][list(tri)])
    return list(tri)

def part_id_for(ctx,b,d):
    o=ctx.object
    if o and o.get(OWNER)==b[OWNER] and o.get(PID) in d['parts']: return o[PID]
    return ctx.scene.ck.part_id if ctx.scene.ck.part_id in d['parts'] else None

def require_part(ctx,b,d):
    pid=part_id_for(ctx,b,d)
    if not pid: raise ValueError('등록된 파츠를 선택하세요.')
    return pid

def duplicate_part(source,b,label,ctx):
    if not source or source.type!='MESH' or source==b or META in source or GUIDE in source: raise ValueError('별도의 Mesh 파츠를 선택하세요.')
    if source.mode!='OBJECT': raise ValueError('파츠는 Object Mode여야 합니다.')
    m=b.matrix_world.inverted_safe() @ source.matrix_world
    o=source.copy(); o.data=source.data.copy(); o.name='CK Part • '+label
    coll_for(b).objects.link(o)
    o.animation_data_clear()
    for c in list(o.constraints): o.constraints.remove(c)
    for mod in list(o.modifiers):
        if mod.type=='SURFACE_DEFORM' and mod.name.startswith('CK_'): o.modifiers.remove(mod)
    for key in (META,CID,PID,OWNER):
        if key in o: del o[key]
    o[OWNER]=b[OWNER]; parent_local(o,b,b,m)
    return o

def bind_surface(ctx,b,o):
    activate(ctx,o)
    mod=o.modifiers.get('CK_Surface')
    if mod and mod.is_bound:
        bpy.ops.object.surfacedeform_bind(modifier=mod.name)
    if mod is None: mod=o.modifiers.new('CK_Surface','SURFACE_DEFORM')
    mod.target=b
    bpy.ops.object.surfacedeform_bind(modifier=mod.name)
    if not mod.is_bound: raise ValueError('Surface Deform 바인딩 실패. 겹친 면/비매니폴드/복잡한 면 구조를 확인하세요.')

def add_part(ctx,b,source,indices,label,mode):
    c=get_cache(b); d=meta(b)
    result=evaluate(b,ctx,True,False); result=c.get('visible',result)
    multi=len(indices)>3 or mode in {'EYE','EYE_SCALE'}
    if multi:
        lengths=[]; frame=eye.fit_socket(c['base'][indices],result[indices],mode)
    else:
        _,lengths=core.socket_frame(c['base'][indices]); frame,_=core.socket_frame(result[indices],mode=='SCALE',lengths)
    o=duplicate_part(source,b,label,ctx); pid=uid(); o[PID]=pid
    try:
        if mode=='SURFACE': bind_surface(ctx,b,o)
        p={'label':label,'indices':indices,'mode':mode,'lengths':list(lengths),
           'offset':(np.linalg.inv(frame) @ arr(local_matrix(o,b))).tolist(),'asset':source.name,'fit':'MULTI' if multi else 'TRIANGLE'}
        d['parts'][pid]=p; put(b,d); ctx.scene.ck.part_id=pid; activate(ctx,o)
        evaluate(b,ctx,True,False); return pid
    except Exception:
        bpy.data.objects.remove(o,do_unlink=True); d['parts'].pop(pid,None); put(b,d); raise

class CK_OT_attach(SafeOp,Operator):
    bl_idname='ck.attach'; bl_label=_i18n.english('파츠 복제 및 소켓 연결'); bl_options={'REGISTER','UNDO'}
    selected_socket:BoolProperty(default=False)
    def run(self,ctx):
        b=require_body(ctx); s=ctx.scene.ck; source=s.part_source
        if b.mode=='EDIT': bpy.ops.object.mode_set(mode='OBJECT')
        c=get_cache(b)
        if self.selected_socket:
            ids=[v.index for v in b.data.vertices if v.select and not v.hide]
            if len(ids)<3: raise ValueError('Edit Mode에서 소켓 정점을 3개 이상 선택하세요.')
            if s.part_mode in {'EYE','EYE_SCALE'} and not 6<=len(ids)<=256: raise ValueError('안구 소켓은 안와 주변의 분산된 정점 6~256개를 선택하세요 (6~24개 권장).')
            if len(ids)>3 or s.part_mode in {'EYE','EYE_SCALE'}: eye.fit_socket(c['base'][ids],c['base'][ids],s.part_mode)
            else: core.socket_frame(c['base'][ids])
        else:
            cid=next((i for i,v in c['d']['controls'].items() if v['group']==s.control_group),None) or require_control(ctx,b,c['d']); p=np.array(c['d']['controls'][cid]['rest'])[:3,3]
            if s.part_mode in {'EYE','EYE_SCALE'}:
                raise ValueError('안구는 Edit Mode에서 안와 주변 정점 6~24개를 선택한 뒤 선택 정점 소켓을 사용하세요.')
            ids=socket_indices(b,c,p)
        add_part(ctx,b,source,ids,s.part_name.strip() or (source.name if source else 'Part'),s.part_mode)

class CK_OT_pick_part(SafeOp,Operator):
    bl_idname='ck.pick_part'; bl_label=_i18n.english('파츠 선택'); bl_options={'REGISTER','UNDO'}
    part:StringProperty()
    def run(self,ctx):
        b=require_body(ctx); pid=self.part or require_part(ctx,b,meta(b)); ctx.scene.ck.part_id=pid
        activate(ctx,objects_for(b,PID)[pid])

class CK_OT_capture_offset(SafeOp,Operator):
    bl_idname='ck.capture_offset'; bl_label=_i18n.english('현재 파츠 보정값 저장'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); pid=require_part(ctx,b,d); p=d['parts'][pid]; o=objects_for(b,PID)[pid]
        if p['mode'] in {'SURFACE','CURVE_FIT'}: raise ValueError('표면 연동 파츠는 재바인딩 기능으로 보정하세요.')
        current=arr(local_matrix(o,b)); result=evaluate(b,ctx,True,False); c=get_cache(b); frame=socket_pose(c,c.get('visible',result),p)
        p['offset']=(np.linalg.inv(frame) @ current).tolist(); put(b,d); evaluate(b,ctx,True,False)

class CK_OT_refit_eye(SafeOp,Operator):
    bl_idname='ck.refit_eye'; bl_label=_i18n.english('선택 안구 소켓 재등록 (현재 위치 유지)'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); pid=require_part(ctx,b,d); p=d['parts'][pid]
        mode=ctx.scene.ck.part_mode
        if mode not in {'EYE','EYE_SCALE'} or p['mode'] in {'SURFACE','CURVE_FIT'}: raise ValueError('안구 연동 모드를 선택하세요. 표면 바인딩 파츠는 별도로 등록하세요.')
        if b.mode=='EDIT': bpy.ops.object.mode_set(mode='OBJECT')
        ids=[v.index for v in b.data.vertices if v.select and not v.hide]
        if not 6<=len(ids)<=256: raise ValueError('안와 주변 정점 6~256개를 선택하세요.')
        o=objects_for(b,PID)[pid]; current=arr(local_matrix(o,b)); result=evaluate(b,ctx,True,False)
        c=get_cache(b); frame=eye.fit_socket(c['base'][ids],c.get('visible',result)[ids],mode)
        old=dict(p); p.pop('socket',None);p.pop('lid_rim',None);p.pop('lid_surface',None); p.update(indices=ids,mode=mode,lengths=[],fit='MULTI',offset=(np.linalg.inv(frame) @ current).tolist())
        try:
            put(b,d); evaluate(b,ctx,True,False); activate(ctx,o)
        except Exception:
            d['parts'][pid]=old; put(b,d); evaluate(b,ctx,True,False); raise

class CK_OT_eye_clearance(SafeOp,Operator):
    bl_idname='ck.eye_clearance'; bl_label=_i18n.english('선택 눈꺼풀-안구 간격 검사'); bl_options={'REGISTER'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); pid=require_part(ctx,b,d); p=d['parts'][pid]
        if p['mode'] not in {'EYE','EYE_SCALE'}: raise ValueError('안구 모드 파츠를 먼저 선택하세요.')
        if b.mode=='EDIT': bpy.ops.object.mode_set(mode='OBJECT')
        ids=[v.index for v in b.data.vertices if v.select and not v.hide]
        if not ids: raise ValueError('Edit Mode에서 눈꺼풀 가장자리 정점을 선택하세요.')
        result=evaluate(b,ctx,True,False); ctx.view_layer.update()
        o=objects_for(b,PID)[pid]; dg=ctx.evaluated_depsgraph_get(); ev=o.evaluated_get(dg); mesh=ev.to_mesh()
        try:
            coords=np.array([tuple(b.matrix_world.inverted_safe() @ ev.matrix_world @ v.co) for v in mesh.vertices])
            q=eye.clearance(get_cache(b).get('visible',result)[ids],coords)
        finally: ev.to_mesh_clear()
        msg=f"안구 구형 근사 오차 {q['sphere_residual']:.1%} / 안쪽 {q['inside']}/{q['count']} / 바깥 {q['outside']}/{q['count']} / 최소 간격 {q['min_gap']:.1%} (반경 기준, 실제 관통 판정 아님)"
        ctx.scene.ck.status=msg; self.report({'INFO'},_i18n.display(msg))


class CK_OT_eye_rim(SafeOp,Operator):
    bl_idname='ck.eye_rim';bl_label=_i18n.english('선택 눈꺼풀 간격 보정 등록');bl_options={'REGISTER','UNDO'}
    clear:BoolProperty(default=False)
    surface:BoolProperty(name=_i18n.english('실제 안구 표면 방사 간격'),default=True)
    def invoke(self,ctx,event):return self.execute(ctx) if self.clear else ctx.window_manager.invoke_props_dialog(self,width=360)
    def draw(self,ctx):
        self.layout.prop(self,'surface')
        self.layout.label(text=_i18n.display('끄면 구형 근사 간격을 사용합니다.'))
    def run(self,ctx):
        b=require_body(ctx);d=meta(b);pid=require_part(ctx,b,d);p=d['parts'][pid]
        if b.mode=='EDIT':bpy.ops.object.mode_set(mode='OBJECT')
        c=get_cache(b);neutral_controls(b,d,c['handles'])
        previous=meta(b)
        if self.clear:p.pop('lid_rim',None);p.pop('lid_surface',None)
        else:
            ids=[v.index for v in b.data.vertices if v.select and not v.hide]
            points=eye_proxy_points(c,pid,c['base'])
            eye.rim_reference(c['base'],points,ids,eye_surface_query(c,pid,points) if self.surface else None)
            anchors=set(i for node in d['parts'].values() if node.get('mode') not in {'SURFACE','CURVE_FIT'} for i in node.get('indices',[]))
            if len(set(ids)-anchors)<6:raise ValueError('안구 소켓과 겹치지 않는 눈꺼풀 정점 6개 이상 필요')
            p['lid_rim']=ids;p['lid_surface']=self.surface
        put(b,d)
        try:evaluate(b,ctx,True,False)
        except Exception:put(b,previous);evaluate(b,ctx,True,False);raise

class CK_OT_rebind(SafeOp,Operator):
    bl_idname='ck.rebind_surface'; bl_label=_i18n.english('표면 파츠 재바인딩'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); pid=require_part(ctx,b,d); p=d['parts'][pid]
        if p['mode']!='SURFACE': raise ValueError('표면 연동 파츠만 재바인딩 가능합니다.')
        bind_surface(ctx,b,objects_for(b,PID)[pid]); invalidate(b)

class CK_OT_mirror_part(SafeOp,Operator):
    bl_idname='ck.mirror_part'; bl_label=_i18n.english('선택 파츠 대칭 복제'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); c=get_cache(b); d=meta(b); pid=require_part(ctx,b,d); p=d['parts'][pid]
        if p['mode'] in {'SURFACE','CURVE_FIT'}: raise ValueError('표면 파츠는 반대편에 별도로 바인딩하세요.')
        if p.get('socket'): raise ValueError('계층 소켓 파츠는 반대편 소켓에 별도로 연결하세요.')
        evaluate(b,ctx,True,False); mapping=mirror_mapping(b,c,d); ids=[int(mapping[i]) for i in p['indices']]
        if min(ids)<0 or len(set(ids))!=len(ids): raise ValueError('대칭 소켓 대응 실패. 수동 소켓 등록을 사용하세요.')
        source=objects_for(b,PID)[pid]; label=p['label']+'_Mirror'; o=duplicate_part(source,b,label,ctx); new=uid(); o[PID]=new
        try:
            m=core.reflect_matrix(d['plane']) @ arr(local_matrix(source,b))
            # Mirrored geometry via negative local scale; retain sign explicitly.
            set_local(o,b,m)
            lengths=[] if p.get('fit')=='MULTI' else list(core.socket_frame(c['base'][ids])[1])
            mirrored=dict(p,indices=ids,lengths=lengths)
            frame=socket_pose(c,c.get('visible',c['result']),mirrored)
            d['parts'][new]={'label':label,'indices':ids,'mode':p['mode'],'lengths':lengths,'offset':(np.linalg.inv(frame) @ arr(local_matrix(o,b))).tolist(),'asset':p.get('asset',source.name),'fit':p.get('fit','TRIANGLE')}
            put(b,d); ctx.scene.ck.part_id=new; activate(ctx,o); evaluate(b,ctx,True,False)
            self.report({'INFO'},_i18n.display('대칭 파츠 생성. 음수 스케일의 FBX 호환성은 출력 전에 확인하세요.'))
        except Exception:
            bpy.data.objects.remove(o,do_unlink=True); d['parts'].pop(new,None); put(b,d); raise

class CK_OT_replace_part(SafeOp,Operator):
    bl_idname='ck.replace_part'; bl_label=_i18n.english('선택 파츠를 새 에셋으로 교체'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); pid=require_part(ctx,b,d); p=d['parts'][pid]; old=objects_for(b,PID)[pid]
        source=ctx.scene.ck.part_source
        if p['mode']=='CURVE_FIT': raise ValueError('굴곡 파츠 교체는 새 파츠를 연결하고 표면 피팅을 다시 등록하세요.')
        if not source or source==old: raise ValueError('새 파츠 원본을 지정하세요.')
        oldm=local_matrix(old,b).copy(); o=duplicate_part(source,b,p['label'],ctx)
        try:
            set_local(o,b,oldm)
            if p['mode']=='SURFACE': bind_surface(ctx,b,o)
            original_asset=p.get('asset',old.name)
            del old[PID]; o[PID]=pid; p['asset']=source.name
            try:
                put(b,d); activate(ctx,o); evaluate(b,ctx,True,False)
            except Exception:
                if PID in o: del o[PID]
                old[PID]=pid; p['asset']=original_asset; put(b,d); activate(ctx,old)
                raise
            bpy.data.objects.remove(old,do_unlink=True)
        except Exception:
            if o.name in bpy.data.objects: bpy.data.objects.remove(o,do_unlink=True)
            invalidate(b)
            raise

class CK_OT_remove_part(SafeOp,Operator):
    bl_idname='ck.remove_part'; bl_label=_i18n.english('선택 파츠 제거'); bl_options={'REGISTER','UNDO'}
    def invoke(self,ctx,event): return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); pid=require_part(ctx,b,d); o=objects_for(b,PID)[pid]
        del d['parts'][pid]; bpy.data.objects.remove(o,do_unlink=True); put(b,d); activate(ctx,b); evaluate(b,ctx,True,False)

# ---- Local library / preset persistence --------------------------------------
def version_folder(ctx,category,name):
    p=root(ctx)/category/core.safe_name(name)/(time.strftime('%Y%m%d_%H%M%S')+'_'+uid()[:6]); p.mkdir(parents=True,exist_ok=False); return p

def write_blend(path,blocks):
    temp=path.with_name('.'+path.stem+'_'+uid()+'.blend')
    try:
        bpy.data.libraries.write(str(temp),set(blocks),path_remap='ABSOLUTE',fake_user=True,compress=True)
        if not temp.exists(): raise IOError('Blend 라이브러리 파일을 생성하지 못했습니다.')
        os.replace(temp,path)
    finally:
        if temp.exists(): temp.unlink()

def write_kit(ctx,b,category):
    if ctx.scene.ck.wizard_index>=0:raise ValueError('등록 마법사를 종료한 후 저장하세요.')
    result=evaluate(b,ctx,True,False)
    if result is None: raise ValueError('Object Mode에서 저장하세요.')
    d=meta(b); c=get_cache(b); name=ctx.scene.ck.kit_name.strip() or d['label']; p=version_folder(ctx,category,name)
    try:
        collection=coll_for(b); write_blend(p/'kit.blend',[collection])
        core.atomic_json(p/'settings.json',d)
        # The manifest is the commit marker. A partial save never looks like a loadable kit.
        core.atomic_json(p/'manifest.json',{'schema':core.SCHEMA,'addon':VERSION,'name':name,'collection':collection.name,'template':d['template'],'topology':d['topology'],'created':time.strftime('%Y-%m-%d %H:%M:%S'),'controls':len(d['controls']),'parts':len(d['parts']),'type':category,'file':'kit.blend'})
    except Exception:
        import shutil
        shutil.rmtree(p,ignore_errors=True)
        raise
    return p

class CK_OT_save_kit(SafeOp,Operator):
    bl_idname='ck.save_kit'; bl_label=_i18n.english('마스터 버전 저장'); bl_options={'REGISTER'}
    character:BoolProperty(default=False)
    def run(self,ctx):
        b=require_body(ctx)
        if b.mode!='OBJECT': raise ValueError('페인트/Edit Mode를 먼저 종료하세요.')
        p=write_kit(ctx,b,'Characters' if self.character else 'Masters')
        self.report({'INFO'},_i18n.display(str(p)))

class CK_OT_load_kit(SafeOp,Operator,ImportHelper):
    bl_idname='ck.load_kit'; bl_label=_i18n.english('저장된 마스터 / 캐릭터 불러오기'); bl_options={'REGISTER','UNDO'}
    filename_ext='.blend'; filter_glob:StringProperty(default='*.blend',options={'HIDDEN'})
    reset:BoolProperty(name=_i18n.english('중립 형태로 시작'),default=False)
    def invoke(self,ctx,event):
        folder=root(ctx)/'Masters'; folder.mkdir(parents=True,exist_ok=True); self.filepath=str(folder)+os.sep; ctx.window_manager.fileselect_add(self); return {'RUNNING_MODAL'}
    def run(self,ctx):
        if ctx.scene.ck.wizard_index>=0:raise ValueError('등록 마법사를 종료한 후 불러오세요.')
        path=Path(self.filepath); manifest_path=path.parent/'manifest.json'
        if not manifest_path.is_file(): raise ValueError('Character Kit manifest.json이 있는 kit.blend를 선택하세요.')
        with manifest_path.open(encoding='utf-8') as f: manifest=json.load(f)
        if manifest.get('schema')!=core.SCHEMA or path.name!=manifest.get('file') or manifest.get('type') not in {'Masters','Characters'} or not all(isinstance(manifest.get(k),str) and manifest[k] for k in ('collection','template','topology','name')): raise ValueError('지원하지 않는 패키지 규격입니다.')
        with bpy.data.libraries.load(str(path),link=False) as (src,dst):
            name=manifest['collection']
            if name not in src.collections: raise ValueError('패키지 컬렉션 누락')
            dst.collections=[name]
        collection=dst.collections[0]
        if not collection: raise ValueError('컬렉션 로드 실패')
        s=ctx.scene.ck; previous=s.body; previous_active=ctx.object
        previous_settings={k:getattr(s,k) for k in ('kit_name','plane','mirror_tol','smooth','smooth_mode','iterations','control_group','part_id','socket_id','socket_parent_id','blend_mode','quality_guard','reject_extreme','follow_shape_keys','section')}
        b=None
        try:
            ctx.scene.collection.children.link(collection)
            bodies=[o for o in collection.objects if META in o]
            if len(bodies)!=1: raise ValueError('패키지 내 마스터 모델은 하나여야 합니다.')
            b=bodies[0]; old=b.get(OWNER); new=uid(); collection[KIT]=new
            for o in collection.objects:
                if o.get(OWNER)==old: o[OWNER]=new
            ctx.scene.ck.body=b; activate(ctx,b); invalidate(b)
            c=get_cache(b)
            if c['d']['template']!=manifest['template'] or c['d']['topology']!=manifest['topology']: raise ValueError('Manifest와 모델 불일치')
            s.kit_name=manifest['name']; s.plane=c['d']['plane']; s.mirror_tol=c['d']['mirror_tol']*100; s.smooth=c['d']['smooth']; s.smooth_mode=c['d'].get('smooth_mode','LEGACY'); s.iterations=c['d']['iterations']; s.control_group=''; s.part_id=''; s.socket_id=''; s.socket_parent_id=''; s.blend_mode=c['d'].get('blend_mode','BALANCED'); s.quality_guard=c['d'].get('quality_guard',True); s.reject_extreme=c['d'].get('reject_extreme',True); s.follow_shape_keys=c['d'].get('follow_shape_keys',True); s.section='MORPH'
            if self.reset:
                h=c['handles']; d=c['d']; levels=core.depths(d['controls'])
                if d.get('free_layers'):
                    d['free_layers']=[]
                    put(b,d)
                for cid in sorted(h,key=lambda i:levels[i]): set_local(h[cid],b,d['controls'][cid]['rest'])
                for key in b.data.shape_keys.key_blocks:
                    if key.name!=KEY: key.value=0
            evaluate(b,ctx,True,False)
            s.control_search='';s.show_only_selected=False;s.control_page=1
            first=next(iter(c['d']['controls'].values()),None)
            s.control_filter=wizard.classify(first,REGION_LABELS) if first else 'ALL';apply_visibility(ctx,b)
        except Exception:
            # Remove the failed imported collection only; never delete existing assets.
            if b is not None: invalidate(b)
            imported=list(collection.objects)
            bpy.data.collections.remove(collection,do_unlink=True)
            for o in imported:
                if not o.users_collection: bpy.data.objects.remove(o,do_unlink=True)
            s.body=previous
            for k,v in previous_settings.items(): setattr(s,k,v)
            if previous_active and ctx.view_layer.objects.get(previous_active.name)==previous_active:
                activate(ctx,previous_active)
            raise

class CK_OT_save_part(SafeOp,Operator):
    bl_idname='ck.save_part'; bl_label=_i18n.english('파츠 에셋 라이브러리 저장'); bl_options={'REGISTER'}
    def run(self,ctx):
        source=ctx.scene.ck.part_source or ctx.object
        if not source or source.type!='MESH' or META in source: raise ValueError('메시 파츠를 선택하세요.')
        name=ctx.scene.ck.part_name.strip() or source.name; p=version_folder(ctx,'Parts',name)
        # Save geometry as a standalone asset; do not serialize the entire parent kit.
        o=source.copy(); o.data=source.data.copy(); o.name='CKAsset_'+core.safe_name(name)
        o.parent=None; o.matrix_world=Matrix.Identity(4); o.animation_data_clear()
        if o.data.shape_keys and o.data.shape_keys.key_blocks.get(CURVE_KEY): o.shape_key_remove(o.data.shape_keys.key_blocks[CURVE_KEY])
        for x in list(o.constraints): o.constraints.remove(x)
        for x in list(o.modifiers):
            if x.type in {'ARMATURE','SURFACE_DEFORM','MESH_DEFORM','HOOK','SHRINKWRAP','LATTICE'}: o.modifiers.remove(x)
        for key in (META,CID,PID,OWNER):
            if key in o: del o[key]
        try:
            write_blend(p/'part.blend',[o]); core.atomic_json(p/'manifest.json',{'schema':core.SCHEMA,'name':name,'object':o.name,'file':'part.blend','type':'Parts','source_scale':list(source.scale)})
        finally: bpy.data.objects.remove(o,do_unlink=True)
        self.report({'INFO'},_i18n.display(str(p)))

class CK_OT_load_part(SafeOp,Operator,ImportHelper):
    bl_idname='ck.load_part'; bl_label=_i18n.english('라이브러리 파츠 불러오기'); bl_options={'REGISTER','UNDO'}
    filename_ext='.blend'; filter_glob:StringProperty(default='*.blend',options={'HIDDEN'})
    def invoke(self,ctx,event):
        folder=root(ctx)/'Parts'; folder.mkdir(parents=True,exist_ok=True); self.filepath=str(folder)+os.sep; ctx.window_manager.fileselect_add(self); return {'RUNNING_MODAL'}
    def run(self,ctx):
        path=Path(self.filepath)
        with (path.parent/'manifest.json').open(encoding='utf-8') as f: d=json.load(f)
        if d.get('schema')!=core.SCHEMA or d.get('type')!='Parts' or d.get('file')!=path.name: raise ValueError('등록된 part.blend를 선택하세요.')
        with bpy.data.libraries.load(str(path),link=False) as (src,dst):
            if d['object'] not in src.objects: raise ValueError('파츠 오브젝트 누락')
            dst.objects=[d['object']]
        o=dst.objects[0]; ctx.scene.collection.objects.link(o); o.location=ctx.scene.cursor.location; o.scale=d.get('source_scale',[1,1,1])
        ctx.scene.ck.part_source=o; ctx.scene.ck.part_name=d['name']; activate(ctx,o)

class CK_OT_save_preset(SafeOp,Operator):
    bl_idname='ck.save_preset'; bl_label=_i18n.english('캐릭터 변형 프리셋 저장'); bl_options={'REGISTER'}
    def run(self,ctx):
        b=require_body(ctx)
        if evaluate(b,ctx,True,False) is None:raise ValueError('Object Mode에서 프리셋을 저장하세요.')
        c=get_cache(b); d=c['d']
        p=version_folder(ctx,'Presets',ctx.scene.ck.kit_name)
        data={'schema':core.SCHEMA,'template':d['template'],'topology':d['topology'],
              'morph_engine':d.get('morph_engine','LEGACY'),
              'controls':{cid:matlist(local_matrix(o,b)) for cid,o in c['handles'].items()},
              'parts':{pid:p['offset'] for pid,p in d['parts'].items() if p['mode'] not in {'SURFACE','CURVE_FIT'}}}
        data['free_layers']=d.get('free_layers',[])
        core.atomic_json(p/'preset.json',data); self.report({'INFO'},_i18n.display(str(p)))

class CK_OT_load_preset(SafeOp,Operator,ImportHelper):
    bl_idname='ck.load_preset'; bl_label=_i18n.english('변형 프리셋 불러오기'); bl_options={'REGISTER','UNDO'}
    filename_ext='.json'; filter_glob:StringProperty(default='*.json',options={'HIDDEN'})
    def invoke(self,ctx,event):
        folder=root(ctx)/'Presets'; folder.mkdir(parents=True,exist_ok=True); self.filepath=str(folder)+os.sep; ctx.window_manager.fileselect_add(self); return {'RUNNING_MODAL'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); h=objects_for(b,CID)
        if b.mode!='OBJECT':raise ValueError('Object Mode에서 프리셋을 불러오세요.')
        get_cache(b)
        with open(self.filepath,encoding='utf-8') as f: p=json.load(f)
        core.validate_preset(p,d['template'],d['topology'],d['controls'],d['parts'])
        if p.get('morph_engine','LEGACY')!=d.get('morph_engine','LEGACY'):raise ValueError('프리셋의 변형 엔진 모드가 다릅니다.')
        if set(p['controls'])!=set(d['controls']):p['controls']=adaptive_engine.preset_controls(p['controls'],d['controls'])
        levels=core.depths(d['controls']); order=sorted(h,key=lambda i:levels[i])
        freeform.validate(p.get('free_layers',[]),len(b.data.vertices))
        d['free_layers']=p.get('free_layers',[])
        d['free_hidden']=False
        previous=meta(b); matrices={cid:matlist(local_matrix(h[cid],b)) for cid in order}
        try:
            for cid in order: set_local(h[cid],b,p['controls'][cid])
            for pid,m in p['parts'].items(): d['parts'][pid]['offset']=m
            put(b,d)
            if evaluate(b,ctx,True,False) is None:raise ValueError('프리셋 갱신 실패')
        except Exception:
            for cid in order:set_local(h[cid],b,matrices[cid])
            put(b,previous)
            try:evaluate(b,ctx,True,False)
            except Exception as exc:print('[Character Kit] Preset recovery:',exc)
            raise

# ---- Validation and non-destructive final mesh ------------------------------
class CK_OT_refresh(SafeOp,Operator):
    bl_idname='ck.refresh'; bl_label=_i18n.english('데이터 재검사 및 미리보기 갱신'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); invalidate(b)
        if evaluate(b,ctx,True,False) is None:raise ValueError('Object Mode에서 갱신하세요.')
        global LAST_ERROR
        LAST_ERROR=''

class CK_OT_validate(SafeOp,Operator):
    bl_idname='ck.validate'; bl_label=_i18n.english('변형 품질 검사'); bl_options={'REGISTER'}
    def run(self,ctx):
        b=require_body(ctx); invalidate(b); result=evaluate(b,ctx,True,False)
        if result is None:raise ValueError('Object Mode에서 검사하세요.')
        c=get_cache(b)
        q=core.quality(c['base'],result,c['edges'],c['faces']); m=mirror_mapping(b,c,c['d'])
        text=f"정점 {len(result)} / 단축 엣지 {q['short_edges']} / 과신장 {q['long_edges']} / 붕괴 면 {q['collapsed_faces']} / 대칭 {int(np.sum(m>=0))}/{len(m)}"
        ctx.scene.ck.status=text
        self.report({'WARNING'} if q['short_edges']+q['long_edges']+q['collapsed_faces'] else {'INFO'},_i18n.display(text))
    def execute(self,ctx):
        try:
            if ctx.scene.ck.wizard_index>=0:raise ValueError('등록 마법사를 종료한 후 검사하세요.')
            if ctx.scene.ck.edit_owner:raise ValueError('마스터 편집을 먼저 완료하세요.')
            self.run(ctx); return {'FINISHED'}
        except Exception as e: self.report({'ERROR'},_i18n.display(str(e))); ctx.scene.ck.status='오류: '+str(e); return {'CANCELLED'}

# Freeform operates in the master's local space, after handle deformation.
from . import freeform, profile
from bpy.props import FloatVectorProperty
FREE_MODES=[('MOVE','이동',''),('INFLATE','볼륨','표면 법선 방향으로 밀거나 당기기'),
            ('SCALE','축별 크기',''),('TWIST','비틀기','')]
FREE_AXES=[(k,k,'') for k in 'XYZ']
FREE_DRAG=False
FREE_GUIDE_DRAWS=0


def free_stack(b,c,start,strict=False):
    layers=c['d'].get('free_layers',[])
    if not layers or c['d'].get('free_hidden'):return start
    freeform.validate(layers,len(start))
    graph=weight_graph(c,True)
    result=start
    for rec in layers:
        if not rec['on'] or rec['gain']==0:continue
        if rec['mode']=='PROFILE':
            delta=profile.offset(c['base'],**rec['params'])*rec['gain']*(1-c['protect'][:,None])
            result=final_solver.share_correction(result,result+delta,c['protect']<1.-1e-8,c['seam_batches'])
        elif rec['mode']=='KEY':
            sk=b.data.shape_keys
            k=sk.key_blocks.get(rec['key'])
            if not k or k.relative_key!=sk.reference_key or k.vertex_group or k.name.startswith('CK_'):
                raise ValueError('원본 체형 키 확인 필요: '+rec['key'])
            coords=key_coords(k)
            if base_hash(coords)!=rec['hash']:raise ValueError('체형 키가 변경됐습니다. 해당 레이어를 다시 만드세요.')
            if k.value!=0:raise ValueError('중복 적용 방지: '+k.name+' 키를 0으로 돌리세요.')
            delta=(coords-c['base'])*rec['gain']*(1-c['protect'][:,None])
            result=final_solver.share_correction(result,result+delta,c['protect']<1.-1e-8,c['seam_batches'])
        else:
            parts=freeform.weight_field(c,rec,graph,lambda:mirror_mapping(b,c,c['d']))
            result=freeform.edit(c,result,rec,parts)
    freeform.verify(c,start,result,overlap_query(c,True) if strict else None)
    return result


def free_replace(ctx,b,layers):
    require_no_mixed_shapes(b)
    if b.mode!='OBJECT':raise ValueError('Object Mode에서 사용하세요.')
    previous=meta(b)
    freeform.validate(layers,len(b.data.vertices))
    try:
        # Layer-only changes leave the mesh, weights and handle bindings intact.
        c=get_cache(b)
        updated=dict(previous,free_layers=layers,free_hidden=False)
        b[META]=json.dumps(updated,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        c['d']=updated
        c['last']=None
        if evaluate(b,ctx,True,False) is None:raise ValueError('미리보기 갱신 실패')
    except Exception:
        put(b,previous)
        try:evaluate(b,ctx,True,False)
        except Exception:pass
        raise


def make_record(s,seeds):
    return dict(mode=s.free_mode,axis=s.free_axis,label=s.free_label.strip() or dict((a,b) for a,b,_ in FREE_MODES)[s.free_mode],
                seeds=list(map(int,seeds)),radius=float(s.free_radius),hard=float(s.free_hard),mirror=s.free_mirror,
                gain=1.,move=[0.,0.,0.],scale=[0.,0.,0.],push=0.,angle=0.,on=True)


class CK_OT_free_compare(SafeOp,Operator):
    bl_idname='ck.free_compare';bl_label=_i18n.english('자유 변형 전후 비교');bl_options={'UNDO'}
    def run(self,ctx):
        b=require_body(ctx);previous=meta(b)
        require_no_mixed_shapes(b)
        try:
            put(b,dict(previous,free_hidden=not previous.get('free_hidden',False)))
            if evaluate(b,ctx,True,False) is None:raise ValueError('Object Mode에서 실행하세요.')
        except Exception:
            put(b,previous)
            evaluate(b,ctx,True,False)
            raise


class CK_OT_character_design(SafeOp,Operator):
    bl_idname='ck.character_design';bl_label=_i18n.english('얼굴 · 팔 비율 디자인');bl_options={'REGISTER','UNDO'}
    style:EnumProperty(name=_i18n.english('스타일'),items=_i18n.items([('CUSTOM','직접 조절',''),('SOFT','둥근 인상',''),('SHARP','날카로운 인상',''),('WIDE','활발한 인상','')]))
    eye:FloatProperty(name=_i18n.english('눈 크기'),min=-100,max=100)
    tilt:FloatProperty(name=_i18n.english('눈꼬리'),min=-100,max=100)
    spacing:FloatProperty(name=_i18n.english('눈 사이 간격'),min=-100,max=100)
    nose:FloatProperty(name=_i18n.english('코 돌출'),min=-100,max=100)
    mouth:FloatProperty(name=_i18n.english('입 너비'),min=-100,max=100)
    smile:FloatProperty(name=_i18n.english('입꼬리'),min=-100,max=100)
    jaw:FloatProperty(name=_i18n.english('턱 폭 · 길이'),min=-100,max=100)
    upper:FloatProperty(name=_i18n.english('위팔 길이 변화 (%)'),min=-30,max=30)
    lower:FloatProperty(name=_i18n.english('아래팔 길이 변화 (%)'),min=-30,max=30)
    def invoke(self,ctx,event):
        b=require_body(ctx)
        self.style='CUSTOM'
        for rec in meta(b).get('free_layers',[]):
            if rec['mode']=='PROFILE':
                for k,v in rec['params'].items():setattr(self,k,v)
        return ctx.window_manager.invoke_props_dialog(self,width=420)
    def draw(self,ctx):
        l=self.layout;l.prop(self,'style')
        if self.style=='CUSTOM':
            for title,fields in [('눈',profile.FIELDS[:3]),('코 · 입 · 턱',profile.FIELDS[3:-2])]:
                section=l.box();section.label(text=_i18n.display(title))
                for k in fields:section.prop(self,k,slider=True)
        else:l.label(text=_i18n.display('적용 후 다시 열면 세부 수치를 조절할 수 있습니다.'))
        arm=l.box();arm.label(text=_i18n.display('팔 길이'))
        arm.prop(self,'upper',slider=True);arm.prop(self,'lower',slider=True)
        l.label(text=_i18n.display('기존 디자인 레이어를 교체합니다. 손은 함께 이동합니다.'))
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b)
        if not profile.matches(c['base']):raise ValueError('전용 원본의 복제 마스터가 필요합니다.')
        params={k:getattr(self,k) for k in profile.FIELDS}
        params.update(profile.PRESETS.get(self.style,{}))
        rec=dict(mode='PROFILE',label='얼굴 · 팔 디자인',mirror=True,on=True,gain=1.,params=params)
        layers=[r for r in meta(b).get('free_layers',[]) if r['mode']!='PROFILE']
        if any(params.values()):layers.insert(0,rec)
        free_replace(ctx,b,layers)


class CK_OT_free_key(SafeOp,Operator):
    bl_idname='ck.free_key';bl_label=_i18n.english('현재 체형 키를 레이어로 전환');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx);keys=active_shapes(b);sk=b.data.shape_keys
        if len(keys)!=1:raise ValueError('원하는 일반 체형 키 하나만 0 초과 1 이하로 켜세요.')
        key=keys[0]
        if key.relative_key!=sk.reference_key or key.vertex_group or key.name.startswith('CK_') or not 0<key.value<=1:
            raise ValueError('Basis 기준 일반 체형 키만 사용할 수 있습니다.')
        if sk.animation_data and (sk.animation_data.action or sk.animation_data.drivers or sk.animation_data.nla_tracks):
            raise ValueError('애니메이션 또는 드라이버가 있는 키 묶음은 전환하지 않습니다.')
        layers=meta(b).get('free_layers',[])
        if any(r.get('key')==key.name for r in layers):raise ValueError('기존 레이어에서 강도를 수정하세요.')
        value=key.value
        layers.append(dict(mode='KEY',label=key.name,key=key.name,hash=base_hash(key_coords(key)),on=True,gain=value,mirror=False))
        key.value=0.
        try:free_replace(ctx,b,layers)
        except Exception:
            key.value=value
            raise


class CK_OT_free_layer(SafeOp,Operator):
    bl_idname='ck.free_layer';bl_label=_i18n.english('자유 변형 조절');bl_options={'REGISTER','UNDO'}
    action:EnumProperty(items=_i18n.items([(k,k,'') for k in ('ADD','EDIT','TOGGLE','REMOVE','UP','DOWN')]))
    index:IntProperty(default=-1)
    seed:IntProperty(default=-1)
    label:StringProperty(name=_i18n.english('이름'))
    mode:EnumProperty(items=_i18n.items(FREE_MODES),name=_i18n.english('방식'))
    radius:FloatProperty(name=_i18n.english('반경 (% 대각선)'),min=.01,max=100,default=4,precision=3)
    hard:FloatProperty(name=_i18n.english('중심 강도 범위'),min=0,max=.95,default=.12)
    mirror:BoolProperty(name=_i18n.english('X 대칭'))
    gain:FloatProperty(name=_i18n.english('적용 강도'),min=0,max=1,default=1,subtype='FACTOR')
    move:FloatVectorProperty(name=_i18n.english('이동량'),size=3,subtype='TRANSLATION',precision=5)
    push:FloatProperty(name=_i18n.english('돌출 거리'),precision=5,subtype='DISTANCE')
    scale:FloatVectorProperty(name=_i18n.english('크기 변화 (%)'),min=-95,max=300,size=3,precision=2)
    axis:EnumProperty(items=_i18n.items(FREE_AXES),name=_i18n.english('회전축'))
    angle:FloatProperty(name=_i18n.english('각도'),subtype='ANGLE',min=-3.142,max=3.142)
    is_key:BoolProperty(default=False,options={'HIDDEN'})
    def invoke(self,ctx,event):
        if self.action=='REMOVE':return ctx.window_manager.invoke_confirm(self,event)
        if self.action not in ('ADD','EDIT'):return self.execute(ctx)
        b=require_body(ctx)
        rec=meta(b)['free_layers'][self.index] if self.action=='EDIT' else make_record(ctx.scene.ck,[])
        self.is_key=rec['mode']=='KEY'
        for name in ('label','gain') if self.is_key else ('label','gain','mode','radius','hard','mirror','move','push','scale','axis','angle'):
            setattr(self,name,rec[name])
        return ctx.window_manager.invoke_props_dialog(self,width=370)
    def draw(self,ctx):
        l=self.layout;l.prop(self,'label');l.prop(self,'gain',slider=True)
        if self.is_key:return
        l.prop(self,'mode',expand=True);l.prop(self,'radius');l.prop(self,'hard',slider=True);l.prop(self,'mirror')
        if self.mode=='TWIST':l.prop(self,'axis',expand=True)
        l.prop(self,{'MOVE':'move','INFLATE':'push','TWIST':'angle','SCALE':'scale'}[self.mode])
        if self.action=='ADD':l.label(text=_i18n.display('편집 모드에서 선택해 둔 정점을 중심으로 적용'))
    def run(self,ctx):
        b=require_body(ctx);layers=meta(b).get('free_layers',[]);i=self.index
        if self.action!='ADD' and not 0<=i<len(layers):raise ValueError('레이어를 다시 선택하세요.')
        if self.action=='REMOVE':layers.pop(i)
        elif self.action=='TOGGLE':layers[i]['on']=not layers[i]['on']
        elif self.action in ('UP','DOWN'):
            j=i+(-1 if self.action=='UP' else 1)
            if not 0<=j<len(layers):return
            layers[i],layers[j]=layers[j],layers[i]
        else:
            if self.action=='ADD':
                ids=[self.seed] if self.seed>=0 else selected_vertices(ctx,b)
                if not ids:raise ValueError('중심 정점을 선택하세요.')
                rec=make_record(ctx.scene.ck,ids)
                layers.append(rec)
            else:rec=layers[i]
            rec.update(label=self.label.strip() or rec['label'],gain=self.gain)
            if rec['mode']!='KEY':
                rec.update(mode=self.mode,radius=self.radius,hard=self.hard,mirror=self.mirror,move=list(self.move),
                           push=self.push,scale=list(self.scale),axis=self.axis,angle=self.angle)
        free_replace(ctx,b,layers)


class CK_OT_free_drag(Operator):
    bl_idname='ck.free_drag';bl_label=_i18n.english('표면을 잡아 변형');bl_options={'UNDO','BLOCKING'}
    bl_description=_i18n.english('표면을 누른 채 드래그 · 휠 반경 · Shift 미세 · X/Y/Z 축 · Esc 취소')
    def invoke(self,ctx,event):
        global FREE_DRAG
        if not ctx.area or ctx.area.type!='VIEW_3D' or FREE_DRAG:return {'CANCELLED'}
        try:
            self.body=b=require_body(ctx)
            s=ctx.scene.ck
            if b.mode!='OBJECT' or s.wizard_index>=0 or s.edit_owner or PAINT or not b.visible_get():
                raise ValueError('마스터를 표시하고 등록 및 편집을 마치세요.')
            require_no_mixed_shapes(b)
            if meta(b).get('free_hidden'):raise ValueError('전후 비교를 먼저 종료하세요.')
            self.region=next(r for r in ctx.area.regions if r.type=='WINDOW')
            self.rv=ctx.space_data.region_3d
            self.x=evaluate(b,ctx,True,False).copy()
            self.cache=c=get_cache(b)
            self.graph=weight_graph(c,True)
            self.tree=BVHTree.FromPolygons(self.x.tolist(),c['triangles'],all_triangles=True)
            self.rec=make_record(s,[])
            self.anchor=None
            self.axis=None
            self.normals=None
            self.area=ctx.area
            self.area.header_text_set('모델 표면을 누르고 드래그  |  휠 반경  ·  Shift 미세  ·  X/Y/Z 축  ·  Esc 취소')
            self.guides=None
            self.guide_radius=None
            self.overlay=bpy.types.SpaceView3D.draw_handler_add(self.outline,(),'WINDOW','POST_VIEW') if s.free_guides else None
            ctx.window.cursor_modal_set('CROSSHAIR')
            ctx.window_manager.modal_handler_add(self)
            FREE_DRAG=True
            return {'RUNNING_MODAL'}
        except Exception as e:
            self.report({'ERROR'},_i18n.display(str(e)));return {'CANCELLED'}
    def outline(self):
        """Draw isolines of the actual connected weights on the preview surface."""
        global FREE_GUIDE_DRAWS
        if bpy.context.area!=self.area or self.guides is None:return
        import gpu
        from gpu_extras.batch import batch_for_shader
        shader=gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        gpu.state.depth_test_set('LESS_EQUAL')
        gpu.state.blend_set('ALPHA')
        try:
            shader.bind()
            shader.uniform_float('viewportSize',(self.region.width,self.region.height))
            shader.uniform_float('lineWidth',2.)
            for ids,factor,color in self.guides:
                coords=self.view_points[ids]
                pts=coords[:,0]+(coords[:,1]-coords[:,0])*factor[:,None]
                with gpu.matrix.push_pop():
                    gpu.matrix.multiply_matrix(self.body.matrix_world)
                    batch=batch_for_shader(shader,'LINES',{'pos':pts.astype('f')})
                    shader.uniform_float('color',color)
                    batch.draw(shader)
                    FREE_GUIDE_DRAWS+=1
        finally:
            gpu.state.depth_test_set('NONE')
            gpu.state.blend_set('NONE')
    def build_guides(self,parts):
        # Marching triangles. A triangle that crosses the threshold always
        # has two crossing edges, including a threshold vertex.
        if self.overlay is None:return
        weight=np.zeros(len(self.x))
        for ids,w,_,_ in parts:weight[ids]=np.maximum(weight[ids],w)
        weight*=1-self.cache['protect']
        tri=np.asarray(self.cache['triangles'],int)
        t=tri[weight[tri].max(1)>0]
        guides=[]
        for level,color in ((.04,(0.,1.,.8,.95)),(.75,(1.,.65,.1,.95))):
            pairs=np.stack((t,np.roll(t,1,axis=1)),axis=2)
            crossed=pairs[(weight[pairs[:,:,0]]>level)!=(weight[pairs[:,:,1]]>level)]
            if not len(crossed):continue
            v=weight[crossed]
            guides.append((crossed,(level-v[:,0])/(v[:,1]-v[:,0]),color))
        self.guides=guides
        self.guide_radius=self.rec['radius']
    def finish(self,ctx):
        global FREE_DRAG
        FREE_DRAG=False
        if self.overlay is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.overlay,'WINDOW')
            self.overlay=None
        ctx.window.cursor_modal_restore()
        self.area.header_text_set(None)
        self.area.tag_redraw()
    def preview(self,xyz):
        b=self.body
        k=b.data.shape_keys.key_blocks[KEY]
        k.data.foreach_set('co',np.asarray(xyz,np.float32).ravel())
        b.data.update()
    def cancel(self,ctx):
        try:self.preview(self.x)
        finally:self.finish(ctx)
    def modal(self,ctx,event):
        try:
            if event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'}:
                self.cancel(ctx);return {'CANCELLED'}
            b=self.body;c=self.cache;r=self.rec
            mouse=(event.mouse_x-self.region.x,event.mouse_y-self.region.y)
            if event.type in {'WHEELUPMOUSE','WHEELDOWNMOUSE'}:
                r['radius']=float(np.clip(r['radius']*(1.15 if event.type=='WHEELUPMOUSE' else 1/1.15),.01,100))
            if event.type in {'X','Y','Z'} and event.value=='PRESS':
                self.axis=None if self.axis==event.type else event.type
                r['axis']=self.axis or ctx.scene.ck.free_axis
            if self.anchor is None:
                if event.type!='LEFTMOUSE' or event.value!='PRESS':return {'RUNNING_MODAL'}
                inv=b.matrix_world.inverted()
                origin=view3d_utils.region_2d_to_origin_3d(self.region,self.rv,mouse)
                ray=view3d_utils.region_2d_to_vector_3d(self.region,self.rv,mouse)
                hit,_,face_id,_=self.tree.ray_cast(inv@origin,(inv.to_3x3()@ray).normalized())
                if hit is None:return {'RUNNING_MODAL'}
                tri=np.asarray(c['triangles'][face_id])
                seed=int(tri[np.argmin(np.linalg.norm(self.x[tri]-np.array(hit),axis=1))])
                self.anchor=b.matrix_world@hit
                self.mouse=mouse;r['seeds']=[seed]
                self.view_points=self.x
                self.build_guides(freeform.weight_field(c,r,self.graph,lambda:mirror_mapping(b,c,c['d'])))
                self.area.tag_redraw()
                if r['mode']=='INFLATE':self.normals=freeform.vertex_normals(self.x,c['triangles'])
                return {'RUNNING_MODAL'}
            if event.type not in {'MOUSEMOVE','LEFTMOUSE','WHEELUPMOUSE','WHEELDOWNMOUSE','X','Y','Z'}:return {'RUNNING_MODAL'}
            dist=.1 if event.shift else 1.
            pos=view3d_utils.region_2d_to_location_3d(self.region,self.rv,mouse,self.anchor)
            move=np.array(b.matrix_world.inverted().to_3x3()@(pos-self.anchor))*dist
            mask=np.ones(3) if self.axis is None else np.eye(3)['XYZ'.index(self.axis)]
            r['move']=(move*mask).tolist()
            px=(mouse[0]-self.mouse[0])*dist
            r['push']=px*c['diag']*.00025
            r['angle']=float(np.clip(px*.007,-np.pi,np.pi))
            r['scale']=(mask*np.clip(px*.4,-95,300)).tolist()
            parts=freeform.weight_field(c,r,self.graph,lambda:mirror_mapping(b,c,c['d']))
            y=freeform.edit(c,self.x,r,parts,self.normals)
            if event.type=='LEFTMOUSE' and event.value=='RELEASE':
                self.preview(self.x)
                if np.max(np.abs(y-self.x))<1e-10:
                    self.finish(ctx);return {'CANCELLED'}
                free_replace(ctx,b,meta(b).get('free_layers',[])+[r])
                ctx.scene.ck.free_radius=r['radius']
                ctx.scene.ck.free_filter=''
                ctx.scene.ck.free_page=0
                self.finish(ctx)
                return {'FINISHED'}
            self.view_points=y
            if self.guide_radius!=r['radius']:self.build_guides(parts)
            self.preview(y)
            self.area.header_text_set(f"반경 {r['radius']:.3f}%  |  {self.axis or '자유'}  |  휠 반경 · Shift 미세 · 놓으면 검사 · Esc 취소")
            self.area.tag_redraw()
            return {'RUNNING_MODAL'}
        except Exception as e:
            self.cancel(ctx);self.report({'ERROR'},_i18n.display(str(e)));return {'CANCELLED'}


def draw_free(l,s,b,d):
    layers=d.get('free_layers',[])
    hidden=bool(layers and d.get('free_hidden'))
    if hidden:
        box=l.box()
        box.label(text=_i18n.display('변형 전 비교 중'),icon='HIDE_ON')
        box.operator('ck.free_compare',text=_i18n.display('편집으로 돌아가기'),icon='LOOP_BACK')
        return
    if d.get('basis_hash')==profile.HASH:
        row=l.row();row.scale_y=1.25
        row.operator('ck.character_design',text=_i18n.display('얼굴 프리셋 · 팔 길이'),icon='MOD_ARMATURE')
    box=l.box()
    box.label(text=_i18n.display('표면 조절'),icon='MOD_SMOOTH')
    row=box.row(align=True)
    row.prop(s,'free_mode',expand=True)
    if s.free_mode=='TWIST':box.prop(s,'free_axis',expand=True)
    box.prop(s,'free_radius',text=_i18n.display('반경 (%)'))
    row=box.row(align=True)
    row.prop(s,'free_mirror',toggle=True,icon='MOD_MIRROR')
    row.prop(s,'free_guides',toggle=True,icon='OVERLAY')
    row=box.row();row.scale_y=1.35
    row.operator('ck.free_drag',text=_i18n.display({'MOVE':'잡아 이동','INFLATE':'밀기 · 당기기','SCALE':'크기 조절','TWIST':'비틀기'}[s.free_mode]),icon='ORIENTATION_VIEW')
    box.label(text=_i18n.display('휠 반경 · Shift 미세 · Esc 취소'))
    advanced=fold(box,s,'ui_free_more',_i18n.display('정밀 설정 · 수치 입력'))
    if advanced:
        advanced.prop(s,'free_hard',slider=True)
        advanced.prop(s,'free_label')
        advanced.operator('ck.free_layer',text=_i18n.display('선택 정점으로 수치 조절'),icon='ADD').action='ADD'
        advanced.label(text=_i18n.display('이동 외 도구는 좌우로 드래그'))
        advanced.label(text=_i18n.display('X/Y/Z 축 고정 · 같은 키로 해제'))
    if active_shapes(b):box.operator('ck.free_key',icon='SHAPEKEY_DATA')
    if not layers:
        box.operator('ck.load_preset',text=_i18n.display('프리셋 불러오기'),icon='FILE_FOLDER')
        return
    stack=l.box()
    row=stack.row(align=True)
    row.label(text=_i18n.display(f"레이어 {sum(r['on'] for r in layers)} / {len(layers)}"))
    row.operator('ck.free_compare',text=_i18n.display('변형 전 보기'),icon='HIDE_OFF')
    if len(layers)>5 or s.free_filter:
        stack.prop(s,'free_filter',text=_i18n.display(''),icon='VIEWZOOM')
    kw=s.free_filter.strip().casefold()
    entries=[(i,r) for i,r in enumerate(layers) if kw in r['label'].casefold()]
    pages=max(1,(len(entries)+7)//8)
    page=pages if s.free_page==0 else min(pages,s.free_page)
    if pages>1:
        row=stack.row(align=True)
        row.operator('ck.layer_page',text=_i18n.display(''),icon='TRIA_LEFT').page=max(1,page-1)
        row.label(text=_i18n.display(f'{page} / {pages}'))
        row.operator('ck.layer_page',text=_i18n.display(''),icon='TRIA_RIGHT').page=0 if page+1>=pages else page+1
    if not entries:stack.label(text=_i18n.display('일치하는 레이어가 없습니다.'))
    for i,r in entries[8*(page-1):8*page]:
        row=stack.row(align=True)
        def button(action,icon,text='',enabled=True):
            cell=row.row(align=True);cell.enabled=enabled
            op=cell.operator('ck.free_layer',text=_i18n.display(text),icon=icon)
            op.action=action;op.index=i
        button('TOGGLE','HIDE_OFF' if r['on'] else 'HIDE_ON')
        if r['mode']=='PROFILE':
            row.operator('ck.character_design',text=_i18n.display(r['label']))
        else:
            button('EDIT','PREFERENCES',f"{r['label']}  {r['gain']:.0%}")
            button('UP','TRIA_UP',enabled=i>0)
            button('DOWN','TRIA_DOWN',enabled=i<len(layers)-1)
        button('REMOVE','X')
    row=stack.row(align=True)
    row.operator('ck.save_preset',text=_i18n.display('프리셋 저장'),icon='FILE_TICK')
    row.operator('ck.load_preset',text=_i18n.display('불러오기'),icon='FILE_FOLDER')
    stack.operator('ck.bake',text=_i18n.display('독립 메시 생성'),icon='MESH_DATA')
    if not d['controls']:stack.operator('ck.reset',text=_i18n.display('전체 초기화')).all=True


class CK_OT_layer_page(Operator):
    bl_idname='ck.layer_page';bl_label=_i18n.english('레이어 페이지 이동')
    page:IntProperty(min=0)
    def execute(self,ctx):
        ctx.scene.ck.free_page=self.page
        return {'FINISHED'}


class CK_OT_bake(SafeOp,Operator):
    bl_idname='ck.bake'; bl_label=_i18n.english('독립 캐릭터 메시 복제 확정'); bl_options={'REGISTER','UNDO'}
    keep_keys:BoolProperty(name=_i18n.english('기존 표정키 근사 유지'),default=True)
    def run(self,ctx):
        b=require_body(ctx); require_no_mixed_shapes(b)
        if meta(b).get('free_layers') and meta(b).get('free_hidden'):raise ValueError('전후 비교를 종료하고 확정하세요.')
        result=evaluate(b,ctx,True,False)
        if result is None:raise ValueError('Object Mode에서 확정하세요.')
        c=get_cache(b); d=c['d']; delta=result-c['base']
        coll=bpy.data.collections.new('Character_'+core.safe_name(ctx.scene.ck.kit_name)); ctx.scene.collection.children.link(coll)
        o=b.copy(); o.data=b.data.copy(); coll.objects.link(o); o.name=core.safe_name(ctx.scene.ck.kit_name)+'_Body'; o.parent=None; o.matrix_world=b.matrix_world.copy()
        if o.data.shape_keys==b.data.shape_keys: raise ValueError('독립 Shape Key 복제 실패')
        if self.keep_keys:
            sk=o.data.shape_keys
            for k in sk.key_blocks:
                if k.name in {KEY,REF_KEY}: continue
                a=np.empty(len(k.data)*3,dtype=np.float32); k.data.foreach_get('co',a)
                k.data.foreach_set('co',np.asarray(a.reshape(-1,3)+delta,dtype=np.float32).ravel()); k.value=0
            o.shape_key_remove(sk.key_blocks[KEY]);
            if sk.key_blocks.get(REF_KEY): o.shape_key_remove(sk.key_blocks[REF_KEY])
            o.data.update()
        else:
            o.shape_key_clear(); o.data.vertices.foreach_set('co',np.asarray(result,dtype=np.float32).ravel()); o.data.update()
        preview_name=o.get('ck_preview_subdiv_name','')
        if preview_name:
            preview=o.modifiers.get(preview_name)
            if preview and preview.type=='SUBSURF':o.modifiers.remove(preview)
            del o['ck_preview_subdiv_name']
        for k in (META,OWNER,CID,PID):
            if k in o: del o[k]
        for g in list(o.vertex_groups):
            if g.name==MASK or g.name in {v['group'] for v in d['controls'].values()}: o.vertex_groups.remove(g)
        # Copy rigid parts; for surface parts bake evaluated geometry in local coordinates.
        ctx.view_layer.update(); dg=ctx.evaluated_depsgraph_get()
        for pid,p in d['parts'].items():
            source=c['parts'][pid]; part=source.copy(); coll.objects.link(part)
            if p['mode'] in {'SURFACE','CURVE_FIT'}:
                part.data=bpy.data.meshes.new_from_object(source.evaluated_get(dg),preserve_all_data_layers=True,depsgraph=dg)
                for m in list(part.modifiers): part.modifiers.remove(m)
            else: part.data=source.data.copy()
            wm=source.matrix_world.copy(); part.parent=o; part.matrix_parent_inverse=Matrix.Identity(4); part.matrix_basis=o.matrix_world.inverted_safe() @ wm
            for k in (META,OWNER,CID,PID):
                if k in part: del part[k]
        activate(ctx,o)
        for part in coll.objects: part.select_set(True)
        self.report({'WARNING'},_i18n.display('독립 메시 생성 완료. 기존 표정키는 위치 델타 근사 유지, 본/웨이트·관통은 수동 검증 필요.'))

class CK_OT_open_library(SafeOp,Operator):
    bl_idname='ck.open_library'; bl_label=_i18n.english('라이브러리 폴더 열기')
    def run(self,ctx):
        p=root(ctx); p.mkdir(parents=True,exist_ok=True); bpy.ops.wm.path_open(filepath=str(p))

# ---- Facial precision tools -------------------------------------------------
REF_KEY='CK_REFERENCE'; CURVE_KEY='CK_PART_FIT'

def node_center(base,nodes,sid):
    node=nodes[sid]
    if node.get('center') is not None: return np.asarray(node['center'],float)
    if node.get('indices'): return np.asarray(base)[node['indices']].mean(0)
    return node_center(base,nodes,node['parent'])

def guide_object(b):
    return next((o for o in coll_for(b).objects if o.get(GUIDE) and o.get(OWNER)==b.get(OWNER)),None)

def update_socket_guide(b,c,result,selected=''):
    obj=guide_object(b)
    if not obj:return
    nodes=c['d'].get('sockets',{}); frames=face.socket_tree(c['base'],result,nodes); pts=[]; lines=[]; centers={}
    for sid in nodes:
        center=face.apply(node_center(c['base'],nodes,sid)[None],frames[sid])[0]
        centers[sid]=len(pts); pts.append(center.tolist()); size=c['diag']*(.004 if sid==selected else .0025)
        for axis in np.eye(3):
            i=len(pts); pts.extend([(center-axis*size).tolist(),(center+axis*size).tolist()]); lines.append((i,i+1))
    for sid,node in nodes.items():
        if node.get('parent'):lines.append((centers[sid],centers[node['parent']]))
    obj.data.clear_geometry(); obj.data.from_pydata(pts,lines,[]); obj.data.update()

class CK_OT_socket_guide(SafeOp,Operator):
    bl_idname='ck.socket_guide'; bl_label=_i18n.english('뷰포트 소켓 연결선 표시/숨김'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); obj=guide_object(b)
        if obj:
            mesh=obj.data; bpy.data.objects.remove(obj,do_unlink=True)
            if not mesh.users:bpy.data.meshes.remove(mesh)
            return
        c=get_cache(b); result=evaluate(b,ctx,True,False)
        mesh=bpy.data.meshes.new('CK Socket Graph'); obj=bpy.data.objects.new('CK Socket Graph',mesh); coll_for(b).objects.link(obj)
        obj[GUIDE]=True; obj[OWNER]=b[OWNER]; parent_local(obj,b,b,Matrix.Identity(4)); obj.hide_render=True; obj.hide_select=True; obj.show_in_front=True; obj.display_type='WIRE'
        update_socket_guide(b,c,c.get('visible',result),ctx.scene.ck.socket_id)

class CK_OT_socket_parent_candidate(SafeOp,Operator):
    bl_idname='ck.socket_parent_candidate'; bl_label=_i18n.english('부모 소켓 후보 지정'); bl_options={'REGISTER','UNDO'}
    socket:StringProperty()
    def run(self,ctx):
        b=require_body(ctx); socket_record(meta(b),self.socket); ctx.scene.ck.socket_parent_id=self.socket

class CK_OT_reparent_socket(SafeOp,Operator):
    bl_idname='ck.reparent_socket'; bl_label=_i18n.english('선택 소켓을 지정 부모에 연결'); bl_options={'REGISTER','UNDO'}
    clear:BoolProperty(default=False)
    def run(self,ctx):
        b=require_body(ctx); require_no_mixed_shapes(b); c=get_cache(b); d=meta(b); s=ctx.scene.ck; sid=s.socket_id; node=socket_record(d,sid)
        result=evaluate(b,ctx,True,False)
        if not np.allclose(result,c['base'],atol=c['diag']*1e-7,rtol=0): raise ValueError('계층 변경 전 모든 조작점을 초기화하세요.')
        parent=None if self.clear else s.socket_parent_id
        if parent:socket_record(d,parent)
        if not self.clear and not parent:raise ValueError('부모 후보를 먼저 지정하세요.')
        if not parent and node['mode']=='FOLLOW':raise ValueError('부모 전용 FOLLOW 소켓은 부모 없이 사용할 수 없습니다.')
        node['parent']=parent; face.socket_tree(c['base'],c['base'],d['sockets']); put(b,d); evaluate(b,ctx,True,False)

class CK_OT_unlink_socket(SafeOp,Operator):
    bl_idname='ck.unlink_socket'; bl_label=_i18n.english('선택 파츠의 계층 소켓 해제 (기존 소켓 복원)'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); pid=require_part(ctx,b,d); p=d['parts'][pid]
        if not p.get('socket'):raise ValueError('계층 소켓에 연결된 파츠를 선택하세요.')
        obj=objects_for(b,PID)[pid]; current=arr(local_matrix(obj,b)); result=evaluate(b,ctx,True,False); c=get_cache(b)
        p.pop('socket'); frame=socket_pose(c,c.get('visible',result),p);p['offset']=(np.linalg.inv(frame) @ current).tolist()
        put(b,d);evaluate(b,ctx,True,False)

def write_curve_key(obj,coords):
    if not obj.data.shape_keys: obj.shape_key_add(name='Basis',from_mix=False)
    sk=obj.data.shape_keys
    if not sk.use_relative: raise ValueError('굴곡 파츠는 Relative Shape Key만 지원합니다.')
    key=sk.key_blocks.get(CURVE_KEY) or obj.shape_key_add(name=CURVE_KEY,from_mix=False)
    key.relative_key=sk.reference_key; key.mute=False; key.data.foreach_set('co',np.asarray(coords,dtype=np.float32).ravel()); key.value=1.; obj.data.update()

def curve_transforms(b,c,result):
    plans=[]
    for pid,p in c['d']['parts'].items():
        if p['mode']!='CURVE_FIT': continue
        obj=c['parts'][pid]; binding=p['binding']
        if obj.data.shape_keys and not obj.data.shape_keys.use_relative: raise ValueError('굴곡 파츠의 Shape Key 방식 변경: '+p['label'])
        if len(obj.data.vertices)!=len(binding['triangles']) or topo(obj)!=p['part_topology'] or base_hash(basis(obj))!=p['part_basis']:
            raise ValueError('굴곡 파츠 토폴로지/Basis 변경: '+p['label'])
        body_points=face.surface_points(result,binding)
        if c['d'].get('reject_extreme',True) and p.get('fit_reference') is not None:
            e,_=edges_faces(obj); q=face.severe_quality(p['fit_reference'],body_points,e,[])
            if sum(q.values()): raise ValueError('굴곡 파츠 과도한 변형: '+p['label'])
        coords=face.apply(body_points,np.linalg.inv(arr(local_matrix(obj,b))))
        if not np.isfinite(coords).all(): raise ValueError('굴곡 피팅 좌표 오류')
        plans.append((obj,coords))
    return plans

def selected_vertices(ctx,b):
    if b.mode=='EDIT':
        if ctx.object!=b: raise ValueError('마스터 Edit Mode를 활성화하세요.')
        bpy.ops.object.mode_set(mode='OBJECT')
    if b.mode!='OBJECT': raise ValueError('Object/Edit Mode에서 실행하세요.')
    return [v.index for v in b.data.vertices if v.select and not v.hide]

def socket_record(d,sid):
    if sid not in d.get('sockets',{}): raise ValueError('소켓을 먼저 선택하세요.')
    return d['sockets'][sid]

class CK_OT_clip_region(SafeOp,Operator):
    bl_idname='ck.clip_region'; bl_label=_i18n.english('선택 영역에 웨이트 제한'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); cid=require_control(ctx,b,d); ids=selected_vertices(ctx,b); c=get_cache(b)
        if not ids: raise ValueError('Edit Mode에서 변형 허용 영역을 선택하세요.')
        mask=np.zeros(len(c['base']),bool); mask[ids]=True
        name=d['controls'][cid]['group']; w=face.clip_region(weight_array(b,name),c['base'],c['edges'],mask,c['diag']*ctx.scene.ck.patch_feather/100)
        if not np.any(w>1e-6): raise ValueError('선택 영역과 기존 웨이트가 겹치지 않습니다.')
        write_weights(b,name,w);d['controls'][cid]['weight_source']='PATCH';put(b,d)
        if ctx.scene.ck.mirror_paint and d['controls'][cid].get('pair'): sync_weights(b,cid)
        evaluate(b,ctx,True,False)

class CK_OT_volume_patch(SafeOp,Operator):
    bl_idname='ck.volume_patch'; bl_label=_i18n.english('선택 영역으로 독립 볼륨 등록'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); s=ctx.scene.ck; ids=selected_vertices(ctx,b); c=get_cache(b); d=meta(b)
        if any(not np.allclose(arr(local_matrix(o,b)),np.array(d['controls'][i]['rest']),atol=1e-6) for i,o in c['handles'].items()): raise ValueError('전체 초기화 후 볼륨을 등록하세요.')
        label,paired,_=volume.SPECS[s.volume_region]; side={'POS':1,'NEG':-1,'CENTER':0}[s.volume_side] if paired else 0
        if paired and not side: raise ValueError('좌우 볼륨은 +X 또는 -X를 선택하세요. 중앙 볼륨은 흉골/흉곽 등으로 등록하세요.')
        if s.volume_region=='CUSTOM_VOLUME': label=s.custom_name.strip() or label
        diag=c['diag']; a=c['base']; feather=diag*s.volume_midline/100
        point,w=volume.selection_patch(a,ids,d['plane'],side,diag*s.volume_pivot_y/100,diag*s.volume_pivot_z/100,diag*s.volume_pivot_x/100)
        w=face.clip_region(w,a,c['edges'],w>0,diag*s.volume_feather/100)
        w=volume.restrict_weights(a,w,d['plane'],side,feather)
        if not np.any(w>1e-4): raise ValueError('영향 영역이 비었습니다. 선택 또는 감쇠 폭을 수정하세요.')
        pair=bool(side and s.volume_pair); other_w=None
        if pair:
            mapping=mirror_mapping(b,c,d); other_w=volume.restrict_weights(a,core.mirrored_weights(w,mapping),d['plane'],-side,feather)
            matched=float(w[mapping>=0].sum()/w.sum())
            if matched<.95: raise ValueError(f'대칭 웨이트 대응률 {matched:.1%}. 대칭 허용 오차를 검토하거나 반대편을 따로 등록하세요.')
        token=uid(); cid=new_control(b,d,label,point,w,'.L' if side>0 else '.R' if side<0 else '', 'VOLUME',token)
        d['controls'][cid].update(volume_side=side,volume_feather=feather,volume_region=s.volume_region,weight_source='PATCH')
        if pair:
            other=point.copy();other[0]=2*d['plane']-other[0]
            pid=new_control(b,d,label,other,other_w,'.R' if side>0 else '.L','VOLUME',token)
            d['controls'][pid].update(volume_side=-side,volume_feather=feather,volume_region=s.volume_region,pair=cid,weight_source='PATCH');d['controls'][cid]['pair']=pid
        if s.volume_independent: s.mirror_move=False; s.mirror_paint=False
        put(b,d);select_control(ctx,b,cid);evaluate(b,ctx,True,False)

class CK_OT_face_radius(SafeOp,Operator):
    bl_idname='ck.face_radius'; bl_label=_i18n.english('얼굴 부위별 권장 반경'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        s=ctx.scene.ck
        sizes={'ORBIT':3.,'EYE_IN':1.1,'EYE_OUT':1.1,'EYE_UP':1.2,'EYE_LOW':1.2,'BROW':1.8,'BROW_IN':1.,'BROW_OUT':1.,'BROW_ARCH':1.3,'NOSE_ROOT':1.6,'NOSE_BRIDGE':1.8,'NOSE':1.5,'NOSTRIL':.9,'NOSE_WING':1.2,'COLUMELLA':.7,'PHILTRUM':1.1,'MOUTH_CENTER':2.5,'MOUTH':1.5,'LIP':1.1,'LIP_UP':.9,'LIP_LOW':.9,'LIP_BOW':.65,'LIP_EDGE':.8,'CHIN_CREASE':1.2,'CHIN':3.,'JAW':3.5,'JAW_HINGE':4.,'CHEEK':3.5,'CHEEK_PAD':3.,'NASOLABIAL':1.3,'TEMPLE':3.,'FOREHEAD':3.,'EYE_BAG':1.3}
        if s.region in volume.SPECS:
            s.radius=volume.SPECS[s.region][2]; s.hardness=.15; s.kind='VOLUME'; return
        if s.region not in sizes: raise ValueError('얼굴 또는 볼륨 부위를 선택하세요.')
        s.radius=sizes[s.region]; s.hardness=.15
        if s.region in {'ORBIT','MOUTH_CENTER'}: s.kind='SCALE'
        elif s.region=='JAW_HINGE': s.kind='FREE'
        else: s.kind='SURFACE'

class CK_OT_add_socket(SafeOp,Operator):
    bl_idname='ck.add_socket'; bl_label=_i18n.english('선택 정점으로 계층 소켓 등록'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); s=ctx.scene.ck; d=meta(b); ids=selected_vertices(ctx,b); c=get_cache(b)
        parent=s.socket_id if s.socket_child else None
        if parent: socket_record(d,parent)
        if s.socket_child and not parent: raise ValueError('부모 소켓을 먼저 선택하세요.')
        if s.socket_mode!='FOLLOW' and not 3<=len(ids)<=256: raise ValueError('분산된 정점 3~256개를 선택하세요.')
        if s.socket_mode=='FOLLOW' and not parent: raise ValueError('FOLLOW 모드는 부모가 필요합니다.')
        sid=uid(); nodes=d.setdefault('sockets',{}); label=s.socket_name.strip()
        if not label: raise ValueError('소켓 이름을 입력하세요.')
        if any(v['label']==label for v in nodes.values()): raise ValueError('같은 이름의 소켓이 있습니다.')
        center=(c['base'][ids].mean(0) if 0<len(ids)<=256 else node_center(c['base'],nodes,parent))
        nodes[sid]={'label':label,'parent':parent,'mode':s.socket_mode,'indices':ids if s.socket_mode!='FOLLOW' else [],'center':center.tolist(),'pair':None}
        face.socket_tree(c['base'],c['base'],nodes)
        result=evaluate(b,ctx,True,False); face.socket_tree(c['base'],c.get('visible',result),nodes)
        put(b,d); s.socket_id=sid; evaluate(b,ctx,True,False)

class CK_OT_select_socket(SafeOp,Operator):
    bl_idname='ck.select_socket'; bl_label=_i18n.english('소켓 선택'); bl_options={'REGISTER','UNDO'}
    socket:StringProperty()
    def run(self,ctx):
        b=require_body(ctx); socket_record(meta(b),self.socket); ctx.scene.ck.socket_id=self.socket
        c=get_cache(b); update_socket_guide(b,c,c.get('visible',c['result']),self.socket)

class CK_OT_socket_anchors(SafeOp,Operator):
    bl_idname='ck.socket_anchors'; bl_label=_i18n.english('소켓 기준점 확인 (Edit Mode)'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); node=socket_record(d,ctx.scene.ck.socket_id)
        while node['mode']=='FOLLOW': node=socket_record(d,node['parent'])
        activate(ctx,b); ids=set(node['indices'])
        for v in b.data.vertices: v.select=v.index in ids
        bpy.ops.object.mode_set(mode='EDIT')

class CK_OT_mirror_socket(SafeOp,Operator):
    bl_idname='ck.mirror_socket'; bl_label=_i18n.english('선택 소켓 좌우 대칭 복제'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); s=ctx.scene.ck; d=meta(b); c=get_cache(b); sid=s.socket_id; node=socket_record(d,sid); nodes=d['sockets']
        if node.get('pair'): raise ValueError('이미 대칭 쌍이 있습니다.')
        parent=node.get('parent')
        if parent:
            parent_node=nodes[parent]
            if parent_node.get('pair'): parent=parent_node['pair']
            else:
                p=parent_node
                while p['mode']=='FOLLOW': p=nodes[p['parent']]
                center=c['base'][p['indices']].mean(0)
                if abs(center[0]-d['plane'])>c['diag']*.002: raise ValueError('부모 소켓을 먼저 대칭 복제하세요.')
        mapping=mirror_mapping(b,c,d); ids=[int(mapping[i]) for i in node['indices']]
        if any(i<0 for i in ids) or len(ids)!=len(set(ids)): raise ValueError('대칭 대응 정점 누락')
        new=uid(); center=node_center(c['base'],nodes,sid).copy(); center[0]=2*d['plane']-center[0]
        nodes[new]=dict(node,label=node['label']+'_Mirror',parent=parent,indices=ids,center=center.tolist(),pair=sid); node['pair']=new
        face.socket_tree(c['base'],c['base'],nodes); result=evaluate(b,ctx,True,False); face.socket_tree(c['base'],c.get('visible',result),nodes)
        put(b,d); s.socket_id=new; evaluate(b,ctx,True,False)

class CK_OT_link_socket(SafeOp,Operator):
    bl_idname='ck.link_socket'; bl_label=_i18n.english('선택 파츠를 선택 소켓에 연결 (현재 위치 유지)'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); sid=ctx.scene.ck.socket_id; node=socket_record(d,sid); pid=require_part(ctx,b,d); p=d['parts'][pid]
        if p['mode'] in {'SURFACE','CURVE_FIT'}: raise ValueError('표면 파츠에는 별도 피팅을 사용하세요.')
        o=objects_for(b,PID)[pid]; current=arr(local_matrix(o,b)); result=evaluate(b,ctx,True,False); c=get_cache(b)
        frame=face.socket_tree(c['base'],c.get('visible',result),d['sockets'])[sid]
        p['socket']=sid; p['offset']=(np.linalg.inv(frame) @ current).tolist()
        # Preserve legacy index/mode data for explicit eye-clearance and fallback.
        put(b,d); evaluate(b,ctx,True,False); activate(ctx,o)

class CK_OT_remove_socket(SafeOp,Operator):
    bl_idname='ck.remove_socket'; bl_label=_i18n.english('선택 소켓 삭제 (참조 없을 때만)'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); d=meta(b); sid=ctx.scene.ck.socket_id; node=socket_record(d,sid); nodes=d['sockets']
        if any(n.get('parent')==sid for n in nodes.values()) or any(p.get('socket')==sid for p in d['parts'].values()): raise ValueError('하위 소켓 또는 연결된 파츠를 먼저 해제/재등록하세요.')
        if node.get('pair') in nodes: nodes[node['pair']]['pair']=None
        del nodes[sid]; ctx.scene.ck.socket_id=''; put(b,d); evaluate(b,ctx,True,False)

class CK_OT_fit_curve(SafeOp,Operator):
    bl_idname='ck.fit_curve'; bl_label=_i18n.english('선택 얼굴 영역에 파츠 굴곡 피팅'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); s=ctx.scene.ck; d=meta(b); pid=require_part(ctx,b,d); p=d['parts'][pid]; obj=objects_for(b,PID)[pid]
        ids=set(selected_vertices(ctx,b)); c=get_cache(b)
        if obj.data.shape_keys and (not obj.data.shape_keys.use_relative or any(k.name !=obj.data.shape_keys.reference_key.name and not (k.name==CURVE_KEY and p['mode']=='CURVE_FIT') for k in obj.data.shape_keys.key_blocks)): raise ValueError('굴곡 피팅 파츠는 다른 Shape Key가 없는 메시로 등록하세요.')
        if any(m.name!='CK_Surface' for m in obj.modifiers): raise ValueError('굴곡 피팅 파츠의 다른 Modifier를 먼저 적용하거나 제거하세요.')
        desired=arr(local_matrix(obj,b)); key=obj.data.shape_keys.key_blocks.get(CURVE_KEY) if obj.data.shape_keys else None
        if key and p['mode']=='CURVE_FIT':
            a=np.empty(len(key.data)*3,np.float32); key.data.foreach_get('co',a); a=a.reshape(-1,3)
        else: a=basis(obj)
        if any(abs(k.value)>1e-6 and not k.mute for k in b.data.shape_keys.key_blocks if k.name not in {KEY,b.data.shape_keys.reference_key.name}): raise ValueError('굴곡 피팅 전 다른 몸체 Shape Key 값을 0으로 설정하세요.')
        result=evaluate(b,ctx,True,False)
        b.data.calc_loop_triangles(); triangles=[tuple(t.vertices) for t in b.data.loop_triangles if all(i in ids for i in t.vertices)]
        if not triangles: raise ValueError('눈썹이 놓일 얼굴 표면의 면을 Edit Mode에서 선택하세요.')
        # Restrict nearest point search to the selected patch to avoid opposite eyelid/side.
        tree=BVHTree.FromPolygons([Vector(v) for v in result],triangles,all_triangles=True)
        points=face.apply(a,desired); nearest=[tree.find_nearest(Vector(v)) for v in points]
        if not nearest or any(q[2] is None or q[3]>c['diag']*s.curve_range/100 for q in nearest): raise ValueError('선택 표면에서 너무 멀리 떨어진 파츠 정점이 있습니다. 위치/거리 제한을 조정하세요.')
        tri=[triangles[q[2]] for q in nearest]; close=[tuple(q[0]) for q in nearest]
        binding=face.bind_surface(points,result,tri,close,c['diag']*s.curve_gap/100,s.curve_strength,s.curve_depth,normal_triangles=triangles)
        fitted=face.surface_points(result,binding); face.surface_points(c['base'],binding)
        ep,_=edges_faces(obj); q=core.quality(points,fitted,ep)
        if q['short_edges'] or q['long_edges']: raise ValueError('피팅 시 과도한 엣지 왜곡. 영역/거리/밀착 강도를 조정하세요.')
        coords=face.apply(fitted,np.linalg.inv(desired)); old=dict(p)
        p.update(mode='CURVE_FIT',binding=binding,part_topology=topo(obj),part_basis=base_hash(basis(obj)),fit_reference=fitted.tolist()); p.pop('socket',None)
        # Mutate after the expensive checks. Existing Blender undo covers changes.
        mod=obj.modifiers.get('CK_Surface')
        if mod: obj.modifiers.remove(mod)
        set_local(obj,b,desired); write_curve_key(obj,coords); put(b,d); evaluate(b,ctx,True,False); activate(ctx,obj)

class CK_OT_shape_reference(SafeOp,Operator):
    bl_idname='ck.shape_reference'; bl_label=_i18n.english('현재 중립/표정 기준 스냅샷 저장'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); require_no_mixed_shapes(b)
        if meta(b).get('free_layers') and meta(b).get('free_hidden'):raise ValueError('전후 비교를 종료하고 확정하세요.')
        result=evaluate(b,ctx,True,False)
        if result is None: raise ValueError('Object Mode에서 실행하세요.')
        key=b.data.shape_keys.key_blocks.get(REF_KEY) or b.shape_key_add(name=REF_KEY,from_mix=False)
        key.relative_key=b.data.shape_keys.reference_key; key.data.foreach_set('co',np.asarray(result,np.float32).ravel()); key.value=0; key.mute=True; b.data.update()

class CK_OT_capture_shape(SafeOp,Operator):
    bl_idname='ck.capture_shape'; bl_label=_i18n.english('현재 조작값을 표준 Shape Key로 저장'); bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx); require_no_mixed_shapes(b); s=ctx.scene.ck; name=s.shape_name.strip()
        if not name or name.startswith('CK_') or name==b.data.shape_keys.reference_key.name: raise ValueError('예약되지 않은 쉐이프키 이름을 입력하세요.')
        if b.data.shape_keys.key_blocks.get(name): raise ValueError('이미 같은 이름의 쉐이프키가 있습니다.')
        result=evaluate(b,ctx,True,False)
        if result is None: raise ValueError('Object Mode에서 실행하세요.')
        a=basis(b); ref=None
        if s.shape_delta:
            k=b.data.shape_keys.key_blocks.get(REF_KEY)
            if not k: raise ValueError('먼저 기준 스냅샷을 저장하세요.')
            ref=np.empty(len(k.data)*3,np.float32); k.data.foreach_get('co',ref); ref=ref.reshape(-1,3)
        coords=face.shape_coordinates(a,result,ref); key=b.shape_key_add(name=name,from_mix=False); key.relative_key=b.data.shape_keys.reference_key
        key.data.foreach_set('co',np.asarray(coords,np.float32).ravel()); key.value=0; b.data.update()
        if s.shape_reset and not s.shape_delta:
            try:
                if bpy.ops.ck.reset('EXEC_DEFAULT',all=True)!={'FINISHED'}:raise ValueError('조작점 초기화 실패')
            except Exception as exc:
                self.report({'WARNING'},_i18n.display('Shape Key는 저장했지만 초기화에 실패했습니다: '+str(exc)))
        self.report({'INFO'},_i18n.display('몸체 Shape Key 저장 (값 0). 파츠는 별도이며, 스냅샷 차이 모드는 현재 조작점 유지.'))


# ---- Editable master and additional controls --------------------------------
def neutral_controls(b,d,h):
    if b.mode!='OBJECT':raise ValueError('먼저 Object Mode로 전환하세요.')
    if set(h)!=set(d['controls']):raise ValueError('조작점 데이터 누락.')
    if any(not np.allclose(arr(local_matrix(o,b)),np.asarray(d['controls'][i]['rest']),atol=1e-6) for i,o in h.items()):
        raise ValueError('변형을 초기화한 중립 상태에서 실행하세요.')
    require_no_mixed_shapes(b)

EDIT_SNAPSHOT='ck_edit_basis_snapshot'
def edit_snapshot(b):
    attr=b.data.attributes.get(EDIT_SNAPSHOT)
    if not attr or attr.domain!='POINT' or attr.data_type!='FLOAT_VECTOR' or len(attr.data)!=len(b.data.vertices):return None
    data=np.empty(len(attr.data)*3,np.float32);attr.data.foreach_get('vector',data)
    return data.reshape(-1,3).astype(float)

def clear_edit_snapshot(b):
    attr=b.data.attributes.get(EDIT_SNAPSHOT)
    if attr:b.data.attributes.remove(attr)

def edit_body(ctx):
    b=ctx.scene.ck.edit_owner or require_body(ctx)
    if ctx.object==b and b.mode=='EDIT':bpy.ops.object.mode_set(mode='OBJECT')
    if b.mode!='OBJECT':raise ValueError('Object Mode에서 실행하세요.')
    return b

class CK_OT_center_plane(SafeOp,Operator):
    bl_idname='ck.center_plane';bl_label=_i18n.english('중심선 위치 적용');bl_options={'REGISTER','UNDO'}
    automatic:BoolProperty(default=False)
    def run(self,ctx):
        b=require_body(ctx);d=meta(b);s=ctx.scene.ck;c=get_cache(b)
        if d['controls']:raise ValueError('기준점 등록 후에는 중심선을 변경할 수 없습니다.')
        value=float((c['base'][:,0].min()+c['base'][:,0].max())*.5) if self.automatic else float(s.plane)
        if not np.isfinite(value):raise ValueError('중심선 좌표가 유효하지 않습니다.')
        d['plane']=value;s.plane=value;put(b,d);WIZ_GEOM.pop(b.as_pointer(),None)

class CK_OT_edit_master(SafeOp,Operator):
    bl_idname='ck.edit_master';bl_label=_i18n.english('마스터 Basis 편집 시작');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx);d=meta(b);neutral_controls(b,d,objects_for(b,CID))
        c=get_cache(b)
        if d.get('free_layers'):raise ValueError('자유 변형 프리셋을 저장하고 전체 초기화 후 Basis를 편집하세요.')
        # Preserve the verified neutral preview as a relocation reference.
        if evaluate(b,ctx,True,False) is None:raise ValueError('중립 미리보기 갱신 실패')
        # Basis editing can propagate into other shape keys, so retain an
        # independent point-domain attribute before entering Edit Mode.
        clear_edit_snapshot(b)
        attr=b.data.attributes.new(name=EDIT_SNAPSHOT,type='FLOAT_VECTOR',domain='POINT')
        attr.data.foreach_set('vector',np.asarray(c['base'],np.float32).ravel())
        s=ctx.scene.ck;s.edit_saved_live=s.live;s.live=False;s.edit_owner=b
        sk=b.data.shape_keys;preview=sk.key_blocks[KEY];old_value=preview.value
        old_index=b.active_shape_key_index;old_only=b.show_only_shape_key
        try:
            activate(ctx,b);preview.value=0
            b.active_shape_key_index=list(sk.key_blocks).index(sk.reference_key)
            b.show_only_shape_key=False
            bpy.ops.object.mode_set(mode='EDIT')
        except Exception:
            s.live=s.edit_saved_live;s.edit_owner=None;preview.value=old_value
            b.active_shape_key_index=old_index;b.show_only_shape_key=old_only
            clear_edit_snapshot(b);raise

class CK_OT_rebase_master(SafeOp,Operator):
    bl_idname='ck.rebase_master';bl_label=_i18n.english('수정한 Basis를 새 기준으로 적용');bl_options={'REGISTER','UNDO'}
    edit_safe=True
    def invoke(self,ctx,event):return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        global LAST_ERROR
        b=edit_body(ctx);s=ctx.scene.ck;d=meta(b);h=objects_for(b,CID)
        neutral_controls(b,d,h)
        new=basis(b);newtop=topo(b);changed=newtop!=d['topology']
        if not len(new) or not np.isfinite(new).all():raise ValueError('유효한 Basis가 아닙니다.')
        if changed and (d['controls'] or d['parts'] or d.get('sockets')):
            raise ValueError('정점 연결 구조가 달라졌습니다. 일반 메시로 분리 후 새로 등록하세요. 기존 점·웨이트는 보존됩니다.')
        if d['parts'] or d.get('sockets'):
            if base_hash(new)!=d['basis_hash']:raise ValueError('파츠·소켓이 연결된 마스터는 안전한 자동 재기준화 대상이 아닙니다. 일반 메시 복사 또는 연결 해제 후 다시 시도하세요.')
        sk=b.data.shape_keys
        preview=sk.key_blocks.get(KEY) if sk else None
        old_coords=key_coords(preview) if preview else None
        old_value=preview.value if preview else 0.
        reference=edit_snapshot(b)
        if reference is None or reference.shape!=new.shape or base_hash(reference)!=d['basis_hash']:
            reference=old_coords
        reference_ok=reference is not None and reference.shape==new.shape and base_hash(reference)==d['basis_hash']
        if h and base_hash(new)!=d['basis_hash'] and not reference_ok:
            self.report({'WARNING'},_i18n.display('이전 좌표 스냅샷이 없어 기준점 위치는 유지합니다. 수정한 모델에서 위치를 재확인하세요.'))
        before=b[META];matrices={i:matlist(local_matrix(o,b)) for i,o in h.items()}
        next_rest={}
        for cid,info in d['controls'].items():
            m=np.array(info['rest'],float)
            if reference_ok:
                m[:3,3]=landmark_weights.relocate(reference,new,m[:3,3],weight_array(b,info['group']))
            if wizard.centered(region_of(info)):m[0,3]=d['plane']
            side=info.get('volume_side') or info.get('weight_side',0)
            if side and side*(m[0,3]-d['plane'])<=0:raise ValueError('새 기준에서 좌우 피벗이 중앙선을 넘었습니다. 수정량을 줄이세요.')
            next_rest[cid]=m.tolist()
        try:
            for cid,m in next_rest.items():d['controls'][cid]['rest']=m
            for cid in sorted(h,key=lambda k:core.depths(d['controls'])[k]):set_local(h[cid],b,next_rest[cid])
            d.update(topology=newtop,basis_hash=base_hash(new))
            if d['basis_hash']!=json.loads(before)['basis_hash'] or changed:d['template']=uid()
            put(b,d);WIZ_GEOM.pop(b.as_pointer(),None)
            if evaluate(b,ctx,True,False) is None:raise ValueError('새 기준 평가 실패')
        except Exception:
            b[META]=before;prior=json.loads(before)
            for cid in sorted(h,key=lambda k:core.depths(prior['controls'])[k]):set_local(h[cid],b,matrices[cid])
            if preview and old_coords is not None:
                preview.data.foreach_set('co',np.asarray(old_coords,np.float32).ravel());preview.value=old_value;b.data.update()
            invalidate(b);raise
        clear_edit_snapshot(b)
        if s.edit_owner==b:s.live=s.edit_saved_live;s.edit_owner=None
        LAST_ERROR='';s.body=b;activate(ctx,b)
        if sk and sk.key_blocks.get(REF_KEY):self.report({'WARNING'},_i18n.display('기존 표정 스냅샷은 이전 기준입니다. 다시 저장하세요.'))
        if sk and len(sk.key_blocks)>2:self.report({'WARNING'},_i18n.display('기존 표정키는 보존했습니다. 수정 후 표정 변형을 확인하세요.'))

class CK_OT_clean_copy(SafeOp,Operator):
    bl_idname='ck.clean_copy';bl_label=_i18n.english('수정된 Basis 일반 메시로 복제');bl_options={'REGISTER','UNDO'}
    edit_safe=True
    def run(self,ctx):
        b=edit_body(ctx);d=meta(b);s=ctx.scene.ck
        sk=b.data.shape_keys
        if sk and any(k.name not in {KEY,REF_KEY,sk.reference_key.name} and k.relative_key and k.relative_key.name in {KEY,REF_KEY} for k in sk.key_blocks):
            raise ValueError('CK 전용 키를 참조하는 일반 Shape Key가 있습니다. 상대 기준을 먼저 정리하세요.')
        n=None;data=None
        try:
            n=b.copy();data=b.data.copy();n.data=data;ctx.scene.collection.objects.link(n)
            n.name=b.name+'_Clean';n.parent=None;n.matrix_world=b.matrix_world.copy()
            clean_basis=basis(b).copy()
            if data.shape_keys:
                if data.shape_keys==b.data.shape_keys:raise ValueError('독립 Shape Key 복제 실패')
                for name in (KEY,REF_KEY):
                    k=data.shape_keys.key_blocks.get(name)
                    if k:n.shape_key_remove(k)
                if data.shape_keys and len(data.shape_keys.key_blocks)==1:
                    n.shape_key_clear()
                    data.vertices.foreach_set('co',np.asarray(clean_basis,np.float32).ravel());data.update()
            groups={v['group'] for v in d['controls'].values()}
            for vg in list(n.vertex_groups):
                if vg.name==MASK or vg.name in groups:n.vertex_groups.remove(vg)
            name=n.get('ck_preview_subdiv_name','');m=n.modifiers.get(name)
            if m and m.type=='SUBSURF':n.modifiers.remove(m)
            for k in (META,OWNER,CID,PID,'ck_preview_subdiv_name',WIZ_SELECT):
                if k in n:del n[k]
            clear_edit_snapshot(n)
            n.hide_select=False;n.show_only_shape_key=False
            activate(ctx,n)
        except Exception:
            if n:bpy.data.objects.remove(n,do_unlink=True)
            if data and data.users==0:bpy.data.meshes.remove(data)
            raise
        # Keep the old master untouched, and do not resume evaluation of an invalid basis.
        s.edit_owner=None;s.live=False;s.body=None
        self.report({'INFO'},_i18n.display('일반 메시 복제 완료. 기존 마스터 및 연결 파츠는 원래 컬렉션에 보존됩니다.'))

def remove_controls(b,ids):
    d=meta(b);h=objects_for(b,CID);ids=set(ids)
    if not ids or not ids<=set(d['controls']) or not ids<=set(h):raise ValueError('삭제할 기준점이 없습니다.')
    if any(v.get('parent') in ids for i,v in d['controls'].items() if i not in ids):
        raise ValueError('하위 기준점의 부모 연결을 먼저 해제하세요.')
    groups={d['controls'][i]['group'] for i in ids}
    if b.data.shape_keys and any(k.vertex_group in groups for k in b.data.shape_keys.key_blocks):
        raise ValueError('Shape Key에서 참조하는 웨이트 그룹이 있습니다.')
    levels=core.depths(d['controls'])
    for i in sorted(ids,key=lambda k:levels[k],reverse=True):
        p=d['controls'][i].get('pair')
        if p in d['controls'] and p not in ids:d['controls'][p]['pair']=None
        g=b.vertex_groups.get(d['controls'][i]['group'])
        if g:b.vertex_groups.remove(g)
        bpy.data.objects.remove(h[i],do_unlink=True);del d['controls'][i]
    for v in d['controls'].values():
        if 'detail_anchors' in v:v['detail_anchors']=[k for k in v['detail_anchors'] if k in d['controls']]
    put(b,d)

def point_from_cursor(ctx,b):
    return np.array(b.matrix_world.inverted_safe() @ ctx.scene.cursor.location,dtype=float)

def regenerate_control_weights(b,c,cid,point,radius,hardness,adaptive,arm_enabled=True,body_enabled=True,methods=None):
    d=c['d'];info=d['controls'][cid];base=c['base']
    region=region_of(info)
    if methods is not None and region in arm_support.REGIONS|body_chain.REGIONS:methods[cid]='LOCAL'
    if adaptive and arm_enabled and region in arm_support.REGIONS:
        w=arm_mask(c,region,point,radius,d['plane'])
        if w is not None:
            if methods is not None:methods[cid]='ARM_CHAIN'
            return w
        if info.get('weight_method')=='ARM_CHAIN':
            raise ValueError('기존 팔 체인 범위를 찾지 못했습니다. 피벗 위치를 확인하세요.')
    if adaptive and body_enabled and region in body_chain.REGIONS:
        w=body_chain_mask(c,region,point,d['plane'])
        if w is not None:
            if methods is not None:methods[cid]='BODY_CHAIN'
            return w
        if info.get('weight_method')=='BODY_CHAIN':
            raise ValueError('기존 목·하체 체인 범위를 찾지 못했습니다. 피벗 위치를 확인하세요.')
    side=info.get('volume_side') or info.get('weight_side',0)
    if adaptive and not side and info.get('pair') and not wizard.centered(region_of(info)):
        dx=point[0]-d['plane']
        if abs(dx)>c['diag']*.0001:side=1 if dx>0 else -1
    feather=info.get('volume_feather') or max(c['diag']*.002,c['diag']*radius/100*.16)
    ids=np.flatnonzero(side*(base[:,0]-d['plane'])>0) if side else np.arange(len(base))
    if not len(ids):raise ValueError('해당 영역에 정점이 없습니다.')
    seed=int(ids[np.argmin(np.linalg.norm(base[ids]-point,axis=1))]);seeds=[seed]
    if wizard.centered(region_of(info)) or (info.get('detail_key') and not side):
        opposite=mirror_mapping(b,c,d)[seed]
        if opposite>=0 and opposite!=seed:seeds.append(int(opposite))
    scale=info.get('detail_face_scale')
    if scale:feather=max(scale*.004,c['diag']*radius/100*.4)
    w,_=local_weights(c,seeds,radius,hardness,adaptive,side,d['plane'],feather,scale)
    return w

class CK_OT_repair_arm_weights(SafeOp,Operator):
    bl_idname='ck.repair_arm_weights';bl_label=_i18n.english('팔 기준점·전체 웨이트 보정');bl_options={'REGISTER','UNDO'}
    keep_pivots:BoolProperty(name=_i18n.english('기존 피벗 위치 유지'),default=False)
    def invoke(self,ctx,event):return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=meta(b);s=ctx.scene.ck;h=c['handles']
        neutral_controls(b,d,h)
        plans={};rests={};skipped=0
        for cid,info in d['controls'].items():
            region=region_of(info)
            if region not in arm_support.REGIONS or info.get('weight_source')!='AUTO':continue
            point=np.asarray(info['rest'],float)[:3,3]
            dx=point[0]-d['plane']
            if abs(dx)<c['diag']*.0001:continue
            profile=arm_profile(c,d['plane'],1 if dx>0 else -1)
            if profile is None:skipped+=1;continue
            new=point.copy() if self.keep_pivots else arm_support.pivot(profile,region)
            radius=float(info.get('weight_radius_pct',wizard.SPECS[region][6]))
            w=arm_mask(c,region,new,radius,d['plane'])
            if w is None:skipped+=1;continue
            mat=np.asarray(info['rest'],float).copy();mat[:3,3]=new
            plans[cid]=w;rests[cid]=mat
        if not plans:raise ValueError('자동 보정 가능한 T/A자 팔이 없습니다. 수동 피벗·영역 선택을 사용하세요.')
        before=b[META];snapshot=weight_arrays(b,[d['controls'][i]['group'] for i in plans]);previous={i:snapshot[d['controls'][i]['group']] for i in plans}
        previous_m={i:local_matrix(o,b).copy() for i,o in h.items()}
        levels=core.depths(d['controls'])
        try:
            for i,w in plans.items():
                write_weights(b,d['controls'][i]['group'],w)
                d['controls'][i]['rest']=rests[i].tolist()
                d['controls'][i]['weight_method']='ARM_CHAIN'
            # Preserve unrelated child rest positions.
            for i in sorted(h,key=lambda k:levels[k]):set_local(h[i],b,d['controls'][i]['rest'])
            put(b,d)
            if evaluate(b,ctx,True,False) is None:raise ValueError('팔 보정 갱신 실패')
        except Exception:
            for i,w in previous.items():write_weights(b,d['controls'][i]['group'],w)
            for i in sorted(h,key=lambda k:levels[k]):set_local(h[i],b,previous_m[i])
            b[META]=before;invalidate(b);raise
        self.report({'WARNING'} if skipped else {'INFO'},_i18n.display(f'{len(plans)}개 자동 팔 웨이트 보정 / {skipped}개 추정 불가로 유지. 수동 그룹 유지.'))

class CK_OT_rebuild_weights(SafeOp,Operator):
    bl_idname='ck.rebuild_weights';bl_label=_i18n.english('자동 웨이트 일괄 보정');bl_options={'REGISTER','UNDO'}
    def invoke(self,ctx,event):return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=c['d'];s=ctx.scene.ck
        neutral_controls(b,d,c['handles'])
        plans={};settings={};methods={}
        for cid,info in d['controls'].items():
            provenance=info.get('weight_source')
            if provenance!='AUTO' and not (provenance is None and s.weights_include_legacy):continue
            region=region_of(info)
            row=wizard.SPECS.get(region)
            radius=float(info.get('weight_radius_pct',row[6] if row else s.radius))
            if 'weight_radius_pct' not in info and row and row[2] in {'FACE','EYES','NOSE','MOUTH'} and s.adaptive_weights:
                radius=landmark_weights.wizard_radius(c['base'],c['diag'],region,radius,s.wizard_head_only,s.wizard_head_fraction,s.wizard_bust_fraction)
            hardness=float(info.get('weight_hardness',.15))
            point=np.asarray(info['rest'],float)[:3,3]
            plans[cid]=regenerate_control_weights(b,c,cid,point,radius,hardness,s.adaptive_weights,s.arm_support_enabled,s.body_chain_enabled,methods)
            settings[cid]=(radius,hardness)
        if not plans:raise ValueError('자동 웨이트가 없습니다. 이전 버전은 미분류 포함 옵션을 켜거나 선택 재생성을 사용하세요.')
        before=b[META];snapshot=weight_arrays(b,[d['controls'][i]['group'] for i in plans]);previous={i:snapshot[d['controls'][i]['group']] for i in plans}
        try:
            for cid,w in plans.items():
                write_weights(b,d['controls'][cid]['group'],w)
                radius,hardness=settings[cid]
                d['controls'][cid].update(weight_radius_pct=radius,weight_hardness=hardness,weight_source='AUTO')
                if cid in methods:d['controls'][cid]['weight_method']=methods[cid]
            if s.weights_use_direct:d['blend_mode']='DIRECT'
            put(b,d)
            if evaluate(b,ctx,True,False) is None:raise ValueError('보정 결과 갱신 실패')
        except Exception:
            for cid,w in previous.items():write_weights(b,d['controls'][cid]['group'],w)
            b[META]=before;invalidate(b);raise
        s.blend_mode=d.get('blend_mode','BALANCED')
        self.report({'INFO'},_i18n.display(f'{len(plans)}개 자동 웨이트 보정 / {len(d["controls"])-len(plans)}개 보존'))

class CK_OT_repair_body_chains(SafeOp,Operator):
    bl_idname='ck.repair_body_chains';bl_label=_i18n.english('목·하체 연속 웨이트 보정');bl_options={'REGISTER','UNDO'}
    def invoke(self,ctx,event):return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=meta(b)
        neutral_controls(b,d,c['handles'])
        plans={};skipped=0
        for cid,info in d['controls'].items():
            region=region_of(info)
            if region not in body_chain.REGIONS or info.get('weight_source')!='AUTO':continue
            point=np.asarray(info['rest'],float)[:3,3]
            w=body_chain_mask(c,region,point,d['plane'])
            if w is None:skipped+=1;continue
            plans[cid]=w
        if not plans:raise ValueError('목·하체 구조를 안전하게 인식하지 못했습니다. 기존 웨이트를 유지합니다.')
        before=b[META];old=weight_arrays(b,[d['controls'][i]['group'] for i in plans])
        try:
            for cid,w in plans.items():
                write_weights(b,d['controls'][cid]['group'],w)
                d['controls'][cid]['weight_method']='BODY_CHAIN'
            put(b,d)
            if evaluate(b,ctx,True,False) is None:raise ValueError('보정 결과 갱신 실패')
        except Exception:
            for group,w in old.items():write_weights(b,group,w)
            b[META]=before;invalidate(b);raise
        self.report({'WARNING'} if skipped else {'INFO'},_i18n.display(f'{len(plans)}개 목·하체 연속 보정 / {skipped}개 유지. 피벗 위치·수동 웨이트 보존.'))


class CK_OT_refine_pivot(SafeOp,Operator):
    bl_idname='ck.refine_pivot';bl_label=_i18n.english('두 기준점 사이 추가 피벗');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=c['d'];h=c['handles'];s=ctx.scene.ck
        neutral_controls(b,d,h)
        chosen=[i for i,o in h.items() if o.select_get()]
        if len(chosen)!=2:raise ValueError('기준점 2개를 Shift로 함께 선택하세요.')
        p,q=(np.asarray(d['controls'][i]['rest'],float)[:3,3] for i in chosen)
        mid=(p+q)/2;dist=np.linalg.norm(p-q)
        if dist<c['diag']*.0001:raise ValueError('서로 다른 위치의 두 점을 선택하세요.')
        tree=BVHTree.FromPolygons([Vector(v) for v in c['base']],c['faces'])
        loc=tree.find_nearest(Vector(mid))[0]
        if loc is None:raise ValueError('중간 표면을 찾지 못했습니다.')
        pos=np.array(loc,dtype=float);seed=int(np.argmin(np.linalg.norm(c['base']-pos,axis=1)))
        prev=(s.region,s.custom_name,s.kind,s.make_pair,s.radius,s.guided)
        try:
            s.region='CUSTOM';s.custom_name='추가 '+d['controls'][chosen[0]]['label'][:10]+'-'+d['controls'][chosen[1]]['label'][:10]
            s.kind='SURFACE';s.make_pair=False;s.radius=max(.1,min(s.radius,dist/c['diag']*45));s.guided=False
            cid=register_point(ctx,b,pos,[seed],geometry=c,defer=True)
        finally:s.region,s.custom_name,s.kind,s.make_pair,s.radius,s.guided=prev
        s.control_filter='ALL';s.control_search='';s.show_only_selected=False
        select_control(ctx,b,cid);apply_visibility(ctx,b,cid);evaluate(b,ctx,True,False)

class CK_OT_add_patch_pivot(SafeOp,Operator):
    bl_idname='ck.add_patch_pivot';bl_label=_i18n.english('선택 정점으로 추가 피벗');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx);s=ctx.scene.ck
        ids=selected_vertices(ctx,b);c=get_cache(b);d=c['d']
        neutral_controls(b,d,c['handles'])
        if not ids:raise ValueError('마스터 Edit Mode에서 영역 정점을 먼저 선택하세요.')
        pos=c['base'][ids].mean(axis=0)
        prev=(s.region,s.custom_name,s.kind,s.make_pair,s.guided)
        try:
            s.region='CUSTOM';s.custom_name=s.custom_name.strip() or '추가 피벗'
            s.make_pair=False;s.guided=False
            cid=register_point(ctx,b,pos,ids,explicit=True,geometry=c,defer=True)
            # Feather the selected region without expanding beyond its boundary.
            d=meta(b);info=d['controls'][cid];mask=np.zeros(len(c['base']),bool);mask[ids]=True
            w=face.clip_region(weight_array(b,info['group']),c['base'],c['edges'],mask,c['diag']*s.patch_feather/100)
            if np.any(w>1/4096):write_weights(b,info['group'],w)
            invalidate(b)
        finally:s.region,s.custom_name,s.kind,s.make_pair,s.guided=prev
        s.control_filter='ALL';s.control_search='';s.show_only_selected=False
        select_control(ctx,b,cid);apply_visibility(ctx,b,cid);evaluate(b,ctx,True,False)

class CK_OT_adjust_pivot(SafeOp,Operator):
    bl_idname='ck.adjust_pivot';bl_label=_i18n.english('선택 피벗을 3D 커서 위치로 재설정');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=c['d'];h=c['handles'];s=ctx.scene.ck
        neutral_controls(b,d,h);cid=require_control(ctx,b,d);info=d['controls'][cid]
        p=point_from_cursor(ctx,b)
        if wizard.centered(region_of(info)):p[0]=d['plane']
        pair=info.get('pair');targets={cid:p}
        if pair and s.mirror_move:
            q=p.copy();q[0]=2*d['plane']-q[0];targets[pair]=q
        for i,pos in targets.items():
            side=d['controls'][i].get('volume_side') or d['controls'][i].get('weight_side',0)
            if side and side*(pos[0]-d['plane'])<=0:raise ValueError('좌우 피벗은 중앙선을 넘을 수 없습니다.')
        # Reposition rest matrices in hierarchy order, preserving all other rest pivots.
        before=b[META];old_rest={i:matlist(local_matrix(o,b)) for i,o in h.items()}
        try:
            for i,pos in targets.items():
                m=np.array(d['controls'][i]['rest'],float);m[:3,3]=pos;d['controls'][i]['rest']=m.tolist()
            for i in sorted(h,key=lambda k:core.depths(d['controls'])[k]):set_local(h[i],b,d['controls'][i]['rest'])
            put(b,d);evaluate(b,ctx,True,False)
        except Exception:
            b[META]=before;prior=json.loads(before)
            for i in sorted(h,key=lambda k:core.depths(prior['controls'])[k]):set_local(h[i],b,old_rest[i])
            invalidate(b);raise
        self.report({'INFO'},_i18n.display('피벗만 이동했습니다. 필요하면 선택 웨이트 재생성을 실행하세요.'))

# ---- Automatic topology-aware secondary pivots ----------------------------
def detail_response_records(b,c):
    d=c['d'];records=[]
    # Use raw group weights, not expanded evaluation weights.
    raw=weight_arrays(b,[v['group'] for v in d['controls'].values()])
    child_parents={v.get('parent') for v in d['controls'].values()}
    for cid,info in d['controls'].items():
        if not info.get('enabled',True) or info.get('parent') or cid in child_parents:continue
        point=np.asarray(info['rest'],float)[:3,3]
        side=int(info.get('weight_side',0))
        if not side and info.get('pair'):side=int(np.sign(point[0]-d['plane']))
        group=info.get('detail_group') or wizard.group(region_of(info))
        # Derive spatial resolution from the nearest local surface.
        ix=detail_link.sample_index(c['base'],point,raw[info['group']])
        if ix is None:continue
        graph=weight_graph(c,True)
        lengths=[v for _,v in graph[ix] if v>c['diag']*1e-8]
        spacing=max(c['diag']*.001,float(np.median(lengths))*1.25 if lengths else 0.,float(info.get('detail_spacing',0.)))
        records.append(dict(id=cid,group=group,side=side,point=point,spacing=spacing,
            w=raw[info['group']]*float(info.get('strength',1.)),info=info))
    return records

def detail_plans(ctx,b):
    s=ctx.scene.ck;d=meta(b)
    if b.mode!='OBJECT':raise ValueError('Object Mode에서 실행하세요.')
    if topo(b)!=d['topology'] or base_hash(basis(b))!=d['basis_hash']:
        raise ValueError('마스터 Basis/토폴로지를 먼저 복구하세요.')
    c=get_cache(b);d=c['d']
    neutral_controls(b,d,c['handles'])
    if len(d['controls'])<2:raise ValueError('기존 기준점을 먼저 등록하세요.')
    records={i:dict(v,region=region_of(v)) for i,v in d['controls'].items()}
    graph=weight_graph(c,True)
    curvature=None
    if d.get('morph_engine')=='ADAPTIVE':
        ref=c['geometry_ref']
        if 'detail_curvature' not in ref:ref['detail_curvature']=adaptive_engine.curvature_scores(c['base'],graph)
        curvature=ref['detail_curvature']
    facial=np.zeros(len(c['base']),float)
    for i,v in records.items():
        if (v.get('detail_group') or wizard.group(v['region'])) in auto_detail.FACE_GROUPS:
            np.maximum(facial,c['weights'][i],out=facial)
    candidates,stats=auto_detail.plan(c['base'],graph,records,d['plane'],c['diag'],
        s.detail_density,s.detail_scope,c['protect'],c['influence'],curvature=curvature,face_coverage=facial)
    plans=[]
    for item in candidates:
        side=item['side'];seeds=[item['seed']]
        if not side:
            opposite=mirror_mapping(b,c,d)[seeds[0]]
            if opposite>=0 and opposite!=seeds[0]:seeds.append(int(opposite))
        scale=item.get('face_scale')
        feather=max((scale or c['diag'])*.004,c['diag']*item['radius_pct']/100*.4)
        try:w,radius=local_weights(c,seeds,item['radius_pct'],.12,True,side,d['plane'],feather,scale)
        except ValueError:stats['protected']+=1;continue
        if np.count_nonzero(w*(1-c['protect'])>1/4096)<3:
            stats['protected']+=1;continue
        # Store the requested radius, as the automatic radius floor is
        # reapplied by the normal weight regeneration path.
        plans.append(dict(item,w=w,feather=max(feather,radius*.4)))
    plans,rejected=detail_link.prune_candidates(plans,detail_response_records(b,c),c['protect'])
    stats['redundant']=len(rejected)
    return c,plans,stats

def detail_summary(s,b,plans,stats,verb):
    groups={}
    for item in plans:groups[item['group']]=groups.get(item['group'],0)+1
    labels={'FACE':'윤곽','EYES':'눈','NOSE':'코','MOUTH':'입','TORSO':'몸통','LIMBS':'팔다리'}
    breakdown=' · '.join(labels.get(k,k)+' '+str(v) for k,v in groups.items())
    s.detail_report_owner=str(b.get(OWNER,''))
    s.detail_report=f'{verb} {len(plans)}개'+(' / '+breakdown if breakdown else '')+f' | 연결/간격 제외 {stats["disconnected"]+stats["spacing"]}, 기준점 부족 {stats["missing"]} · 중복 반응 제외 {stats.get("redundant",0)}'
    return s.detail_report

class CK_OT_analyze_detail(SafeOp,Operator):
    bl_idname='ck.analyze_detail';bl_label=_i18n.english('자동 세밀화 분석')
    def run(self,ctx):
        b=require_body(ctx);c,plans,stats=detail_plans(ctx,b)
        self.report({'INFO'},_i18n.display(detail_summary(ctx.scene.ck,b,plans,stats,'생성 가능')))

class CK_OT_generate_detail(SafeOp,Operator):
    bl_idname='ck.generate_detail';bl_label=_i18n.english('자동 세밀 피벗 생성');bl_options={'REGISTER','UNDO'}
    def invoke(self,ctx,event):return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        b=require_body(ctx);s=ctx.scene.ck;c,plans,stats=detail_plans(ctx,b);d=meta(b)
        if not plans:
            self.report({'INFO'},_i18n.display(detail_summary(s,b,plans,stats,'추가 가능')));return
        if d.get('blend_mode','BALANCED')!='DIRECT':
            raise ValueError('기존 변형 보존을 위해 고급 변형 설정의 겹침 방식을 정밀(DIRECT)로 변경·적용하세요.')
        before=b[META];prior_groups={g.name for g in b.vertex_groups};prior_objects=set(coll_for(b).objects)
        new={};batch=uid()
        try:
            for item in plans:
                side=item['side'];suffix='.L' if side>0 else '.R' if side<0 else ''
                cid=new_control(b,d,'세밀 · '+item['label'],item['point'],item['w'],suffix,'SURFACE',diag=c['diag'])
                info=d['controls'][cid]
                info.update(region='CUSTOM',detail_key=item['key'],detail_recipe=item['recipe'],
                    detail_group=item['group'],detail_batch=batch,detail_anchors=list(item['anchors']),
                    weight_source='AUTO',weight_radius_pct=float(item['radius_pct']),weight_hardness=.12,
                    weight_side=side,weight_feather=float(item['feather']))
                info['detail_spacing']=float(item['spacing'])
                if item.get('face_scale'):info['detail_face_scale']=float(item['face_scale'])
                new[(item['recipe'],item['fraction'],side)]=cid
            for (recipe,fraction,side),cid in new.items():
                other=new.get((recipe,fraction,-side)) if side else None
                if other:d['controls'][cid]['pair']=other
            put(b,d)
            if evaluate(b,ctx,True,False) is None:raise ValueError('세밀 피벗 평가 실패')
        except Exception:
            for obj in list(coll_for(b).objects):
                if obj not in prior_objects and obj.get(OWNER)==b.get(OWNER) and CID in obj:
                    bpy.data.objects.remove(obj,do_unlink=True)
            for vg in list(b.vertex_groups):
                if vg.name not in prior_groups:b.vertex_groups.remove(vg)
            b[META]=before;invalidate(b)
            raise
        s.section='MORPH';s.control_filter='ALL';s.control_search='';s.show_only_selected=False;s.detail_display='ALL'
        select_control(ctx,b,next(iter(new.values())));apply_visibility(ctx,b)
        self.report({'INFO'},_i18n.display(detail_summary(s,b,plans,stats,'생성 완료')))

class CK_OT_remove_detail(SafeOp,Operator):
    bl_idname='ck.remove_detail';bl_label=_i18n.english('자동 생성 세밀점 일괄 제거');bl_options={'REGISTER','UNDO'}
    def invoke(self,ctx,event):return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=c['d'];s=ctx.scene.ck
        neutral_controls(b,d,c['handles'])
        ids=[i for i,v in d['controls'].items() if v.get('detail_batch') and v.get('detail_key')]
        if not ids:raise ValueError('자동 생성한 세밀점이 없습니다.')
        remove_controls(b,ids);activate(ctx,b);evaluate(b,ctx,True,False)
        s.detail_report_owner=str(b.get(OWNER,''));s.detail_report=f'자동 세밀점 {len(ids)}개 제거 · 기존 기준점 유지'
        self.report({'INFO'},_i18n.display(s.detail_report))

class CK_OT_detail_link(SafeOp,Operator):
    bl_idname='ck.detail_link';bl_label=_i18n.english('중심점 연동 설정 적용');bl_options={'REGISTER','UNDO'}
    mode:EnumProperty(items=_i18n.items([('ON','표면 추종 켜기',''),('OFF','표면 추종 끄기',''),('SUPPORT','중심 웨이트 보강 적용',''),('CLEAR','중심 웨이트 보강 해제',''),('ADAPTIVE','2단계 정밀 엔진',''),('LEGACY','기존 변형 엔진',''),('STRAIN_ON','왜곡 안전 제한 켜기',''),('STRAIN_OFF','왜곡 안전 제한 끄기','')]),default='ON')
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=meta(b)
        neutral_controls(b,d,c['handles'])
        if self.mode in {'ON','OFF'}:d['detail_follow']=self.mode=='ON'
        elif self.mode in {'STRAIN_ON','STRAIN_OFF'}:d['strain_guard']=self.mode=='STRAIN_ON'
        elif self.mode in {'ADAPTIVE','LEGACY'}:
            d['morph_engine']=self.mode
            if self.mode=='ADAPTIVE':d.setdefault('strain_guard',True)
        else:d['detail_support']=float(ctx.scene.ck.detail_support) if self.mode=='SUPPORT' else 0.
        put(b,d);evaluate(b,ctx,True,False)

class CK_OT_prune_detail(SafeOp,Operator):
    bl_idname='ck.prune_detail';bl_label=_i18n.english('중복 세밀점 검사·정리');bl_options={'REGISTER','UNDO'}
    apply:BoolProperty(default=False)
    def invoke(self,ctx,event):
        return ctx.window_manager.invoke_confirm(self,event) if self.apply else self.execute(ctx)
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=c['d'];s=ctx.scene.ck
        neutral_controls(b,d,c['handles'])
        if d.get('detail_support',0.)>0:raise ValueError('중심 연동 보강을 잠시 해제한 후 중복점을 검사하세요.')
        used_groups={k.vertex_group for k in b.data.shape_keys.key_blocks} if b.data.shape_keys else set()
        child_parents={v.get('parent') for v in d['controls'].values()}
        records=detail_response_records(b,c)
        safe=lambda r: bool(r['info'].get('detail_key') and r['info'].get('weight_source')=='AUTO' and
              r['info'].get('kind')=='SURFACE' and r['id'] not in child_parents and
              r['info']['group'] not in used_groups and r['info'].get('enabled',True))
        pool=[r for r in records if not safe(r)];candidates={r['id']:r for r in records if safe(r)}
        visited=set();remove=[];validated=0
        # Confirm each proposed deletion using the real deformation/smoothing
        # engine on three directions. The initial inexpensive mask check is
        # only a prefilter; do not delete based on overlap alone.
        rest={i:np.asarray(v['rest'],float) for i,v in d['controls'].items()}
        responses={}
        def response(cid,step,axis,anchor=None):
            key=(cid,step,axis,anchor)
            if key not in responses:
                if len(responses)>=12:responses.pop(next(iter(responses)))
                m=rest[cid].copy();m[axis,3]+=step
                currents={**rest,cid:m}
                if anchor is not None:
                    anchor_m=rest[anchor].copy();anchor_m[(axis+1)%3,3]+=step*1.5
                    currents[anchor]=anchor_m
                result=deform_geometry(c,currents)
                if sum(face.severe_quality_cached(c['base'],result,c['quality_reference']).values()):
                    responses[key]=None
                else:
                    baseline=c['base'] if anchor is None else deform_geometry(c,{**rest,anchor:currents[anchor]})
                    responses[key]=result-baseline
            return responses[key]
        def verified(item,other):
            nonlocal validated
            step=max(c['diag']*.00025,min(c['diag']*.008,float(item['spacing'])*.25))
            anchors=[k for k in item['info'].get('detail_anchors',[]) if k in rest and k not in {item['id'],other} and not d['controls'][k].get('detail_key')]
            cases=[(step,axis,None) for axis in range(3)]
            cases.extend((-.5*step,axis,anchors[0] if anchors else None) for axis in range(3))
            for amount,axis,anchor in cases:
                a=response(item['id'],amount,axis,anchor);v=response(other,amount,axis,anchor)
                if a is None or v is None:return False
                na=float(np.linalg.norm(a));nv=float(np.linalg.norm(v))
                if min(na,nv)<=1e-10 or not .85<=na/nv<=1.18:return False
                if np.linalg.norm(a-v)/max(na,nv)>.20:return False
                peak=max(float(np.max(np.linalg.norm(a,axis=1))),float(np.max(np.linalg.norm(v,axis=1))),1e-12)
                if float(np.max(np.linalg.norm(a-v,axis=1)))/peak>.25:return False
            validated+=1;return True
        for cid,r in candidates.items():
            if cid in visited:continue
            pair=r['info'].get('pair');bundle=[r]
            if pair in candidates:bundle.append(candidates[pair])
            elif pair:pool.append(r);visited.add(cid);continue
            visited.update(v['id'] for v in bundle)
            hits=[detail_link.duplicate_of(v,pool,c['protect']) for v in bundle]
            if all(hit is not None for hit in hits) and all(verified(v,hit) for v,hit in zip(bundle,hits)):
                remove.extend(v['id'] for v in bundle)
            else:pool.extend(bundle)
        if self.apply and remove:
            remove_controls(b,remove);activate(ctx,b);evaluate(b,ctx,True,False)
        s.detail_report_owner=str(b.get(OWNER,''))
        s.detail_report=f'중복 반응 세밀점 {len(remove)}개 '+('제거' if self.apply else '정리 가능')+f' · 3축/복합 확인 {validated}개 · 기본점/수동점 보존'
        self.report({'INFO'},_i18n.display(s.detail_report))

def draw_auto_detail(l,s,b,d):
    sub=fold(l,s,'ui_auto_detail',_i18n.display('자동 세밀 피벗 생성'))
    if not sub:return
    count=sum(bool(v.get('detail_key')) for v in d['controls'].values())
    sub.label(text=_i18n.display(f'자동 세밀점 {count}개 / 전체 {len(d["controls"])}개'))
    sub.prop(s,'detail_scope');sub.prop(s,'detail_density')
    sub.label(text=_i18n.display('중립 상태 · 기존 점과 웨이트 유지'))
    row=sub.row(align=True);row.operator('ck.analyze_detail',text=_i18n.display('후보 분석'),icon='VIEWZOOM')
    row.operator('ck.generate_detail',text=_i18n.display('자동 생성'),icon='ADD')
    if getattr(s,'detail_report_owner','')==b.get(OWNER) and s.detail_report:
        for part in s.detail_report.split(' | '):sub.label(text=_i18n.display(part[:120]),icon='INFO')
    if count:
        sub.label(text=_i18n.display('변형 엔진: '+('2단계 정밀' if d.get('morph_engine')=='ADAPTIVE' else '기존')))
        row=sub.row(align=True);row.operator('ck.detail_link',text=_i18n.display('2단계 정밀 적용')).mode='ADAPTIVE';row.operator('ck.detail_link',text=_i18n.display('기존 방식')).mode='LEGACY'
        sub.label(text=_i18n.display('왜곡 안전 제한: '+('켜짐' if d.get('strain_guard',False) else '꺼짐')))
        row=sub.row(align=True);row.operator('ck.detail_link',text=_i18n.display('제한 켜기')).mode='STRAIN_ON';row.operator('ck.detail_link',text=_i18n.display('제한 끄기')).mode='STRAIN_OFF'
        sub.label(text=_i18n.display('과도한 신장·압축 시 이동량 감소'))
        sub.label(text=_i18n.display('표면 추종: '+('켜짐' if d.get('detail_follow',True) else '꺼짐')))
        row=sub.row(align=True);row.operator('ck.detail_link',text=_i18n.display('추종 켜기')).mode='ON';row.operator('ck.detail_link',text=_i18n.display('끄기')).mode='OFF'
        sub.prop(s,'detail_support');sub.label(text=_i18n.display(f'적용된 중심 보강 {d.get("detail_support",0.):.0%}'))
        row=sub.row(align=True);row.operator('ck.detail_link',text=_i18n.display('중심 연동 보강 적용')).mode='SUPPORT';row.operator('ck.detail_link',text=_i18n.display('해제')).mode='CLEAR'
        row=sub.row(align=True);row.operator('ck.prune_detail',text=_i18n.display('중복 검사'));row.operator('ck.prune_detail',text=_i18n.display('중복점 정리'),icon='TRASH').apply=True
        sub.operator('ck.remove_detail',icon='TRASH')
    sub.label(text=_i18n.display('턱선 또는 볼살만 선택 생성 가능'))
    sub.label(text=_i18n.display('연결·간격 불확실한 부위는 건너뜁니다.'))

# ---- User interface ----------------------------------------------------------
# ---- Guided registration and clean viewport ----------------------------------
REGION_LABELS={v[1]:v[0] for v in REGIONS}
WIZ_MARK='ck_wizard_preview'
WIZ_SELECT='ck_wizard_prior_hide_select'
WIZ_REGION='ck_wizard_region'

def wizard_body(ctx):
    s=ctx.scene.ck; b=s.wizard_owner
    if s.wizard_index<0 or not b or META not in b or ctx.scene.objects.get(b.name)!=b:
        raise ValueError('등록 마법사를 먼저 시작하세요.')
    return b

def wizard_geometry(b):
    key=b.as_pointer(); g=WIZ_GEOM.get(key)
    d=meta(b)
    if g is not None:
        if topo(b)!=d['topology'] or base_hash(basis(b))!=d['basis_hash']:
            WIZ_GEOM.pop(key,None); raise ValueError('등록 중 Basis/토폴로지를 변경할 수 없습니다.')
        g['d']=d
        return g
    c=get_cache(b)
    g={k:c[k] for k in ('base','edges','faces','diag','geometry_ref')}
    for k in ('graph','mirror','seam_pairs','seam_groups','seam_graph'):
        if k in c:g[k]=c[k]
    g['d']=d
    WIZ_GEOM[key]=g
    return g

def region_of(info):
    return info.get('region') or info.get('volume_region') or REGION_LABELS.get(info.get('label','').removesuffix('.L').removesuffix('.R'))

def wizard_step(s):
    steps=wizard.steps(s.wizard_profile)
    return steps[s.wizard_index] if 0<=s.wizard_index<len(steps) else None

def clear_marker(ctx):
    s=ctx.scene.ck; o=s.wizard_marker
    s.wizard_marker=None
    if o and o.get(WIZ_MARK):bpy.data.objects.remove(o,do_unlink=True)

def wizard_marker_ready(s,step):
    try:
        o=s.wizard_marker;b=s.wizard_owner
        return bool(step and b and o and o.get(WIZ_MARK) and o.parent==b and
                    o.get(OWNER)==b.get(OWNER) and o.get(WIZ_REGION)==step[0])
    except (ReferenceError,RuntimeError,AttributeError):return False

def restore_wizard_selection(scene):
    # Restore only controls that were temporarily locked by this wizard.
    for o in scene.objects.values():
        if WIZ_SELECT in o:
            try:
                o.hide_select=bool(o[WIZ_SELECT]);del o[WIZ_SELECT]
            except (RuntimeError,ReferenceError,AttributeError) as exc:
                print('[Character Kit] Selection recovery:',exc)

def apply_visibility(ctx,b,select=None):
    s=ctx.scene.ck; d=meta(b); h=objects_for(b,CID)
    cid=select or active_id(ctx,b,d)
    ids=set(wizard.display_ids(d['controls'],wizard.filter_ids(d['controls'],REGION_LABELS,s.control_filter,s.control_search),getattr(s,'detail_display','ALL'),cid))
    if s.show_only_selected:ids={cid} if cid in ids else set()
    in_wizard=s.wizard_index>=0 and s.wizard_owner==b
    if in_wizard:ids=set(h) if s.wizard_show_confirmed else set()
    cached=CACHE.get(b.as_pointer()) or WIZ_GEOM.get(b.as_pointer())
    diag=cached['diag'] if cached else max(float(np.linalg.norm(np.ptp(basis(b),axis=0))),1e-6)
    previous=ctx.object
    for key,o in h.items():
        show=key in ids
        if (not show or in_wizard) and o.select_get():o.select_set(False)
        if in_wizard:
            if WIZ_SELECT not in o:o[WIZ_SELECT]=bool(o.hide_select)
            o.hide_select=True
        elif WIZ_SELECT in o:
            o.hide_select=bool(o[WIZ_SELECT]);del o[WIZ_SELECT]
        if o.hide_get()==show:o.hide_set(not show)
        o.show_name=bool(s.show_labels and show and not in_wizard)
        region=region_of(d['controls'][key]); group=d['controls'][key].get('detail_group') or wizard.group(region)
        size=(.0045 if group in {'FACE','EYES','NOSE','MOUTH'} else .006) if in_wizard else (.0035 if group in {'FACE','EYES','NOSE','MOUTH'} else .006)
        if d['controls'][key].get('detail_key'):
            size*=.74;o.color=(1.,.70,.20,1.)
        scaled=size*s.handle_size
        if in_wizard:scaled=min(scaled,.0055)
        o.empty_display_size=max(diag*scaled,.0001)
    if previous in h.values() and (previous.hide_get() or in_wizard):activate(ctx,b)

def wizard_end(ctx,b=None):
    s=ctx.scene.ck;b=b if b is not None else s.wizard_owner
    marker=s.wizard_marker;was_active=s.wizard_index>=0
    # Release the state lock BEFORE optional cleanup or evaluation. Recovery must
    # still work if the preview/owner was deleted or the mesh became invalid.
    s.wizard_index=-1;s.wizard_owner=None;s.wizard_marker=None
    s.wizard_history='[]';s.wizard_initial=''
    if was_active:
        s.live=s.wizard_saved_live
        s.control_filter='ALL';s.control_search='';s.show_only_selected=False
    warnings=[]
    try:restore_wizard_selection(ctx.scene)
    except Exception as exc:warnings.append('확정점 선택 복구: '+str(exc))
    try:
        if marker and marker.get(WIZ_MARK):bpy.data.objects.remove(marker,do_unlink=True)
    except Exception as exc:warnings.append('미리보기 정리: '+str(exc))
    try:
        if b and META in b and ctx.scene.objects.get(b.name)==b:
            WIZ_GEOM.pop(b.as_pointer(),None);invalidate(b);activate(ctx,b)
            apply_visibility(ctx,b);evaluate(b,ctx,True,False)
        else:
            WIZ_GEOM.clear()
    except Exception as exc:
        warnings.append('등록 모델 갱신: '+str(exc))
    for message in warnings:print('[Character Kit] Wizard recovery:',message)
    return warnings

def wizard_preview(ctx,b):
    # Never leave an old marker eligible for the next region after an error.
    s=ctx.scene.ck
    try:
        if s.wizard_marker and s.wizard_marker.get(WIZ_MARK):s.wizard_marker[WIZ_REGION]=''
        _wizard_preview(ctx,b)
    except Exception:
        try:clear_marker(ctx)
        except Exception as exc:print('[Character Kit] Preview cleanup:',exc)
        try:apply_visibility(ctx,b);activate(ctx,b)
        except Exception as exc:print('[Character Kit] Preview recovery:',exc)
        raise

def _wizard_preview(ctx,b):
    s=ctx.scene.ck;d=meta(b); steps=wizard.steps(s.wizard_profile)
    existing={region_of(v) for v in d['controls'].values()}
    # Resume existing masters without duplicating registered logical regions.
    while s.wizard_index<len(steps) and steps[s.wizard_index][0] in existing:s.wizard_index+=1
    if s.wizard_index>=len(steps):
        wizard_end(ctx,b);s.section='MORPH';return
    region,label,group,paired,_,_,radius,kind=steps[s.wizard_index]
    previous_group=s.control_filter
    g=wizard_geometry(b);point=wizard.suggest(g['base'],d['plane'],region,s.wizard_head_only,-1 if s.wizard_front=='NEG' else 1,s.wizard_head_fraction,s.wizard_bust_fraction)
    if s.adaptive_weights and s.arm_support_enabled and region in arm_support.REGIONS:
        profile=arm_profile(g,d['plane'],1)
        if profile is not None:point=arm_support.pivot(profile,region)
    if s.adaptive_weights and group in {'FACE','EYES','NOSE','MOUTH'}:
        radius=landmark_weights.wizard_radius(g['base'],g['diag'],region,radius,s.wizard_head_only,s.wizard_head_fraction,s.wizard_bust_fraction)
    s.region=region;s.radius=radius;s.kind=kind;s.make_pair=paired;s.hardness=.15;s.control_filter=group
    o=s.wizard_marker
    if not o or not o.get(WIZ_MARK):
        o=bpy.data.objects.new('CK • 등록 미리보기',None);ctx.scene.collection.objects.link(o);o[WIZ_MARK]=True;o[OWNER]=b[OWNER];s.wizard_marker=o
    o.name='CK • 다음: '+label;o.empty_display_type='SPHERE';o.empty_display_size=max(g['diag']*.008,.0001);o.show_in_front=True;o.show_name=True;o.hide_render=True;o.color=(1.,.65,.12,1.)
    parent_local(o,b,b,Matrix.Translation(Vector(point)));o.lock_location=(not paired,False,False);o.lock_rotation=(True,)*3;o.lock_scale=(True,)*3
    apply_visibility(ctx,b);activate(ctx,o)
    o[WIZ_REGION]=region
    if s.wizard_auto_focus and (s.wizard_index==0 or previous_group!=group):
        ctx.view_layer.update();wizard_frame(ctx,b)

def wizard_frame(ctx,b):
    if not ctx.area or ctx.area.type!='VIEW_3D':return
    s=ctx.scene.ck;o=s.wizard_marker
    if not o:return
    rv=ctx.space_data.region_3d;g=wizard_geometry(b);step=wizard_step(s)
    if not rv or not step:return
    rv.view_location=o.matrix_world.translation
    world_scale=max(b.matrix_world.to_3x3().col[i].length for i in range(3))
    rv.view_distance=max(g['diag']*world_scale*(.30 if step[2] in {'FACE','EYES','NOSE','MOUTH'} and not s.wizard_head_only else .85),.001)

class WizardOp(SafeOp):
    # RNA may expose the registered operator as CK_OT_*, not ck.*.
    wizard_safe = True

class CK_OT_wizard_start(WizardOp,Operator):
    bl_idname='ck.wizard_start';bl_label=_i18n.english('단계별 자동 등록 시작');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        s=ctx.scene.ck;b=require_body(ctx)
        if s.wizard_index>=0:raise ValueError('현재 등록 마법사를 먼저 종료하세요.')
        if b.mode!='OBJECT':raise ValueError('Object Mode에서 시작하세요.')
        if s.wizard_head_only and s.wizard_profile not in {'FACE','QUICK_FACE'}:s.wizard_profile='QUICK_FACE'
        require_no_mixed_shapes(b);c=get_cache(b)
        if any(not np.allclose(arr(local_matrix(o,b)),np.array(c['d']['controls'][i]['rest']),atol=1e-6) for i,o in c['handles'].items()):raise ValueError('중립 형태에서 등록하세요. 기존 변형을 저장하고 전체 초기화 후 시작.')
        s.wizard_initial=json.dumps(list(c['d']['controls']));s.wizard_history='[]';s.wizard_manage_page=1
        s.wizard_saved_live=s.live;s.live=False;s.wizard_owner=b;s.wizard_index=0
        try:wizard_preview(ctx,b)
        except Exception:
            wizard_end(ctx,b);raise

class CK_OT_wizard_next(WizardOp,Operator):
    bl_idname='ck.wizard_next';bl_label=_i18n.english('확정하고 다음');bl_options={'REGISTER','UNDO'}
    skip:BoolProperty(default=False)
    def run(self,ctx):
        b=wizard_body(ctx);s=ctx.scene.ck;step=wizard_step(s)
        if not step:raise ValueError('유효한 등록 단계가 없습니다.')
        if b.mode!='OBJECT':raise ValueError('Object Mode에서 확정하세요.')
        if not self.skip:
            o=s.wizard_marker
            if not wizard_marker_ready(s,step):raise ValueError('현재 단계의 점을 다시 추천하세요.')
            g=wizard_geometry(b);p=np.array(local_matrix(o,b).translation,dtype=float,copy=True);a=g['base'];d=meta(b)
            region,label,group,paired,_,_,_,_=step;s.region=region
            if not paired:p[0]=d['plane'];s.make_pair=False
            if paired and s.make_pair and abs(p[0]-d['plane'])<=g['diag']*.0001:raise ValueError('좌우 부위는 중앙선 바깥에 배치하세요.')
            if wizard.surface_snap_allowed(region,s.kind,s.wizard_snap):
                if 'bvh' not in g:g['bvh']=BVHTree.FromPolygons([Vector(v) for v in a],g['faces'])
                closest=g['bvh'].find_nearest(Vector(p))[0]
                if closest is not None:p=np.array(closest,dtype=float,copy=True)
                if not paired:p[0]=d['plane']
            if paired and s.make_pair and abs(p[0]-d['plane'])<=g['diag']*.0001:raise ValueError('표면 맞춤 후 중앙선에 위치합니다. 점을 옆으로 옮기거나 대칭 등록을 끄세요.')
            seed=int(np.argmin(np.linalg.norm(a-p,axis=1)))
            # All confirmed controls are neutral. Build their weights without evaluating the entire kit at every click.
            cid=register_point(ctx,b,p,[seed],geometry=g,defer=True)
            info=meta(b)['controls'][cid];history=json.loads(s.wizard_history)
            history.append({'index':s.wizard_index,'ids':[cid]+([info['pair']] if info.get('pair') else [])});s.wizard_history=json.dumps(history)
        s.wizard_index+=1
        try:wizard_preview(ctx,b)
        except Exception as exc:
            # The preceding registration has succeeded. Return FINISHED so it
            # remains undoable; the next point requires an explicit retry.
            self.report({'WARNING'},_i18n.display('이전 단계 처리 완료. 다음 점 다시 추천 필요: '+str(exc)))

class CK_OT_wizard_stop(WizardOp,Operator):
    bl_idname='ck.wizard_stop';bl_label=_i18n.english('등록 종료 (확정한 점 유지)');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        # Stop is a recovery operation: do not require a valid owner/preview.
        warnings=wizard_end(ctx)
        if warnings:self.report({'WARNING'},_i18n.display('등록 잠금 해제 완료. '+' / '.join(warnings)))

class CK_OT_wizard_resuggest(WizardOp,Operator):
    bl_idname='ck.wizard_resuggest';bl_label=_i18n.english('현재 점 다시 추천');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):wizard_preview(ctx,wizard_body(ctx))

class CK_OT_wizard_focus(WizardOp,Operator):
    bl_idname='ck.wizard_focus';bl_label=_i18n.english('현재 부위 확대')
    def run(self,ctx):
        b=wizard_body(ctx);o=ctx.scene.ck.wizard_marker
        if not wizard_marker_ready(ctx.scene.ck,wizard_step(ctx.scene.ck)):raise ValueError('현재 단계의 점을 다시 추천하세요.')
        activate(ctx,o);wizard_frame(ctx,b)

class CK_OT_wizard_delete(WizardOp,Operator):
    bl_idname='ck.wizard_delete';bl_label=_i18n.english('등록점 삭제');bl_options={'REGISTER','UNDO'}
    control:StringProperty(default='')
    def invoke(self,ctx,event):return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        b=wizard_body(ctx);s=ctx.scene.ck;d=meta(b)
        history=json.loads(s.wizard_history)
        if self.control:
            cid=self.control
        else:
            last=next((v for v in reversed(history) if any(i in d['controls'] for i in v['ids'])),None)
            if not last:raise ValueError('이번 등록에서 삭제할 확정점이 없습니다.')
            cid=next(i for i in last['ids'] if i in d['controls'])
        if cid not in d['controls']:raise ValueError('기준점이 이미 삭제되었습니다.')
        info=d['controls'][cid];ids=[cid]+([info['pair']] if info.get('pair') in d['controls'] else [])
        region=region_of(info)
        remove_controls(b,ids)
        s.wizard_history=json.dumps([v for v in history if not set(v['ids'])&set(ids)])
        index=next((i for i,v in enumerate(wizard.steps(s.wizard_profile)) if v[0]==region),s.wizard_index)
        s.wizard_index=min(s.wizard_index,index)
        try:wizard_preview(ctx,b)
        except Exception as exc:self.report({'WARNING'},_i18n.display('삭제 완료. 다시 추천하세요: '+str(exc)))

class CK_OT_wizard_cancel(WizardOp,Operator):
    bl_idname='ck.wizard_cancel';bl_label=_i18n.english('이번 등록 취소 (새 점만 제거)');bl_options={'REGISTER','UNDO'}
    def invoke(self,ctx,event):return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        b=wizard_body(ctx);s=ctx.scene.ck;d=meta(b)
        if not s.wizard_initial:raise ValueError('이전 버전에서 시작한 세션입니다. 점 유지 종료를 사용하세요.')
        initial=set(json.loads(s.wizard_initial))
        ids=set(d['controls'])-initial
        if ids:remove_controls(b,ids)
        wizard_end(ctx,b)

class CK_OT_release_cache(SafeOp,Operator):
    bl_idname='ck.release_cache';bl_label=_i18n.english('연산 캐시 비우기')
    def run(self,ctx):
        ctx.scene.ck.live=False;invalidate();MODES.clear()
        self.report({'INFO'},_i18n.display('연산 캐시 해제. 메시와 웨이트는 보존됩니다. 실시간을 켜거나 갱신하면 다시 계산됩니다.'))

class CK_OT_filter_controls(SafeOp,Operator):
    bl_idname='ck.filter_controls';bl_label=_i18n.english('뷰포트 표시 적용');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):apply_visibility(ctx,require_body(ctx))

class CK_OT_center_repair(SafeOp,Operator):
    bl_idname='ck.center_repair';bl_label=_i18n.english('선택 중앙점의 기존 대칭 쌍 통합');bl_options={'REGISTER','UNDO'}
    def invoke(self,ctx,event):return ctx.window_manager.invoke_confirm(self,event)
    def run(self,ctx):
        b=require_body(ctx);d=meta(b);h=objects_for(b,CID);cid=require_control(ctx,b,d);info=d['controls'][cid];pair=info.get('pair');r=region_of(info)
        if not wizard.centered(r) or not pair or pair not in h:raise ValueError('잘못 대칭 등록된 중앙 부위의 조작점을 선택하세요.')
        if any(v.get('parent') in {cid,pair} for v in d['controls'].values()) or info.get('parent') or d['controls'][pair].get('parent'):raise ValueError('먼저 부모/하위 연결을 해제하세요.')
        if any(not np.allclose(arr(local_matrix(o,b)),np.array(d['controls'][i]['rest']),atol=1e-6) for i,o in h.items()):raise ValueError('전체 초기화 후 중앙점 통합을 실행하세요.')
        if h[pair].children or h[cid].children:raise ValueError('연결된 오브젝트를 먼저 해제하세요.')
        pair_group=d['controls'][pair]['group']
        if b.data.shape_keys and any(k.vertex_group==pair_group for k in b.data.shape_keys.key_blocks):raise ValueError('대칭 그룹을 사용하는 Shape Key를 먼저 해제하세요.')
        # Explicit action, never silently delete an existing user's control.
        w=np.maximum(weight_array(b,info['group']),weight_array(b,d['controls'][pair]['group']))
        center=(np.array(info['rest'])[:3,3]+np.array(d['controls'][pair]['rest'])[:3,3])*.5;center[0]=d['plane']
        m=Matrix.Translation(Vector(center));write_weights(b,info['group'],w);set_local(h[cid],b,m)
        g=b.vertex_groups.get(d['controls'][pair]['group'])
        if g:b.vertex_groups.remove(g)
        bpy.data.objects.remove(h[pair],do_unlink=True);del d['controls'][pair]
        info.update(pair=None,rest=matlist(m),label=info['label'].removesuffix('.L').removesuffix('.R'),region=r)
        h[cid].name='CK • '+info['label'];put(b,d);select_control(ctx,b,cid);evaluate(b,ctx,True,False);apply_visibility(ctx,b,cid)


class CK_OT_smooth_settings(SafeOp,Operator):
    bl_idname='ck.smooth_settings';bl_label=_i18n.english('스무딩 적용');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx);d=meta(b);s=ctx.scene.ck;old=d.copy()
        if b.mode!='OBJECT':raise ValueError('Object Mode에서 실행하세요.')
        d.update(smooth=s.smooth,iterations=s.iterations,smooth_mode=s.smooth_mode)
        put(b,d)
        try:
            if evaluate(b,ctx,True,False) is None:raise ValueError('변형 갱신을 완료하지 못했습니다.')
        except Exception:
            put(b,old);raise

class CK_OT_shade_smooth(SafeOp,Operator):
    bl_idname='ck.shade_smooth';bl_label=_i18n.english('부드러운 셰이딩');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx)
        if b.mode!='OBJECT':raise ValueError('Object Mode에서 실행하세요.')
        for p in b.data.polygons:p.use_smooth=True
        b.data.update()

class CK_OT_preview_subdiv(SafeOp,Operator):
    bl_idname='ck.preview_subdiv';bl_label=_i18n.english('세분화 미리보기 적용');bl_options={'REGISTER','UNDO'}
    def run(self,ctx):
        b=require_body(ctx);level=ctx.scene.ck.preview_subdiv
        if b.mode!='OBJECT':raise ValueError('Object Mode에서 실행하세요.')
        name=b.get('ck_preview_subdiv_name','');mod=b.modifiers.get(name) if name else None
        if mod and mod.type!='SUBSURF':raise ValueError('미리보기 modifier 이름 충돌')
        if level==0:
            if mod:b.modifiers.remove(mod)
            if 'ck_preview_subdiv_name' in b:del b['ck_preview_subdiv_name']
            return
        if not mod:
            if any(m.type=='SUBSURF' for m in b.modifiers):raise ValueError('기존 Subdivision modifier를 사용하세요. 중복 추가하지 않습니다.')
            mod=b.modifiers.new('CK Preview Subdivision','SUBSURF');b['ck_preview_subdiv_name']=mod.name
        mod.levels=level;mod.render_levels=0;mod.show_render=False;mod.show_viewport=True

def fold(layout,s,prop,title,icon='NONE'):
    row=layout.row(align=True);row.prop(s,prop,text=_i18n.display(title),icon='TRIA_DOWN' if getattr(s,prop) else 'TRIA_RIGHT',emboss=False)
    return layout.box() if getattr(s,prop) else None

def status_box(l,s):
    message=LAST_ERROR or s.status
    if not message:return
    row=l.row();row.alert=bool(LAST_ERROR or message.startswith('오류:'))
    row.label(text=_i18n.display(message[:95]),icon='ERROR' if row.alert else 'INFO')
    if LAST_ERROR:
        if 'Basis' in LAST_ERROR or '토폴로지' in LAST_ERROR:
            l.operator('ck.rebase_master',text=_i18n.display('수정된 Basis 적용'));l.operator('ck.clean_copy',text=_i18n.display('일반 메시로 복제'))
        l.operator('ck.refresh',text=_i18n.display('오류 해결 후 다시 계산'),icon='FILE_REFRESH')

class CK_OT_final_solver(SafeOp,Operator):
    bl_idname='ck.final_solver';bl_label=_i18n.english('정밀 솔버 설정');bl_options={'REGISTER','UNDO'}
    feature:EnumProperty(items=_i18n.items([('FRAME','표면 국소 축',''),('VOLUME','닫힌 셸 체적 보존',''),('COLLISION','신규 겹침 자동 복구',''),('STRUCTURE','인체 단면 크기 변형',''),('POLISH','얼굴 경계 품질 보정','')]),default='FRAME')
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=meta(b);neutral_controls(b,d,c['handles'])
        key={'FRAME':'surface_frame','VOLUME':'physical_volume','COLLISION':'collision_repair','STRUCTURE':'structure_scale','POLISH':'face_polish'}[self.feature]
        enable=not d.get(key,False)
        if self.feature=='FRAME' and enable and d.get('morph_engine')!='ADAPTIVE':raise ValueError('먼저 2단계 정밀 엔진을 적용하세요.')
        if self.feature=='COLLISION' and enable:overlap_query(c)
        if self.feature=='STRUCTURE' and enable and not structure.prepare(c['base'],d['controls'],d['plane'],c['protect']):raise ValueError('전신 HEAD / WAIST / PELVIS_VOLUME 기준점을 먼저 확인하세요.')
        previous=meta(b);d[key]=enable;put(b,d)
        try:evaluate(b,ctx,True,False)
        except Exception:
            put(b,previous)
            raise
        self.report({'INFO'},_i18n.display('정밀 솔버 기능 '+('켜짐' if enable else '꺼짐')))


class CK_OT_quick_shape(SafeOp,Operator):
    bl_idname='ck.quick_shape';bl_label=_i18n.english('수치 형태 조절');bl_options={'REGISTER','UNDO'}
    action:EnumProperty(name=_i18n.english('형태'),items=_i18n.items([(k,v[-1],'') for k,v in quick_shape.SPECS.items()]),default='HEAD_WIDTH')
    value:FloatProperty(name=_i18n.english('기준 대비 변화 (%)'),min=-40,max=40,default=0,precision=2)
    area:BoolProperty(name=_i18n.english('X/Y 단면 면적 비율 유지'),default=False)
    def invoke(self,ctx,event):return ctx.window_manager.invoke_props_dialog(self,width=380)
    def draw(self,ctx):
        l=self.layout;l.prop(self,'action');l.prop(self,'value',slider=True);spec=quick_shape.SPECS[self.action]
        if spec[1]=='S' and spec[2] in (0,1) and spec[0] in {'WAIST','PELVIS_VOLUME','RIBCAGE','NECK'}:l.prop(self,'area')
        l.label(text=_i18n.display('크기: 기준 대비 % / 이동: 기준 길이 대비 %'))
        l.label(text=_i18n.display('0은 해당 축만 기준값으로 복귀'))
        if spec[1]!='S':l.label(text=_i18n.display('얼굴 이동 ±15%, 몸체 이동 ±8% 이내'))
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=c['d'];h=c['handles']
        if b.mode!='OBJECT' or PAINT:raise ValueError('Object 모드에서 실행하세요.')
        previous={i:arr(local_matrix(o,b)) for i,o in h.items()};spec=quick_shape.SPECS[self.action]
        area=self.area and spec[1]=='S' and spec[2] in (0,1) and spec[0] in {'WAIST','PELVIS_VOLUME','RIBCAGE','NECK'}
        target=quick_shape.targets(c['base'],d['controls'],previous,d['plane'],-1 if ctx.scene.ck.wizard_front=='NEG' else 1,self.action,self.value,area,ctx.scene.ck.wizard_head_only,ctx.scene.ck.wizard_bust_fraction)
        if any(h[i].parent!=b for i in target):raise ValueError('독립 조작점만 수치 조절 가능합니다.')
        if area and (not d.get('structure_scale',False) or not set(target)<=structure.prepare(c['base'],d['controls'],d['plane'],c['protect']).keys()):raise ValueError('인체 단면 변형 및 AUTO 단면 등록 필요')
        try:
            for i,m in target.items():set_local(h[i],b,Matrix(m.tolist()))
            ctx.view_layer.update();result=evaluate(b,ctx,True,False)
            if result is None:raise ValueError('형태 계산 실패')
        except Exception:
            for i in target:set_local(h[i],b,Matrix(previous[i].tolist()))
            ctx.view_layer.update();evaluate(b,ctx,True,False);raise
        self.report({'INFO'},_i18n.display('수치 조절 완료 / 제한 적용 여부는 정밀 솔버 상태 확인'))


class CK_OT_face_profile(SafeOp,Operator):
    bl_idname='ck.face_profile';bl_label=_i18n.english('얼굴 형태 프리셋 적용');bl_options={'REGISTER','UNDO'}
    profile:EnumProperty(items=_i18n.items([(k,v[0],'') for k,v in quick_shape.PROFILES.items()]),default='STYLIZED')
    strength:FloatProperty(name=_i18n.english('강도'),min=0,max=1,default=.75,subtype='FACTOR')
    def invoke(self,ctx,event):return ctx.window_manager.invoke_props_dialog(self,width=360)
    def draw(self,ctx):
        self.layout.prop(self,'profile');self.layout.prop(self,'strength')
        self.layout.label(text=_i18n.display('등록점 기반 수치 조합 · 수동 미세 조절 가능'))
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=c['d'];s=ctx.scene.ck;h=c['handles']
        if b.mode!='OBJECT' or PAINT:raise ValueError('Object 모드 필요')
        previous={k:arr(local_matrix(o,b)) for k,o in h.items()}
        target,applied=quick_shape.profile_targets(c['base'],d['controls'],previous,d['plane'],-1 if s.wizard_front=='NEG' else 1,self.profile,self.strength,s.wizard_head_only,s.wizard_bust_fraction)
        try:
            for i,m in target.items():set_local(h[i],b,Matrix(m.tolist()))
            ctx.view_layer.update()
            result=evaluate(b,ctx,True,False)
            if result is None or not np.isfinite(result).all():raise ValueError('프리셋 계산 실패')
            if self.strength>0 and np.max(np.abs(result-c['base']))<1e-6:raise ValueError('안전 제한으로 변형이 소실되었습니다.')
        except Exception:
            for i in target:set_local(h[i],b,Matrix(previous[i].tolist()))
            ctx.view_layer.update();evaluate(b,ctx,True,False);raise
        self.report({'INFO'},_i18n.display(f'{len(applied)}개 얼굴 항목 적용'))

class CK_OT_proportion_shape(SafeOp,Operator):
    bl_idname='ck.proportion_shape';bl_label=_i18n.english('신체 길이 Shape Key 만들기');bl_options={'REGISTER','UNDO'}
    name:StringProperty(name=_i18n.english('Shape Key 이름'),default='Body Proportion')
    thigh:FloatProperty(name=_i18n.english('허벅지 길이 %'),min=-20,max=20,default=0)
    calf:FloatProperty(name=_i18n.english('종아리 길이 %'),min=-20,max=20,default=0)
    torso:FloatProperty(name=_i18n.english('몸통 길이 %'),min=-20,max=20,default=0)
    def invoke(self,ctx,event):return ctx.window_manager.invoke_props_dialog(self,width=380)
    def draw(self,ctx):
        l=self.layout
        for k in ('name','thigh','calf','torso'):l.prop(self,k)
        l.label(text=_i18n.display('중립 상태에서 생성 · 기존 메시 수정 없음'))
        l.label(text=_i18n.display('표준 Shape Key 값 0으로 저장'))
    def run(self,ctx):
        b=require_body(ctx);d=meta(b);c=get_cache(b);neutral_controls(b,d,c['handles'])
        name=self.name.strip()
        if not name or name.startswith('CK_') or b.data.shape_keys.key_blocks.get(name):raise ValueError('고유한 Shape Key 이름 필요')
        a=c['base'];knots,shoulder=proportion.landmarks(a,d['controls'],d['plane'])
        arm=np.zeros(len(a))
        for side in (-1,1):
            ids=[k for k,v in d['controls'].items() if v.get('region')=='SHOULDER' and side*(v['rest'][0][3]-d['plane'])>0]
            if len(ids)!=1 or d['controls'][ids[0]].get('weight_method')!='ARM_CHAIN':raise ValueError('양쪽 어깨 ARM_CHAIN 웨이트를 먼저 확인하세요.')
            np.maximum(arm,c['weights'][ids[0]],out=arm)
        if np.max(arm)<.95:raise ValueError('팔 연결 웨이트가 불충분합니다.')
        weight_seams(c)
        scales=1+np.array([self.calf,self.thigh,self.torso])/100
        result=proportion.deform(a,knots,shoulder,scales,arm,c['protect'],c['seam_batches'])
        ref=adaptive_engine.distortion_reference(a,c['edges'],c['triangles'])
        result,stats=proportion.solve(a,result,knots,arm,c['protect'],c['seam_batches'],ref,c['smooth_graph'],overlap_query(c),c['triangles'])
        # Verify optimized overlap against the full model before publishing a shape key.
        result=result.astype(np.float32).astype(float)
        if overlap_query(c,True)(result) or any(adaptive_engine.distortion_counts(result,ref)):raise ValueError('길이 변형의 최종 전체 교차 검사 실패')
        stats['rigid_numerical_candidates']=c['geometry_ref'].get('last_rigid_overlap_candidates',0)
        c['proportion_metrics']=stats
        key=b.shape_key_add(name=name,from_mix=False);key.relative_key=b.data.shape_keys.reference_key
        key.data.foreach_set('co',np.asarray(result,np.float32).ravel());key.value=0.;b.data.update()
        self.report({'INFO'},_i18n.display(f"길이 Shape Key 생성 / 국소 보정 RMS {stats['rms_mm']:.3f} mm"))


class CK_OT_face_silhouette(SafeOp,Operator):
    bl_idname='ck.face_silhouette';bl_label=_i18n.english('얼굴 실루엣 Shape Key 만들기');bl_options={'REGISTER','UNDO'}
    name:StringProperty(name=_i18n.english('Shape Key 이름'),default='Face Silhouette')
    jaw:FloatProperty(name=_i18n.english('하악 윤곽 폭 %'),min=-30,max=30,default=-20)
    cheek:FloatProperty(name=_i18n.english('광대 윤곽 폭 %'),min=-30,max=30,default=8)
    upper:FloatProperty(name=_i18n.english('상부 두상 폭 %'),min=-30,max=30,default=8)
    length:FloatProperty(name=_i18n.english('하안면 길이 %'),min=-30,max=30,default=-8)
    def invoke(self,ctx,event):return ctx.window_manager.invoke_props_dialog(self,width=380)
    def draw(self,ctx):
        l=self.layout
        for k in ('name','jaw','cheek','upper','length'):l.prop(self,k)
        l.label(text=_i18n.display('중립에서 생성 · 표준 Shape Key 값 0'))
        l.label(text=_i18n.display('턱·광대·눈 중심 기준점 확인 필요'))
    def run(self,ctx):
        b=require_body(ctx);d=meta(b);c=get_cache(b);neutral_controls(b,d,c['handles'])
        name=self.name.strip()
        if not name or name.startswith('CK_') or b.data.shape_keys.key_blocks.get(name):raise ValueError('고유 Shape Key 이름 필요')
        a=c['base'];weight_seams(c);front=-1 if ctx.scene.ck.wizard_front=='NEG' else 1
        raw=silhouette.deform(a,d['controls'],d['plane'],front,np.array([self.jaw,self.cheek,self.upper,self.length])/100,c['protect'],c['seam_batches'])
        ref=adaptive_engine.distortion_reference(a,c['edges'],c['triangles'])
        x,stats=silhouette.solve(a,raw,ref,c['smooth_graph'],c['protect'],c['seam_batches'],overlap_query(c),c['triangles'])
        x=x.astype(np.float32).astype(float)
        if overlap_query(c,True)(x) or any(adaptive_engine.distortion_counts(x,ref)):raise ValueError('얼굴 실루엣 최종 전체 검사 실패')
        c['silhouette_metrics']=stats
        key=b.shape_key_add(name=name,from_mix=False);key.relative_key=b.data.shape_keys.reference_key
        key.data.foreach_set('co',np.asarray(x,np.float32).ravel());key.value=0.;b.data.update()
        self.report({'INFO'},_i18n.display('얼굴 실루엣 Shape Key 생성'))


def detail_key_name(b,name):
    name=name.strip()
    if not name or name.startswith('CK_') or b.data.shape_keys.key_blocks.get(name):raise ValueError('고유 Shape Key 이름 필요')
    return name

def detail_key_write(b,name,x):
    key=b.shape_key_add(name=name,from_mix=False);key.relative_key=b.data.shape_keys.reference_key
    key.data.foreach_set('co',np.asarray(x,np.float32).ravel());key.value=0.;b.data.update()

def detail_fixed(c):
    locked=c['protect']>1e-8
    for k,v in c['d']['controls'].items():
        if v.get('weight_source')!='AUTO':locked|=c['weights'][k]>1e-8
    return locked

class CK_OT_eye_detail_shape(SafeOp,Operator):
    bl_idname='ck.eye_detail_shape';bl_label=_i18n.english('눈매·눈꺼풀 세밀 Shape Key');bl_options={'REGISTER','UNDO'}
    name:StringProperty(name=_i18n.english('Shape Key 이름'),default='Eye Detail')
    width:FloatProperty(name=_i18n.english('눈 폭 %'),min=-30,max=30,default=0)
    upper:FloatProperty(name=_i18n.english('윗눈꺼풀 열림 %'),min=-30,max=30,default=12)
    lower:FloatProperty(name=_i18n.english('아랫눈꺼풀 열림 %'),min=-30,max=30,default=0)
    tilt:FloatProperty(name=_i18n.english('눈꼬리 각도 (도)'),min=-15,max=15,default=3)
    side:EnumProperty(name=_i18n.english('대상'),items=_i18n.items([('BOTH','등록된 양쪽',''),('LEFT','+X',''),('RIGHT','-X','')]),default='BOTH')
    def invoke(self,ctx,event):return ctx.window_manager.invoke_props_dialog(self,width=380)
    def draw(self,ctx):
        for k in ('name','side','width','upper','lower','tilt'):self.layout.prop(self,k)
        self.layout.label(text=_i18n.display('안구 소켓은 눈꺼풀 테두리에서 떨어진 주변 피부에 등록'))
        self.layout.label(text=_i18n.display('파츠 탭에서 안구 및 눈꺼풀 테두리 먼저 등록'))
        self.layout.label(text=_i18n.display('중립에서 표준 Shape Key 생성 · 안전 제한 표시'))
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=c['d'];neutral_controls(b,d,c['handles']);name=detail_key_name(b,self.name)
        a=c['base'];weight_seams(c);fixed=detail_fixed(c);plans=[]
        for p in d['parts'].values():
            if p.get('mode') not in {'SURFACE','CURVE_FIT'}:fixed[np.asarray(p.get('indices',[]),int)]=True
        for pid,p in d['parts'].items():
            if not p.get('lid_rim'):continue
            points=eye_proxy_points(c,pid,a);center,_,_=eye.sphere_proxy(points);side=1 if center[0]>d['plane'] else -1
            if self.side!='BOTH' and self.side!=('LEFT' if side>0 else 'RIGHT'):continue
            surf=eye_surface_query(c,pid,points) if p.get('lid_surface',False) else None
            plans.append((pid,p,points,surf,side))
        if not plans:raise ValueError('먼저 안구 및 눈꺼풀 테두리를 등록하세요.')
        def make(f):
            x=a.copy();metrics={};claimed=np.zeros(len(a),bool);rim_ids=[]
            for pid,p,points,surf,side in plans:
                lock=fixed.copy()
                for other,node in d['parts'].items():
                    if other!=pid and node.get('lid_rim'):lock[np.asarray(node['lid_rim'],int)]=True
                y,ids,target,active=detail_shapes.eye_field(a,points,p['lid_rim'],surf,c['smooth_graph'],lock|claimed,c['seam_batches'],side,self.width*f/100,self.upper*f/100,self.lower*f/100,self.tilt*f)
                x+=y-a;claimed|=active;rim_ids.extend(ids.tolist())
                err=float(np.sqrt(np.mean(np.sum((y[ids]-target)**2,axis=1))))
                if err>max(1e-6,float(np.sqrt(np.mean(np.sum((target-a[ids])**2,axis=1))))*.10):raise ValueError('눈꺼풀 테두리 목표 오차 초과')
                center,radius,_=eye.sphere_proxy(points)
                def gaps(coords):
                    v=coords[ids]-center;length=np.linalg.norm(v,axis=1)
                    return length-(radius if surf is None else surf(v/length[:,None]))
                gap_error=float(np.max(np.abs(gaps(y)-gaps(a))))
                if gap_error>radius*.005:raise ValueError('눈꺼풀 표면 간격 오차 초과')
                metrics[pid]={'rim':len(ids),'target_error_mm':err*1000,'max_gap_error_mm':gap_error*1000,'moved_vertices':int(np.count_nonzero(np.any(y!=a,axis=1)))}
            x,repair=detail_shapes.repair_eye_transition(a,x,ref,c['smooth_graph'],fixed,rim_ids,claimed,c['seam_batches'])
            return x,{'eyes':metrics,'transition_repair_rms_mm':repair}
        ref=adaptive_engine.distortion_reference(a,c['edges'],c['triangles'])
        x,metrics=detail_shapes.safe_key(a,make,fixed,ref,overlap_query(c,True),adaptive_engine.distortion_counts,minimum=.25)
        detail_key_write(b,name,x);c['eye_detail_metrics']=metrics
        self.report({'WARNING'} if metrics['factor']<1 else {'INFO'},_i18n.display(f"눈매 Shape Key 생성 / 적용 강도 {metrics['factor']:.0%}"))

class CK_OT_body_detail_shape(SafeOp,Operator):
    bl_idname='ck.body_detail_shape';bl_label=_i18n.english('몸체 단면·팔다리 둘레 Shape Key');bl_options={'REGISTER','UNDO'}
    name:StringProperty(name=_i18n.english('Shape Key 이름'),default='Body Detail')
    region:EnumProperty(items=_i18n.items([('TORSO','몸통 단면',''),('UPPER_ARM','위팔 둘레',''),('FOREARM','아래팔 둘레',''),('THIGH','허벅지 둘레',''),('CALF','종아리 둘레','')]),default='TORSO')
    amount:FloatProperty(name=_i18n.english('둘레 반경 변화 %'),min=-30,max=30,default=10)
    chest_width:FloatProperty(name=_i18n.english('가슴 폭 %'),min=-30,max=30,default=8)
    chest_depth:FloatProperty(name=_i18n.english('가슴 깊이 %'),min=-30,max=30,default=5)
    waist_width:FloatProperty(name=_i18n.english('허리 폭 %'),min=-30,max=30,default=-8)
    waist_depth:FloatProperty(name=_i18n.english('허리 깊이 %'),min=-30,max=30,default=-4)
    hip_width:FloatProperty(name=_i18n.english('골반 폭 %'),min=-30,max=30,default=6)
    hip_depth:FloatProperty(name=_i18n.english('골반 깊이 %'),min=-30,max=30,default=4)
    def invoke(self,ctx,event):return ctx.window_manager.invoke_props_dialog(self,width=380)
    def draw(self,ctx):
        l=self.layout;l.prop(self,'name');l.prop(self,'region')
        if self.region=='TORSO':
            for k in ('chest_width','chest_depth','waist_width','waist_depth','hip_width','hip_depth'):l.prop(self,k)
        else:l.prop(self,'amount')
        l.label(text=_i18n.display('중립 상태 · 기존 관절/길이 유지 · 값 0 저장'))
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=c['d'];neutral_controls(b,d,c['handles']);name=detail_key_name(b,self.name)
        a=c['base'];plane=d['plane'];h=float(np.ptp(a[:,2]));controls=d['controls'];fixed=detail_fixed(c);weight_seams(c)
        arm=np.zeros(len(a));plans=[]
        for side in (-1,1):
            k,sh=detail_shapes.anchor(controls,'SHOULDER',plane,side)
            if controls[k].get('weight_method')!='ARM_CHAIN':raise ValueError('양쪽 어깨 ARM_CHAIN 웨이트 필요')
            np.maximum(arm,c['weights'][k],out=arm)
            if self.region in {'UPPER_ARM','FOREARM'}:
                e,el=detail_shapes.anchor(controls,'ELBOW',plane,side);w,wr=detail_shapes.anchor(controls,'WRIST',plane,side)
                if any(controls[i].get('weight_method')!='ARM_CHAIN' for i in (e,w)):raise ValueError('팔꿈치·손목 체인 웨이트 필요')
                start,end=(sh,el) if self.region=='UPPER_ARM' else (el,wr)
                mask=c['weights'][k] if self.region=='UPPER_ARM' else c['weights'][e]
                plans.append((start,end,mask*(side*(a[:,0]-plane)>0)))
            elif self.region in {'THIGH','CALF'}:
                _,kn=detail_shapes.anchor(controls,'KNEE',plane,side);_,an=detail_shapes.anchor(controls,'ANKLE',plane,side)
                profile=body_chain.detect(a,plane)
                mask=body_chain.leg_component(a,weight_graph(c,True),profile,side)
                if mask is None:raise ValueError('분리된 하체 체인을 확인하세요.')
                if self.region=='CALF':start,end=kn,an
                else:
                    _,hip=detail_shapes.anchor(controls,'PELVIS_VOLUME',plane)
                    z=hip[2]-.045*h;band=mask&(np.abs(a[:,2]-z)<.025*h)
                    if band.sum()<8:raise ValueError('허벅지 상단 단면 부족')
                    start=np.median(a[band],axis=0);start[2]=z;end=kn
                plans.append((start,end,mask*(1-arm)))
        def make(f):
            delta=np.zeros_like(a);support=np.zeros(len(a),bool)
            if self.region=='TORSO':
                delta=detail_shapes.torso(a,controls,plane,arm,np.array([self.hip_width,self.waist_width,self.chest_width])*f/100,np.array([self.hip_depth,self.waist_depth,self.chest_depth])*f/100)
                support=np.any(delta!=0,axis=1)
            else:
                for start,end,mask in plans:
                    dd,w=detail_shapes.segment(a,start,end,mask,self.amount*f/100)
                    delta+=dd;support|=w>1e-8
            x=final_solver.share_correction(a,a+delta,support&~fixed,c['seam_batches'])
            metrics={'region':self.region,'moved_vertices':int(np.count_nonzero(np.any(x!=a,axis=1)))}
            if self.region=='TORSO':
                metrics['max_vertical_error_mm']=float(np.max(np.abs(x[:,2]-a[:,2]))*1000)
            else:
                metrics['segments']=[]
                for start,end,mask in plans:
                    _,w=detail_shapes.segment(a,start,end,mask,self.amount*f/100)
                    axis=(end-start)/np.linalg.norm(end-start);v=a-start
                    radial=v-(v@axis)[:,None]*axis
                    ids=(w>.65)&~fixed&(np.linalg.norm(radial,axis=1)>1e-8)
                    if ids.sum()<4:raise ValueError('세밀 변형 중심부 표본 부족')
                    vx=x[ids]-start;rx=vx-(vx@axis)[:,None]*axis
                    ratio=np.linalg.norm(rx,axis=1)/np.linalg.norm(radial[ids],axis=1)-1
                    target=self.amount*f/100
                    achieved=float(np.median(ratio))
                    if target and achieved/target<.55:raise ValueError('세밀 변형 반응 부족')
                    metrics['segments'].append({'core_vertices':int(ids.sum()),'median_radial_percent':achieved*100,'max_axial_error_mm':float(np.max(np.abs((x[ids]-a[ids])@axis))*1000)})
            return x,metrics
        ref=adaptive_engine.distortion_reference(a,c['edges'],c['triangles'])
        x,metrics=detail_shapes.safe_key(a,make,fixed,ref,overlap_query(c,True),adaptive_engine.distortion_counts)
        detail_key_write(b,name,x);c['body_detail_metrics']=metrics
        self.report({'INFO'},_i18n.display(f"몸체 세밀 Shape Key 생성 / 적용 강도 {metrics['factor']:.0%}"))


def write_bend_path(b,name,y,aux):
    """Commit new relative keys together. No changes to old keys or rig."""
    keys=b.data.shape_keys
    if not keys or not keys.use_relative:
        raise ValueError('상대 Shape Key가 필요합니다.')
    name=detail_key_name(b,name)
    old_index=b.active_shape_key_index
    created=[]
    driver_added=False
    try:
        def create(label,coords):
            k=b.shape_key_add(name=label,from_mix=False)
            created.append(k)
            k.relative_key=keys.reference_key
            k.data.foreach_set('co',np.asarray(coords,np.float32).ravel())
            k.value=0.
            return k
        main=create(name,y)
        helper=None
        if aux is not None:
            helper=create('CK_BendArc_'+main.name,aux)
            path=helper.path_from_id('value')
            if keys.animation_data and keys.animation_data.drivers.find(path):
                raise ValueError('기존 드라이버 경로와 겹칩니다.')
            drv=helper.driver_add('value').driver
            driver_added=True
            drv.type='SCRIPTED'
            var=drv.variables.new()
            var.name='v'
            var.type='SINGLE_PROP'
            target=var.targets[0]
            target.id_type='KEY'
            target.id=keys
            target.data_path=main.path_from_id('value')
            drv.expression='4*v*(1-v)'
        b.data.update()
        return main,helper
    except Exception:
        if driver_added:helper.driver_remove('value')
        for k in reversed(created):b.shape_key_remove(k)
        b.active_shape_key_index=old_index
        raise


class CK_OT_bend_key(SafeOp,Operator):
    bl_idname='ck.bend_key';bl_label=_i18n.english('관절 굽힘 독립 Shape Key');bl_options={'REGISTER','UNDO'}
    name:StringProperty(name=_i18n.english('새 키 이름'),default='Joint Bend')
    source:StringProperty(name=_i18n.english('체형 키 (공백: Basis)'),default='')
    region:EnumProperty(name=_i18n.english('관절'),items=_i18n.items([('BOTH','무릎과 팔꿈치',''),('KNEE','무릎',''),('ELBOW','팔꿈치','')]))
    allow_corrective:BoolProperty(name=_i18n.english('중간 굽힘 자동 보정 허용'),default=False,
        description=_i18n.english('90° 초과에서 단일 키가 검증에 실패할 때만 보조 키와 드라이버를 추가합니다. 내보내기 전에 확인하세요.'))
    angle:FloatProperty(name=_i18n.english('굽힘 각도 °'),default=90,min=1,max=120)
    def invoke(self,ctx,event):return ctx.window_manager.invoke_props_dialog(self,width=430)
    def draw(self,ctx):
        l=self.layout;l.prop(self,'name');l.prop(self,'source');l.prop(self,'region');l.prop(self,'angle')
        if self.angle>90:
            l.prop(self,'allow_corrective')
            if self.allow_corrective:l.label(text=_i18n.display('필요 시 CK_BendArc 보조 키와 드라이버가 추가됩니다.'))
        l.label(text=_i18n.display('체형 포함 독립 키 · 다른 키와 혼합 금지'),icon='INFO')
        l.label(text=_i18n.display('양측 T/A자용 · 골격이나 수동 웨이트를 수정하지 않습니다.'))
    def run(self,ctx):
        from . import bend_key
        b=require_body(ctx);c=get_cache(b);d=c['d'];neutral_controls(b,d,c['handles'])
        name=detail_key_name(b,self.name);a=c['base'];x=a.copy();fixed=detail_fixed(c)
        if self.source.strip():
            keys=b.data.shape_keys;k=keys.key_blocks.get(self.source.strip())
            if not k or k.name.startswith('CK_') or k.relative_key!=keys.reference_key or k.vertex_group:
                raise ValueError('Basis 기준 일반 체형 키 이름을 확인하세요.')
            buf=np.empty(a.size,np.float32);k.data.foreach_get('co',buf);x=buf.reshape(-1,3).astype(float)
        plan=large_body.prepare(a,d['controls'],d['plane'],c['weights'],weight_graph(c,True))
        ref=adaptive_engine.distortion_reference(a,c['edges'],c['triangles'])
        y,_,aux=bend_key.solve_path(a,x,plan,self.angle,-1 if ctx.scene.ck.wizard_front=='NEG' else 1,
                           fixed,c['seam_batches'],ref,overlap_query(c,True),self.region,self.allow_corrective)
        main,helper=write_bend_path(b,name,y,aux)
        if helper is not None:
            self.report({'INFO'},_i18n.display(f'{main.name}만 조절하세요. {helper.name}은 자동 보정용입니다.'))
            return
        self.report({'INFO'},_i18n.display('독립 굽힘 키 생성 · 다른 키는 0으로 유지하세요.'))

class CK_OT_large_body(SafeOp,Operator):
    bl_idname='ck.large_body';bl_label=_i18n.english('대폭 체형 변형 Shape Key');bl_options={'REGISTER','UNDO'}
    name:StringProperty(name=_i18n.english('Shape Key 이름'),default='Large Body')
    shoulder:FloatProperty(name=_i18n.english('어깨 폭 %'),min=-50,max=50,default=25)
    chest:FloatProperty(name=_i18n.english('흉곽 폭 %'),min=-50,max=50,default=20)
    waist:FloatProperty(name=_i18n.english('허리 폭 %'),min=-50,max=50,default=-25)
    hip:FloatProperty(name=_i18n.english('골반 폭 %'),min=-50,max=50,default=15)
    depth:FloatProperty(name=_i18n.english('몸통 깊이 %'),min=-50,max=50,default=10)
    arm_radius:FloatProperty(name=_i18n.english('팔 반경 %'),min=-50,max=50,default=15)
    leg_radius:FloatProperty(name=_i18n.english('다리 반경 %'),min=-50,max=50,default=10)
    upper_arm:FloatProperty(name=_i18n.english('위팔 길이 %'),min=-40,max=40,default=0)
    forearm:FloatProperty(name=_i18n.english('아래팔 길이 %'),min=-40,max=40,default=0)
    thigh:FloatProperty(name=_i18n.english('허벅지 길이 %'),min=-40,max=40,default=15)
    calf:FloatProperty(name=_i18n.english('종아리 길이 %'),min=-40,max=40,default=15)
    torso:FloatProperty(name=_i18n.english('몸통 길이 %'),min=-40,max=40,default=-10)
    neck:FloatProperty(name=_i18n.english('목 길이 %'),min=-40,max=40,default=0)
    allow_clearance_pose:BoolProperty(name=_i18n.english('충돌 시 팔 간격 조정 허용'),default=True,description=_i18n.english('변형 강도를 줄이기 전에 어깨 중심의 최소 팔 벌림(최대 16도)을 검사합니다. 원래 자세를 고정하려면 끄세요.'))
    def invoke(self,ctx,event):return ctx.window_manager.invoke_props_dialog(self,width=430)
    def draw(self,ctx):
        l=self.layout;l.prop(self,'name')
        for label,items in [('몸체 단면',('shoulder','chest','waist','hip','depth')),('팔다리 두께',('arm_radius','leg_radius')),('길이',('upper_arm','forearm','thigh','calf','torso','neck'))]:
            box=l.box();box.label(text=_i18n.display(label))
            for k in items:box.prop(self,k)
        l.prop(self,'allow_clearance_pose')
        l.label(text=_i18n.display('중립 상태 · 부위별 적용 강도 자동 검증 / 값 0 저장'))
        l.label(text=_i18n.display('기존 골격의 자동 재설정은 지원하지 않음'))
    def run(self,ctx):
        b=require_body(ctx);c=get_cache(b);d=c['d'];neutral_controls(b,d,c['handles']);name=detail_key_name(b,self.name)
        a=c['base'];fixed=detail_fixed(c);weight_seams(c)
        plan=large_body_quality.prepare(a,d['controls'],d['plane'],c['weights'],weight_graph(c,True))
        values=np.array([getattr(self,k) for k in large_body.NAMES])/100
        ref=adaptive_engine.distortion_reference(a,c['edges'],c['triangles'])
        x,metrics=large_body_quality.solve(a,plan,values,fixed,c['seam_batches'],ref,c['smooth_graph'],overlap_query(c),c['triangles'],overlap_query(c,True),front=-1 if ctx.scene.ck.wizard_front=='NEG' else 1,allow_clearance_pose=self.allow_clearance_pose)
        detail_key_write(b,name,x);c['large_body_metrics']=metrics
        clearance=metrics.get('clearance_pose')
        note=f" · 팔 간격 {clearance['degrees']:.0f}도 조정 후보" if clearance else ''
        self.report({'WARNING'} if metrics['factor']<1 or clearance else {'INFO'},_i18n.display(f"대폭 체형 Shape Key 생성 / 평균 적용 {metrics['mean_factor']:.0%} · 최소 {metrics['factor']:.0%}"+note))

class CK_OT_inspect_intersections(SafeOp,Operator):
    bl_idname='ck.inspect_intersections';bl_label=_i18n.english('메시 겹침 후보 검사');bl_options={'REGISTER'}
    def run(self,ctx):
        b=require_body(ctx);result=evaluate(b,ctx,True,False)
        if result is None:raise ValueError('Object Mode에서 검사하세요.')
        c=get_cache(b);ref=c['geometry_ref'];tri=np.asarray(c['triangles'],dtype=np.intp).reshape(-1,3)
        if len(tri)>mesh_audit.MAX_TRIANGLES:raise ValueError(f'겹침 검사는 삼각형 {mesh_audit.MAX_TRIANGLES:,}개 이하에서 실행하세요. 고밀도 모델은 검사 전용 복제본을 사용하세요.')
        groups=weight_seams(c);rep=mesh_audit.representatives(len(c['base']),groups)
        def overlaps(a):
            tree=BVHTree.FromPolygons([Vector(v) for v in a],tri.tolist(),all_triangles=True,epsilon=0.)
            return mesh_audit.nonadjacent_pairs(tree.overlap(tree),tri,rep)
        if 'baseline_overlap_pairs' not in ref:ref['baseline_overlap_pairs']=overlaps(c['base'])
        before=ref['baseline_overlap_pairs'];after=overlaps(result)
        added=after-before
        s=ctx.scene.ck;s.status=f'비인접 겹침 후보 신규 {len(added)} / 기존 {len(before)} / 현재 {len(after)}'
        self.report({'WARNING'} if added else {'INFO'},_i18n.display(s.status+' (관통 가능성 진단, 완전한 충돌 판정 아님)'))


def draw_advanced_morph(l,s,b):
    box=l.box();box.label(text=_i18n.display('수동 등록 / 정밀 설정'));box.prop(s,'region')
    if s.region in {'CUSTOM','CUSTOM_VOLUME'}:box.prop(s,'custom_name')
    box.prop(s,'kind');box.operator('ck.face_radius');box.prop(s,'radius');box.prop(s,'hardness')
    if not wizard.centered(s.region):box.prop(s,'make_pair')
    else:box.label(text=_i18n.display('중앙 부위: 대칭 쌍 없음'))
    box.prop(s,'guided');box.operator('ck.pick',icon='EYEDROPPER');box.operator('ck.from_selection',icon='VERTEXSEL')
    box=l.box();box.label(text=_i18n.display('독립 볼륨 / 선택 영역'));box.prop(s,'volume_region');box.prop(s,'volume_side');box.prop(s,'volume_pair');box.prop(s,'volume_independent');box.prop(s,'volume_feather');box.prop(s,'volume_midline');box.prop(s,'volume_pivot_x');box.prop(s,'volume_pivot_y');box.prop(s,'volume_pivot_z');box.operator('ck.volume_patch',icon='VERTEXSEL')
    box=l.box();box.label(text=_i18n.display('웨이트 및 계층'));box.prop(s,'mirror_paint');box.operator('ck.paint',text=_i18n.display('보호 마스크 칠하기'),icon='MOD_MASK').protect=True;box.operator('ck.auto_weights');box.operator('ck.mirror_weights');box.prop(s,'patch_feather');box.operator('ck.clip_region');box.operator('ck.parent_control');box.operator('ck.parent_control',text=_i18n.display('부모 해제')).clear=True;box.operator('ck.remove_control',icon='TRASH')
    box=l.box();box.label(text=_i18n.display('변형 설정'));box.prop(s,'plane');box.prop(s,'mirror_tol');box.prop(s,'strength');box.prop(s,'enabled');box.prop(s,'smooth');box.prop(s,'iterations');box.prop(s,'blend_mode');box.prop(s,'quality_guard');box.prop(s,'reject_extreme');box.prop(s,'follow_shape_keys');box.operator('ck.read_settings');box.operator('ck.settings')
    box.operator('ck.validate',icon='CHECKMARK');box.operator('ck.inspect_intersections',icon='VIEWZOOM')
    d=meta(b);box=l.box();box.label(text=_i18n.display('정밀 솔버 / 중립 상태에서 전환'))
    for feature,key,label in [('FRAME','surface_frame','표면 회전축 추종'),('VOLUME','physical_volume','닫힌 셸 체적 보존'),('COLLISION','collision_repair','신규 겹침 자동 복구'),('STRUCTURE','structure_scale','인체 단면 크기 변형'),('POLISH','face_polish','얼굴 경계 품질 보정')]:
        box.operator('ck.final_solver',text=_i18n.display(label+(' 끄기' if d.get(key,False) else ' 켜기'))).feature=feature
    box.label(text=_i18n.display('체적·겹침 복구는 계산량 증가 가능'))

def draw_advanced_parts(l,s,b,d,pid):
    sockets=l.box();sockets.label(text=_i18n.display('중심 / 하위 다점 소켓'));sockets.prop(s,'socket_name');sockets.prop(s,'socket_mode');sockets.prop(s,'socket_child');sockets.operator('ck.add_socket',icon='ADD')
    for sid,node in d.get('sockets',{}).items():
        parent=d.get('sockets',{}).get(node.get('parent'),{}).get('label','')
        row=sockets.row(align=True);row.operator('ck.select_socket',text=_i18n.display((parent+' → ' if parent else '')+node['label']),depress=s.socket_id==sid).socket=sid;row.operator('ck.socket_parent_candidate',text=_i18n.display('부모'),depress=s.socket_parent_id==sid).socket=sid
    sockets.operator('ck.socket_guide');sockets.operator('ck.socket_anchors');sockets.operator('ck.mirror_socket');sockets.operator('ck.reparent_socket');sockets.operator('ck.reparent_socket',text=_i18n.display('부모 해제')).clear=True;sockets.operator('ck.link_socket');sockets.operator('ck.unlink_socket');sockets.operator('ck.remove_socket')
    fit=l.box();fit.label(text=_i18n.display('눈썹 / 속눈썹 굴곡 피팅'));fit.prop(s,'curve_gap');fit.prop(s,'curve_range');fit.prop(s,'curve_strength');fit.prop(s,'curve_depth');fit.operator('ck.fit_curve',icon='MOD_SHRINKWRAP')
    if pid:
        box=l.box();box.operator('ck.refit_eye');box.operator('ck.eye_clearance');box.operator('ck.eye_rim');box.operator('ck.eye_rim',text=_i18n.display('눈꺼풀 간격 보정 해제')).clear=True;box.operator('ck.rebind_surface');box.operator('ck.mirror_part',icon='MOD_MIRROR')

def draw_wizard(l,s):
    step=wizard_step(s);total=len(wizard.steps(s.wizard_profile))
    box=l.box();box.label(text=_i18n.display(f'등록 {min(s.wizard_index+1,total)} / {total}'),icon='TRACKING')
    if step:
        box.label(text=_i18n.display(step[1]+' · '+('좌우' if step[3] else '중앙')),icon='EMPTY_AXIS')
        box.label(text=_i18n.display('G로 현재 점 이동 → 확정'))
        box.label(text=_i18n.display('큰 점: 현재 / 작은 점: 확정 완료'))
        ready=wizard_marker_ready(s,step)
        if not ready:box.label(text=_i18n.display('현재 추천점 없음: 다시 추천'),icon='ERROR')
        row=box.row(align=True);row.scale_y=1.6
        sub=row.row(align=True);sub.enabled=ready;sub.operator('ck.wizard_next',text=_i18n.display('확정 · 다음'),icon='CHECKMARK')
        row.operator('ck.wizard_next',text=_i18n.display('건너뛰기')).skip=True
        row=box.row(align=True)
        sub=row.row(align=True);sub.enabled=ready;sub.operator('ck.wizard_focus',text=_i18n.display('점 선택'))
        row.operator('ck.wizard_resuggest',text=_i18n.display('다시 추천'))
        box.prop(s,'wizard_centerline')
        box.prop(s,'wizard_show_confirmed')
        box.prop(s,'wizard_show_guide')
        if s.wizard_show_guide:
            guide=box.box();guide.label(text=_i18n.display('기준점 위치 예시'),icon='IMAGE_DATA')
            value=landmark_guide.icon(step[0])
            if value:guide.template_icon(icon_value=value,scale=7)
            else:guide.label(text=_i18n.display('그림 없음 · 아래 위치 설명 참고'),icon='INFO')
            guide.label(text=_i18n.display(landmark_guide.hint(step[0])))
            if step[0]=='GLUTE':guide.label(text=_i18n.display('후면 기준'))
            elif step[3]:guide.label(text=_i18n.display('한쪽 지정 → 양쪽 등록' if s.make_pair else '한쪽만 등록'))
            guide.label(text=_i18n.display('예시는 모델에 맞게 조정하세요.'))
        if step[0]=='ORBIT':box.label(text=_i18n.display('눈 중심: 지정한 위치 그대로 확정'),icon='INFO')
        box.prop(s,'radius',text=_i18n.display('영향 반경 (%)'))
        box.prop(s,'adaptive_weights');box.prop(s,'arm_support_enabled');box.prop(s,'body_chain_enabled')
        if step[3]:box.prop(s,'make_pair',text=_i18n.display('좌우 함께 등록'))
        sub=fold(box,s,'ui_registration',_i18n.display('추천 상세'))
        if sub:
            if s.wizard_marker:sub.prop(s.wizard_marker,'location',text=_i18n.display('위치'))
            if step[0]!='ORBIT':sub.prop(s,'wizard_snap')
            else:sub.label(text=_i18n.display('눈 중심은 표면에 붙이지 않음'))
            sub.prop(s,'kind');sub.prop(s,'hardness');sub.prop(s,'wizard_front');sub.prop(s,'wizard_bust_fraction' if s.wizard_head_only else 'wizard_head_fraction')
    manage=fold(box,s,'wizard_manage',_i18n.display('확정점 관리·삭제'))
    if manage and s.wizard_owner:
        d=meta(s.wizard_owner);items=list(d['controls'].items())
        manage.operator('ck.wizard_delete',text=_i18n.display('직전 확정 삭제'),icon='LOOP_BACK')
        page=max(1,min(s.wizard_manage_page,(len(items)+5)//6 or 1))
        if len(items)>6:manage.prop(s,'wizard_manage_page',text=_i18n.display('페이지'))
        for cid,info in items[(page-1)*6:page*6]:
            row=manage.row(align=True);row.label(text=_i18n.display(info['label']));row.operator('ck.wizard_delete',text=_i18n.display(''),icon='TRASH').control=cid
    box.operator('ck.wizard_stop',text=_i18n.display('등록 종료 · 점 유지'),icon='CHECKMARK')
    box.operator('ck.wizard_cancel',text=_i18n.display('이번 등록 취소 · 새 점 제거'),icon='X')
    if s.status:l.label(text=_i18n.display(s.status[:95]),icon='INFO')

def draw_setup(l,s,b,d):
    box=l.box();box.label(text=_i18n.display('기준점 등록'),icon='EMPTY_AXIS');box.prop(s,'wizard_profile');box.prop(s,'wizard_head_only')
    box.prop(s,'wizard_centerline');box.prop(s,'adaptive_weights');box.prop(s,'arm_support_enabled');box.prop(s,'body_chain_enabled')
    if not d['controls']:
        box.prop(s,'plane',text=_i18n.display('중심선 X'))
        row=box.row(align=True);row.operator('ck.center_plane',text=_i18n.display('적용'));row.operator('ck.center_plane',text=_i18n.display('폭 중앙 추천')).automatic=True
    row=box.row();row.scale_y=1.6;row.operator('ck.wizard_start',text=_i18n.display('등록 마법사 시작'),icon='PLAY')
    if d['controls']:
        box.label(text=_i18n.display(f"확정한 조작점 {len(d['controls'])}개 · 이어서 등록 가능"))
        draw_auto_detail(l,s,b,d)
    box.label(text=_i18n.display('메시 수정은 마스터 편집·복구에서 시작'))
    sub=fold(box,s,'ui_registration',_i18n.display('추천 상세'))
    if sub:
        sub.prop(s,'wizard_front');sub.prop(s,'wizard_auto_focus')
        sub.prop(s,'wizard_bust_fraction' if s.wizard_head_only else 'wizard_head_fraction')
    sub=fold(l,s,'advanced',_i18n.display('수동 등록 · 고급 설정'))
    if sub:draw_advanced_morph(sub,s,b)

def draw_morph(l,s,b,d,ctx):
    draw_free(l,s,b,d)
    if d.get('free_layers') and d.get('free_hidden'):return
    if not d['controls']:
        l.label(text=_i18n.display('기준점 도구는 등록 탭에서 추가할 수 있습니다.'),icon='INFO');return
    draw_auto_detail(l,s,b,d)
    numeric=fold(l,s,'ui_quick_shape',_i18n.display('수치 형태 조절 · 얼굴/몸체'))
    if numeric:
        available=[(k,v) for k,v in quick_shape.SPECS.items() if quick_shape.eligible(d['controls'],k)]
        if not available:numeric.label(text=_i18n.display('독립 기준점을 먼저 등록하세요.'))
        for action,spec in available:numeric.operator('ck.quick_shape',text=_i18n.display(spec[-1])).action=action
        numeric.operator('ck.face_profile',icon='PRESET');numeric.operator('ck.face_silhouette',icon='SHAPEKEY_DATA');numeric.operator('ck.proportion_shape',icon='SHAPEKEY_DATA')
        numeric.operator('ck.eye_detail_shape',icon='SHAPEKEY_DATA');numeric.operator('ck.body_detail_shape',icon='SHAPEKEY_DATA');numeric.operator('ck.large_body',icon='SHAPEKEY_DATA')
        numeric.operator('ck.bend_key',icon='SHAPEKEY_DATA')
        numeric.label(text=_i18n.display('단면 크기는 정밀 솔버의 인체 단면 기능 권장'))
    l.prop(s,'control_filter',text=_i18n.display('작업 부위'))
    if any(v.get('detail_key') for v in d['controls'].values()):l.prop(s,'detail_display',text=_i18n.display('세밀점 표시'))
    sub=fold(l,s,'ui_display',_i18n.display('표시·검색'))
    if sub:
        sub.prop(s,'control_search',text=_i18n.display('검색'));sub.prop(s,'show_labels');sub.prop(s,'show_only_selected');sub.prop(s,'handle_size');sub.operator('ck.filter_controls',text=_i18n.display('표시 새로고침'))
    cid=active_id(ctx,b,d)
    ids=wizard.display_ids(d['controls'],wizard.filter_ids(d['controls'],REGION_LABELS,s.control_filter,s.control_search),getattr(s,'detail_display','ALL'),cid)
    if ids:
        page=max(1,min(s.control_page,(len(ids)+5)//6));box=l.box();box.label(text=_i18n.display(f'조작점 {len(ids)}개 · {page}/{(len(ids)+5)//6}'))
        if len(ids)>6:box.prop(s,'control_page',text=_i18n.display('페이지'))
        for key in ids[(page-1)*6:page*6]:box.operator('ck.select_control',text=_i18n.display(d['controls'][key]['label']),depress=key==cid).control=key
    else:l.label(text=_i18n.display('해당 부위의 조작점 없음'))
    if cid:
        h=objects_for(b,CID).get(cid);info=d['controls'][cid];box=l.box();box.label(text=_i18n.display(info['label']),icon='EMPTY_AXIS')
        box.label(text=_i18n.display('뷰포트 G 이동 · S 크기 · R 회전 (유형별)'))
        if d.get('structure_scale',False) and h and info.get('kind') in {'SCALE','VOLUME','FREE'} and region_of(info) in {'HEAD','WAIST','PELVIS_VOLUME','NECK','RIBCAGE','ABDOMEN'}:box.prop(h,'scale',text=_i18n.display('크기 X/Y/Z'))
        row=box.row(align=True);row.operator('ck.paint',text=_i18n.display('영향 브러시'),icon='BRUSH_DATA');row.operator('ck.reset',text=_i18n.display('선택 초기화')).all=False
        extra=fold(box,s,'ui_pivot',_i18n.display('추가 피벗·웨이트'))
        if extra:
            extra.prop(s,'radius');extra.prop(s,'hardness');extra.prop(s,'adaptive_weights');extra.operator('ck.auto_weights');extra.operator('ck.adjust_pivot');extra.operator('ck.refine_pivot');extra.operator('ck.remove_control',icon='TRASH')
            extra.prop(s,'weights_include_legacy');extra.prop(s,'weights_use_direct');extra.operator('ck.rebuild_weights',icon='FILE_REFRESH')
            extra.prop(s,'arm_support_enabled');extra.prop(s,'body_chain_enabled')
            extra.operator('ck.repair_arm_weights',text=_i18n.display('팔 기준점·웨이트 자동 보정'),icon='ARMATURE_DATA')
            extra.operator('ck.repair_arm_weights',text=_i18n.display('팔 웨이트만 보정 (피벗 유지)'),icon='GROUP_VERTEX').keep_pivots=True
            extra.operator('ck.repair_body_chains',icon='GROUP_VERTEX')
            extra.label(text=_i18n.display('A자·T자 자세 / 팔꿈치 연속 변형 지원'))
            fallback=sum(region_of(v) in arm_support.REGIONS and v.get('weight_source')=='AUTO' and v.get('weight_method')!='ARM_CHAIN' for v in d['controls'].values())
            if fallback:extra.label(text=_i18n.display(f'팔 체인 미적용 {fallback}개 · 자동 보정 또는 수동 확인'),icon='ERROR')
            body_fallback=sum(region_of(v) in body_chain.REGIONS and v.get('weight_source')=='AUTO' and v.get('weight_method')!='BODY_CHAIN' for v in d['controls'].values())
            if body_fallback:extra.label(text=_i18n.display(f'목·하체 체인 미적용 {body_fallback}개'),icon='INFO')
            extra.label(text=_i18n.display('피벗 2개 Shift 선택 → 중간점 추가'))
            extra.prop(s,'custom_name',text=_i18n.display('추가 점 이름'));extra.prop(s,'kind');extra.prop(s,'patch_feather');extra.operator('ck.add_patch_pivot')
            extra.label(text=_i18n.display('마스터 Edit Mode에서 영역 선택 후 실행'))
        if wizard.centered(region_of(info)) and info.get('pair'):box.operator('ck.center_repair',icon='MOD_MIRROR')
        if s.advanced and h:
            box.prop(h,'location')
            if info['kind'] in {'ROTATION','FREE'}:box.prop(h,'rotation_euler')
            if info['kind'] in {'VOLUME','SCALE','FREE'}:box.prop(h,'scale')
    row=l.row(align=True);row.prop(s,'live',text=_i18n.display('실시간'));row.prop(s,'mirror_move',text=_i18n.display('대칭'))
    row=l.row(align=True);row.operator('ck.refresh',text=_i18n.display('갱신'));row.operator('ck.reset',text=_i18n.display('전체 초기화')).all=True
    sub=fold(l,s,'ui_performance',_i18n.display('성능·메모리'))
    if sub:
        sub.prop(s,'live_rate');sub.operator('ck.release_cache',icon='TRASH')
        cache=CACHE.get(b.as_pointer());ms=cache.get('last_eval_ms') if cache else None
        if ms is not None:sub.label(text=_i18n.display(f'최근 계산 {ms:.1f} ms'))
        if cache and cache.get('large_body_metrics'):
            m=cache['large_body_metrics'];sub.label(text=_i18n.display(f"대폭 체형 평균 {m['mean_factor']:.0%} / 최소 {m['factor']:.0%}"))
            for k,f in m['channel_factors'].items():
                if f<.999:sub.label(text=_i18n.display(f'{k}: {f:.0%}'),icon='INFO')
        if cache and cache.get('final_status'):
            for note in cache['final_status'].split(' | '):sub.label(text=_i18n.display(note[:110]),icon='INFO')
        if cache and cache.get('strain_local'):sub.label(text=_i18n.display('국소 왜곡 보정 적용'),icon='INFO')
        if cache and cache.get('strain_factor',1.)<1.:sub.label(text=_i18n.display(f'전역 제한 배율 {cache["strain_factor"]:.0%}'),icon='INFO')
        sub.label(text=_i18n.display('캐시 비우기 시 실시간 일시 중지'))
    sub=fold(l,s,'ui_surface',_i18n.display('표면 스무딩'))
    if sub:
        sub.label(text=_i18n.display('적용: '+('국소 스무딩' if d.get('smooth_mode','LEGACY')=='LOCAL' else '기존 보정')));sub.prop(s,'smooth_mode');sub.prop(s,'smooth');sub.prop(s,'iterations');sub.operator('ck.smooth_settings');sub.operator('ck.shade_smooth');sub.prop(s,'preview_subdiv');sub.operator('ck.preview_subdiv')
    sub=fold(l,s,'ui_shape',_i18n.display('쉐이프키 제작'))
    if sub:
        sub.prop(s,'shape_name');sub.operator('ck.capture_shape',icon='SHAPEKEY_DATA')
        if s.advanced:sub.operator('ck.shape_reference');sub.prop(s,'shape_delta');sub.prop(s,'shape_reset')
    sub=fold(l,s,'advanced',_i18n.display('고급 변형 설정'))
    if sub:draw_advanced_morph(sub,s,b)

def draw_parts(l,s,b,d,ctx):
    box=l.box();box.label(text=_i18n.display('파츠 장착'),icon='LINKED');box.prop(s,'part_source');box.prop(s,'part_name');box.prop(s,'part_mode');box.prop_search(s,'control_group',b,'vertex_groups',text=_i18n.display('연결 그룹'))
    if s.part_mode in {'EYE','EYE_SCALE'}:
        box.label(text=_i18n.display('안와 정점 6~24개를 선택한 후 연결'))
        box.operator('ck.attach',text=_i18n.display('선택 정점에 안구 연결'),icon='LINKED').selected_socket=True
    else:box.operator('ck.attach',icon='LINKED')
    row=box.row(align=True);row.operator('ck.save_part',text=_i18n.display('에셋 저장'));row.operator('ck.load_part',text=_i18n.display('불러오기'))
    pid=part_id_for(ctx,b,d)
    if d['parts']:
        box=l.box();box.label(text=_i18n.display(f"장착 파츠 {len(d['parts'])}개"))
        for key,p in d['parts'].items():box.operator('ck.pick_part',text=_i18n.display(p['label']),depress=key==pid).part=key
        if pid:
            row=box.row(align=True);row.operator('ck.capture_offset',text=_i18n.display('보정 저장'));row.operator('ck.replace_part',text=_i18n.display('교체'));row.operator('ck.remove_part',text=_i18n.display('삭제'))
    sub=fold(l,s,'advanced',_i18n.display('소켓·굴곡 상세 설정'))
    if sub:
        sub.operator('ck.attach',text=_i18n.display('선택 정점으로 연결')).selected_socket=True
        draw_advanced_parts(sub,s,b,d,pid)

def draw_library(l,s):
    l.prop(s,'kit_name');box=l.box();box.label(text=_i18n.display('저장 / 불러오기'),icon='FILE_FOLDER');box.operator('ck.save_kit',text=_i18n.display('마스터 저장'));box.operator('ck.save_kit',text=_i18n.display('캐릭터 저장')).character=True;box.operator('ck.load_kit',text=_i18n.display('불러오기'));box.operator('ck.load_kit',text=_i18n.display('중립 상태로 불러오기')).reset=True
    box=l.box();box.label(text=_i18n.display('최종 메시'),icon='MESH_DATA');box.operator('ck.validate',text=_i18n.display('데이터 검사'));box.operator('ck.bake',text=_i18n.display('독립 메시 생성'))
    sub=fold(l,s,'ui_library',_i18n.display('경로·프리셋'))
    if sub:sub.prop(s,'library');sub.operator('ck.open_library');sub.operator('ck.save_preset');sub.operator('ck.load_preset')

class CK_PT_main(Panel):
    bl_label=_i18n.english('Character Kit '+VERSION); bl_idname='CK_PT_main'; bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='Character Kit'
    def draw(self,ctx):
        l=self.layout;s=ctx.scene.ck
        if s.edit_owner:
            box=l.box();box.label(text=_i18n.display('마스터 Basis 편집 중'),icon='EDITMODE_HLT');box.label(text=_i18n.display('편집 후 새 기준 적용 또는 일반 메시 분리'))
            box.operator('ck.rebase_master',icon='CHECKMARK');box.operator('ck.clean_copy',icon='DUPLICATE');status_box(l,s);return
        if s.wizard_index>=0:draw_wizard(l,s);return
        if PAINT:
            l.label(text=_i18n.display('영향 영역 페인트 중'),icon='BRUSH_DATA');l.operator('ck.finish_paint',text=_i18n.display('페인트 종료 · 적용'),icon='CHECKMARK');return
        try:b=body_for(ctx)
        except (RuntimeError,ReferenceError):b=None
        if not b:
            l.label(text=_i18n.display('베이스 메시를 선택하세요.'),icon='MESH_DATA');l.operator('ck.register_model',text=_i18n.display('복제하여 등록'),icon='ADD');l.operator('ck.load_kit',text=_i18n.display('마스터 불러오기'),icon='FILE_FOLDER')
            sub=fold(l,s,'ui_registration',_i18n.display('등록 옵션'))
            if sub:sub.prop(s,'hide_source');sub.prop(s,'library')
            status_box(l,s);return
        try:d=meta(b)
        except Exception:l.label(text=_i18n.display('마스터 설정 손상'),icon='ERROR');return
        l.label(text=_i18n.display(f"{b.name} · 점 {len(d['controls'])} / 파츠 {len(d['parts'])}"))
        l.prop(s,'section',expand=True)
        maintenance=fold(l,s,'ui_maintenance',_i18n.display('마스터 편집·복구'))
        if maintenance:
            maintenance.operator('ck.edit_master');maintenance.operator('ck.rebase_master');maintenance.operator('ck.clean_copy')
        if s.section=='SETUP':
            if ctx.object and ctx.object.type=='MESH' and META not in ctx.object and OWNER not in ctx.object:l.operator('ck.register_model',text=_i18n.display('선택 모델 새로 등록'),icon='ADD')
            draw_setup(l,s,b,d)
        elif s.section=='MORPH':draw_morph(l,s,b,d,ctx)
        elif s.section=='PARTS':draw_parts(l,s,b,d,ctx)
        else:draw_library(l,s)
        status_box(l,s)

CLASSES=(CK_Preferences,CK_Settings,CK_OT_layer_page,CK_OT_character_design,CK_OT_free_compare,CK_OT_free_key,CK_OT_free_layer,CK_OT_free_drag,CK_OT_register_model,CK_OT_pick,CK_OT_from_selection,CK_OT_select_control,CK_OT_settings,CK_OT_read_settings,CK_OT_paint,CK_OT_finish_paint,CK_OT_mirror_weights,CK_OT_auto_weights,CK_OT_parent,CK_OT_reset,CK_OT_remove_control,CK_OT_attach,CK_OT_pick_part,CK_OT_capture_offset,CK_OT_refit_eye,CK_OT_eye_clearance,CK_OT_eye_rim,CK_OT_rebind,CK_OT_mirror_part,CK_OT_replace_part,CK_OT_remove_part,CK_OT_save_kit,CK_OT_load_kit,CK_OT_save_part,CK_OT_load_part,CK_OT_save_preset,CK_OT_load_preset,CK_OT_refresh,CK_OT_validate,CK_OT_inspect_intersections,CK_OT_final_solver,CK_OT_quick_shape,CK_OT_face_profile,CK_OT_proportion_shape,CK_OT_face_silhouette,CK_OT_eye_detail_shape,CK_OT_body_detail_shape,CK_OT_large_body,CK_OT_bend_key,CK_OT_bake,CK_OT_open_library,CK_OT_clip_region,CK_OT_volume_patch,CK_OT_face_radius,CK_OT_add_socket,CK_OT_select_socket,CK_OT_socket_guide,CK_OT_socket_parent_candidate,CK_OT_reparent_socket,CK_OT_unlink_socket,CK_OT_socket_anchors,CK_OT_mirror_socket,CK_OT_link_socket,CK_OT_remove_socket,CK_OT_fit_curve,CK_OT_shape_reference,CK_OT_capture_shape,CK_OT_wizard_start,CK_OT_wizard_next,CK_OT_wizard_stop,CK_OT_wizard_resuggest,CK_OT_wizard_focus,CK_OT_wizard_delete,CK_OT_wizard_cancel,CK_OT_center_plane,CK_OT_edit_master,CK_OT_rebase_master,CK_OT_clean_copy,CK_OT_repair_arm_weights,CK_OT_repair_body_chains,CK_OT_rebuild_weights,CK_OT_refine_pivot,CK_OT_add_patch_pivot,CK_OT_adjust_pivot,CK_OT_analyze_detail,CK_OT_generate_detail,CK_OT_remove_detail,CK_OT_detail_link,CK_OT_prune_detail,CK_OT_filter_controls,CK_OT_release_cache,CK_OT_center_repair,CK_OT_smooth_settings,CK_OT_shade_smooth,CK_OT_preview_subdiv,CK_PT_main)

def draw_centerline():
    global CENTER_DRAW_COUNT,CENTER_DRAW_ERROR,CENTER_SHADER,CENTER_BATCH,CENTER_BATCH_KEY
    try:
        ctx=bpy.context
        if not getattr(ctx,'scene',None) or not hasattr(ctx.scene,'ck'):return
        s=ctx.scene.ck
        if not s.wizard_centerline or (s.wizard_index<0 and s.section!='SETUP'):return
        b=s.wizard_owner if s.wizard_index>=0 else body_for(ctx)
        if not b or b.hide_get() or not ctx.region:return
        import gpu
        from gpu_extras.batch import batch_for_shader
        # Object bounds are inexpensive and remain valid while editing.
        pts=landmark_weights.centerline(np.asarray([tuple(v) for v in b.bound_box]),meta(b)['plane'],-1 if s.wizard_front=='NEG' else 1)
        xyz=[tuple(b.matrix_world@Vector(p)) for p in pts]
        if CENTER_SHADER is None:
            CENTER_SHADER=gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR');CENTER_BATCH=None
        shader=CENTER_SHADER
        key=tuple(xyz)
        if CENTER_BATCH is None or key!=CENTER_BATCH_KEY:
            CENTER_BATCH=batch_for_shader(shader,'LINES',{'pos':xyz});CENTER_BATCH_KEY=key
        batch=CENTER_BATCH
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('ALPHA')
        try:
            shader.bind();shader.uniform_float('viewportSize',(ctx.region.width,ctx.region.height))
            shader.uniform_float('lineWidth',5.0);shader.uniform_float('color',(0.01,.08,.11,.95));batch.draw(shader)
            shader.uniform_float('lineWidth',2.8);shader.uniform_float('color',(.04,1.,.86,1.));batch.draw(shader)
            CENTER_DRAW_COUNT+=1;CENTER_DRAW_ERROR=''
        finally:
            gpu.state.blend_set('NONE');gpu.state.depth_test_set('NONE')
    except Exception as exc:
        message=str(exc)
        if CENTER_DRAW_ERROR!=message:print('[Character Kit] Center line:',message)
        CENTER_DRAW_ERROR=message;CENTER_SHADER=None;CENTER_BATCH=None;CENTER_BATCH_KEY=None

def register():
    global CENTER_DRAW
    for cls in CLASSES: bpy.utils.register_class(cls)
    bpy.types.Scene.ck=PointerProperty(type=CK_Settings)
    for handler in (bpy.app.handlers.load_post,bpy.app.handlers.undo_post,bpy.app.handlers.redo_post):
        if clear_cache not in handler: handler.append(clear_cache)
    if not bpy.app.timers.is_registered(timer): bpy.app.timers.register(timer,first_interval=.2,persistent=True)
    if not bpy.app.background and CENTER_DRAW is None:CENTER_DRAW=bpy.types.SpaceView3D.draw_handler_add(draw_centerline,(),'WINDOW','POST_VIEW')

def unregister():
    global PAINT,CENTER_DRAW,CENTER_SHADER,CENTER_BATCH,CENTER_BATCH_KEY
    if CENTER_DRAW is not None:
        bpy.types.SpaceView3D.draw_handler_remove(CENTER_DRAW,'WINDOW');CENTER_DRAW=None
    CENTER_SHADER=None;CENTER_BATCH=None;CENTER_BATCH_KEY=None
    for o in bpy.data.objects:clear_detail_offset(o)
    for scene in bpy.data.scenes:
        restore_wizard_selection(scene)
        if hasattr(scene,'ck') and scene.ck.wizard_index>=0:
            marker=scene.ck.wizard_marker
            if marker and marker.get(WIZ_MARK):bpy.data.objects.remove(marker,do_unlink=True)
            scene.ck.wizard_marker=None;scene.ck.wizard_index=-1;scene.ck.wizard_owner=None;scene.ck.live=scene.ck.wizard_saved_live
    if PAINT:
        try: finish_paint(bpy.context)
        except Exception: PAINT=None
    if bpy.app.timers.is_registered(timer): bpy.app.timers.unregister(timer)
    for handler in (bpy.app.handlers.load_post,bpy.app.handlers.undo_post,bpy.app.handlers.redo_post):
        if clear_cache in handler: handler.remove(clear_cache)
    invalidate()
    try:landmark_guide.close()
    except Exception as exc:print('[Character Kit] Guide cleanup:',exc)
    if hasattr(bpy.types.Scene,'ck'): del bpy.types.Scene.ck
    for cls in reversed(CLASSES): bpy.utils.unregister_class(cls)
