"""Run the actual panel draw and workflow logic without Blender; not a GUI test."""
import ast, pathlib, types, unittest, tempfile, json, copy, sys
from unittest.mock import Mock
import numpy as np
P=pathlib.Path(__file__).resolve().parents[1]
SOURCE=ast.parse((P/'addon.py').read_text())
# Import pure wizard module without bpy.
import importlib.util
spec=importlib.util.spec_from_file_location('ck_wizard_ui',P/'wizard.py');wizard=importlib.util.module_from_spec(spec);spec.loader.exec_module(wizard)
OP_IDS={a.value.value for n in SOURCE.body if isinstance(n,ast.ClassDef) for a in n.body if isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='bl_idname' for t in a.targets) and isinstance(a.value,ast.Constant)}
SETTINGS={n.target.id for c in SOURCE.body if isinstance(c,ast.ClassDef) and c.name=='CK_Settings' for n in c.body if isinstance(n,ast.AnnAssign)}
def load(names,ns):
    selected=[n for n in SOURCE.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    exec(compile(ast.Module(body=selected,type_ignores=[]),'addon.py','exec'),ns);return ns
class Layout:
    def __init__(self,records=None):self.records=[] if records is None else records
    def row(self,**kw):return Layout(self.records)
    def box(self):return Layout(self.records)
    def label(self,**kw):self.records.append(('label',kw.get('text')))
    def template_icon(self,**kw):self.records.append(('icon',kw.get('icon_value')))
    def prop(self,o,name,**kw):
        if not hasattr(o,name):raise AssertionError('missing property '+name)
        self.records.append(('prop',name))
    def prop_search(self,o,name,target,collection,**kw):
        self.prop(o,name);assert hasattr(target,collection)
    def operator(self,id,**kw):
        assert id in OP_IDS,id
        self.records.append(('op',id));return types.SimpleNamespace()
class Settings(types.SimpleNamespace):
    def __init__(self,**kw):
        super().__init__(**{k:False for k in SETTINGS});self.__dict__.update(section='MORPH',control_filter='ALL',control_search='',control_page=1,region='CHIN',status='',wizard_index=-1,wizard_profile='ESSENTIAL',part_mode='RIGID',socket_id='',socket_parent_id='');self.__dict__.update(kw)
class UI(unittest.TestCase):
    def setUp(self):
        self.b=types.SimpleNamespace(name='Fixture',vertex_groups=[]);self.d={'controls':{'a':{'label':'턱 중심','region':'CHIN','group':'g','kind':'SURFACE','pair':None},'b':{'label':'눈 전체.L','region':'ORBIT','group':'h','kind':'SCALE','pair':None}},'parts':{'p':{'label':'Eye'}},'sockets':{'root':{'label':'Root'}}}
        self.ns=load({'fold','status_box','draw_advanced_morph','draw_advanced_parts','draw_wizard','draw_auto_detail','draw_setup','draw_morph','draw_parts','draw_library','CK_PT_main','wizard_step'}, {'body_chain':types.SimpleNamespace(REGIONS={'NECK','KNEE','ANKLE','FOOT'}),'arm_support':types.SimpleNamespace(REGIONS={'SHOULDER','ELBOW','WRIST','HAND'}),'wizard':wizard,'wizard_marker_ready':lambda s,step:bool(s.wizard_marker and step),'landmark_guide':types.SimpleNamespace(icon=lambda region:123,hint=lambda region:region),'REGION_LABELS':{},'region_of':lambda x:x['region'],'LAST_ERROR':'','PAINT':None,'Panel':object,'VERSION':'0.11.1','body_for':lambda ctx:self.b,'meta':lambda b:self.d,'active_id':lambda *args:'a','objects_for':lambda *args:{'a':types.SimpleNamespace(location=(0,0,0))},'part_id_for':lambda *args:'p','CID':'cid','META':'meta','OWNER':'owner'})
    def draw(self,**kw):
        s=Settings(**kw);ctx=types.SimpleNamespace(scene=types.SimpleNamespace(ck=s),object=None);panel=self.ns['CK_PT_main']();panel.layout=Layout();panel.draw(ctx);return panel.layout.records
    def test_default_morph_compact(self):
        r=self.draw();self.assertIn(('prop','control_filter'),r);self.assertNotIn(('prop','iterations'),r);self.assertNotIn(('prop','shape_name'),r);self.assertNotIn(('prop','control_search'),r)
        self.assertLessEqual(sum(t=='op' for t,v in r),8)
    def test_morph_surface_expand(self):self.assertIn(('op','ck.smooth_settings'),self.draw(ui_surface=True))
    def test_morph_shapes_expand(self):self.assertIn(('op','ck.capture_shape'),self.draw(ui_shape=True))
    def test_morph_display_expand(self):self.assertIn(('prop','show_labels'),self.draw(ui_display=True))
    def test_morph_advanced_preserves_options(self):
        r=self.draw(advanced=True,ui_shape=True);self.assertIn(('op','ck.volume_patch'),r);self.assertIn(('op','ck.shape_reference'),r);self.assertIn(('op','ck.mirror_weights'),r)
    def test_registration_compact(self):
        r=self.draw(section='SETUP');self.assertIn(('op','ck.wizard_start'),r);self.assertNotIn(('prop','control_search'),r);self.assertNotIn(('prop','wizard_front'),r)
    def test_registration_detailed(self):self.assertIn(('prop','wizard_front'),self.draw(section='SETUP',ui_registration=True))
    def test_wizard_active(self):
        r=self.draw(wizard_index=0,wizard_marker=types.SimpleNamespace(location=(0,0,0)));self.assertIn(('op','ck.wizard_stop'),r);self.assertIn(('op','ck.wizard_next'),r);self.assertNotIn(('prop','section'),r)
    def test_maintenance(self):
        r=self.draw(ui_maintenance=True);self.assertIn(('op','ck.edit_master'),r);self.assertIn(('op','ck.rebase_master'),r);self.assertIn(('op','ck.clean_copy'),r)
    def test_edit_mode(self):self.assertIn(('op','ck.rebase_master'),self.draw(edit_owner=True))
    def test_pivot_tools(self):
        r=self.draw(ui_pivot=True);self.assertIn(('op','ck.refine_pivot'),r);self.assertIn(('op','ck.adjust_pivot'),r);self.assertIn(('op','ck.auto_weights'),r);self.assertIn(('op','ck.rebuild_weights'),r);self.assertIn(('op','ck.add_patch_pivot'),r)
    def test_wizard_manage(self):
        r=self.draw(wizard_index=0,wizard_manage=True,wizard_owner=True,wizard_manage_page=1,wizard_show_guide=True)
        self.assertIn(('op','ck.wizard_delete'),r);self.assertIn(('op','ck.wizard_cancel'),r);self.assertIn(('icon',123),r)
    def test_wizard_marker_missing(self):self.assertIn(('op','ck.wizard_resuggest'),self.draw(wizard_index=0))
    def test_wizard_exhausted(self):self.assertIn(('op','ck.wizard_stop'),self.draw(wizard_index=99))
    def test_parts_default(self):self.assertIn(('op','ck.attach'),self.draw(section='PARTS'))
    def test_parts_eye(self):self.assertIn(('label','안와 정점 6~24개를 선택한 후 연결'),self.draw(section='PARTS',part_mode='EYE'))
    def test_parts_advanced(self):self.assertIn(('op','ck.fit_curve'),self.draw(section='PARTS',advanced=True))
    def test_library_default(self):self.assertIn(('op','ck.bake'),self.draw(section='LIB'));self.assertNotIn(('prop','library'),self.draw(section='LIB'))
    def test_library_advanced(self):self.assertIn(('op','ck.load_preset'),self.draw(section='LIB',ui_library=True))
    def test_no_master(self):self.b=None;self.assertIn(('op','ck.register_model'),self.draw())
    def test_paint_mode(self):self.ns['PAINT']=True;r=self.draw();self.assertIn(('op','ck.finish_paint'),r);self.assertNotIn(('prop','section'),r)
    def test_error_recovery_visible(self):self.ns['LAST_ERROR']='bad';self.assertIn(('op','ck.refresh'),self.draw())
class Retry(unittest.TestCase):
    def setUp(self):
        self.h=types.SimpleNamespace(matrix_basis=[[1.,0],[0,1.]])
        self.b=types.SimpleNamespace(as_pointer=lambda:1,mode='OBJECT',data=types.SimpleNamespace(vertices=[0,1],is_editmode=False));self.s=Settings(live=True,mirror_move=True);self.ctx=types.SimpleNamespace(scene=types.SimpleNamespace(ck=self.s))
        self.calls=0;self.fail=True
        def ev(b,ctx):
            self.calls+=1
            if self.fail:raise ValueError('fixture')
            self.ns['CACHE'][1]={'handles':{'a':self.h},'parts':{},'base':[0,1],'last':True}
        self.ns=load({'invalidate','poll_signature','timer'}, {'bpy':types.SimpleNamespace(context=self.ctx),'CACHE':{},'GEOMETRY_CACHE':{},'WIZ_GEOM':{},'time':__import__('time'),'FAILED_POLLS':{},'MODES':{},'LAST_ERROR':'','PAINT':None,'CID':'cid','objects_for':lambda *a:{'a':self.h},'shape_signature':lambda b:(),'body_for':lambda ctx:self.b,'coll_for':lambda b:types.SimpleNamespace(objects=[0,1]),'evaluate':ev,'print':Mock()})
    def tick(self):return self.ns['timer']()
    def test_unchanged_error_backoff(self):
        for i in range(30):self.tick()
        self.assertEqual(self.calls,1)
    def test_transform_retry(self):self.tick();self.h.matrix_basis[0][0]=2;self.tick();self.assertEqual(self.calls,2)
    def test_manual_refresh_retry(self):self.tick();self.ns['invalidate'](self.b);self.tick();self.assertEqual(self.calls,2)
    def test_idle_success(self):
        self.fail=False
        for i in range(30):self.tick()
        self.assertEqual(self.calls,1)
    def test_disabled_live(self):self.s.live=False;self.tick();self.assertEqual(self.calls,0)
    def test_wizard_no_eval(self):self.s.wizard_index=0;self.tick();self.assertEqual(self.calls,0)
    def test_success_clears_error(self):self.tick();self.fail=False;self.ns['invalidate'](self.b);self.tick();self.assertEqual(self.ns['LAST_ERROR'],'')
class Preset(unittest.TestCase):
    def test_preset_rolls_back(self):
        original={'template':'t','topology':'q','controls':{'a':{'parent':None}},'parts':{'p':{'offset':[[1]]}}};state=copy.deepcopy(original);h={'a':types.SimpleNamespace(matrix=[[1]])};b=types.SimpleNamespace(mode='OBJECT');calls=[]
        def meta(b):return copy.deepcopy(state)
        def put(b,d):state.clear();state.update(copy.deepcopy(d))
        def evaluate(b,*args):
            calls.append(1)
            if len(calls)==1:raise ValueError('bad transform')
            return np.zeros((2,3))
        ns=load({'CK_OT_load_preset'},{'SafeOp':type('SafeOp',(),{}),'Operator':type('Operator',(),{}),'ImportHelper':type('ImportHelper',(),{}),'StringProperty':lambda **kw:None,'require_body':lambda ctx:b,'meta':meta,'objects_for':lambda *args:h,'get_cache':lambda *a:None,'CID':'cid','core':types.SimpleNamespace(validate_preset=lambda *a:None,depths=lambda x:{'a':0}),'json':json,'matlist':lambda x:copy.deepcopy(x),'local_matrix':lambda o,b:o.matrix,'set_local':lambda o,b,m:setattr(o,'matrix',copy.deepcopy(m)),'put':put,'evaluate':evaluate,'print':Mock()})
        with tempfile.TemporaryDirectory() as directory:
            path=pathlib.Path(directory)/'preset.json';path.write_text(json.dumps({'controls':{'a':[[2]]},'parts':{'p':[[2]]}}));op=ns['CK_OT_load_preset']();op.filepath=str(path)
            with self.assertRaises(ValueError):op.run(None)
        self.assertEqual(state,original);self.assertEqual(h['a'].matrix,[[1]]);self.assertEqual(len(calls),2)

class SaveTransaction(unittest.TestCase):
    def run_case(self,fail):
        with tempfile.TemporaryDirectory() as td:
            p=pathlib.Path(td)/'new';p.mkdir(); calls=[];b=object()
            d={'label':'fixture','template':'t','topology':'x','controls':{},'parts':{}}
            def atomic(path,data):
                calls.append(path.name)
                if fail and path.name=='settings.json':raise IOError('disk failure')
                path.write_text('{}')
            ns=load({'write_kit'},{'evaluate':lambda *a:np.zeros((2,3)),'meta':lambda *a:d,'get_cache':lambda *a:{},'version_folder':lambda *a:p,'coll_for':lambda *a:types.SimpleNamespace(name='fixture'),'write_blend':lambda path,blocks:path.write_bytes(b'blend'),'core':types.SimpleNamespace(SCHEMA=1,atomic_json=atomic),'VERSION':'0.2.0','time':__import__('time')})
            ctx=types.SimpleNamespace(scene=types.SimpleNamespace(ck=Settings(kit_name='test')))
            if fail:
                with self.assertRaises(IOError):ns['write_kit'](ctx,b,'Masters')
                self.assertFalse(p.exists())
            else:
                self.assertEqual(ns['write_kit'](ctx,b,'Masters'),p);self.assertEqual(calls,['settings.json','manifest.json']);self.assertTrue((p/'manifest.json').exists())
    def test_success_manifest_last(self):self.run_case(False)
    def test_failed_save_removed(self):self.run_case(True)

if __name__=='__main__':unittest.main()
