"""Run the actual operator guard and cleanup code with minimal stand-ins for RNA."""
import ast, pathlib, unittest, types, traceback
from unittest.mock import Mock

class WizardLockTests(unittest.TestCase):
    def setUp(self):
        source=ast.parse((pathlib.Path(__file__).resolve().parents[1]/'addon.py').read_text())
        names={'SafeOp','WizardOp','wizard_end','restore_wizard_selection','CK_OT_wizard_stop'}
        selected=[x for x in source.body if isinstance(x,(ast.ClassDef,ast.FunctionDef)) and x.name in names]
        self.remove=Mock();self.refresh=Mock();self.visibility=Mock()
        self.ns={'traceback':Mock(),'Operator':type('Operator',(),{}),'bpy':types.SimpleNamespace(data=types.SimpleNamespace(objects=types.SimpleNamespace(remove=self.remove))), 'WIZ_MARK':'preview','WIZ_SELECT':'prior_lock','META':'meta','WIZ_GEOM':{},'invalidate':Mock(),'activate':Mock(),'apply_visibility':self.visibility,'evaluate':self.refresh,'print':Mock()}
        exec(compile(ast.Module(body=selected,type_ignores=[]),'addon.py','exec'),self.ns)
        self.s=types.SimpleNamespace(wizard_index=0,wizard_marker=None,wizard_owner=None,wizard_saved_live=True,live=False,status='')
        self.ctx=types.SimpleNamespace(scene=types.SimpleNamespace(ck=self.s,objects={}))
    def op(self,base,ident):
        op=type('Probe',(self.ns[base],),{'bl_idname':ident,'bl_label':'probe','run':lambda self,ctx:None,'report':Mock()})()
        return op
    def stop(self):
        op=self.ns['CK_OT_wizard_stop']();op.bl_idname='CK_OT_wizard_stop';op.report=Mock();return op
    def test_rna_operator_name_does_not_block_wizard(self):
        for ident in ('ck.wizard_next','CK_OT_wizard_next','CK_OT_wizard_stop','CK_OT_wizard_focus'):
            self.assertEqual(self.op('WizardOp',ident).execute(self.ctx),{'FINISHED'})
    def test_nonwizard_still_guarded(self):
        self.assertEqual(self.op('SafeOp','CK_OT_bake').execute(self.ctx),{'CANCELLED'})
    def test_stop_missing_owner_marker(self):
        self.assertEqual(self.stop().execute(self.ctx),{'FINISHED'});self.assertEqual(self.s.wizard_index,-1);self.assertTrue(self.s.live)
    def test_stop_preserves_confirmed_objects(self):
        self.s.wizard_marker={'preview':True};marker=self.s.wizard_marker
        self.assertEqual(self.stop().execute(self.ctx),{'FINISHED'});self.remove.assert_called_once_with(marker,do_unlink=True);self.assertIsNone(self.s.wizard_marker)
    def test_stop_cleanup_failure_unlocks(self):
        self.s.wizard_marker={'preview':True};self.remove.side_effect=RuntimeError('deleted')
        self.assertEqual(self.stop().execute(self.ctx),{'FINISHED'});self.assertEqual(self.s.wizard_index,-1);self.assertIsNone(self.s.wizard_marker)
    def test_stop_refresh_failure_unlocks(self):
        class Body(dict):
            name='body'
            def as_pointer(self):return 1
        b=Body(meta=True);self.ctx.scene.objects['body']=b;self.s.wizard_owner=b
        self.refresh.side_effect=RuntimeError('bad geometry')
        self.assertEqual(self.stop().execute(self.ctx),{'FINISHED'});self.assertEqual(self.s.wizard_index,-1);self.assertIsNone(self.s.wizard_owner)
    def test_stop_never_removes_nonpreview_object(self):
        self.s.wizard_marker={'other':True};self.assertEqual(self.stop().execute(self.ctx),{'FINISHED'});self.remove.assert_not_called()
    def test_inactive_stop_does_not_change_live_setting(self):
        self.s.wizard_index=-1;self.s.live=False;self.assertEqual(self.stop().execute(self.ctx),{'FINISHED'});self.assertFalse(self.s.live)

if __name__=='__main__':unittest.main()
