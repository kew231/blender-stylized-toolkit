"""Test preview identity and recovery using actual add-on function bodies."""
import ast,pathlib,unittest,types
p=pathlib.Path(__file__).resolve().parents[1]/'addon.py'
src=ast.parse(p.read_text(encoding='utf-8'))
names={'wizard_marker_ready','clear_marker','wizard_preview'}
code=compile(ast.Module(body=[n for n in src.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(p),'exec')
class Obj(dict):
    pass
class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.b=Obj(owner='a');self.marker=Obj(preview=True,owner='a',region='CHIN');self.marker.parent=self.b
        self.s=types.SimpleNamespace(wizard_marker=self.marker,wizard_owner=self.b)
        self.ctx=types.SimpleNamespace(scene=types.SimpleNamespace(ck=self.s))
        self.removed=[];self.calls=[]
        def remove(o,**kw):self.removed.append(o)
        def fail(*args):raise ValueError('fixture')
        self.ns={'OWNER':'owner','WIZ_MARK':'preview','WIZ_REGION':'region','bpy':types.SimpleNamespace(data=types.SimpleNamespace(objects=types.SimpleNamespace(remove=remove))),'_wizard_preview':fail,'apply_visibility':lambda *a:self.calls.append('visibility'),'activate':lambda *a:self.calls.append('activate')}
        exec(code,self.ns)
    def ready(self,r='CHIN'):return self.ns['wizard_marker_ready'](self.s,(r,))
    def test_correct_marker(self):self.assertTrue(self.ready())
    def test_wrong_region(self):self.assertFalse(self.ready('JAW'))
    def test_wrong_owner(self):
        self.marker['owner']='b';self.assertFalse(self.ready())
    def test_wrong_parent(self):
        self.marker.parent=None;self.assertFalse(self.ready())
    def test_missing_marker(self):
        self.s.wizard_marker=None;self.assertFalse(self.ready())
    def test_failure_clears_and_recovers(self):
        with self.assertRaises(ValueError):self.ns['wizard_preview'](self.ctx,self.b)
        self.assertIsNone(self.s.wizard_marker);self.assertEqual(self.removed,[self.marker]);self.assertEqual(self.calls,['visibility','activate']);self.assertFalse(self.ready())
    def test_cleanup_failure_invalidates_pointer(self):
        def fail(*args,**kwargs):raise RuntimeError('delete failed')
        self.ns['bpy'].data.objects.remove=fail
        with self.assertRaises(ValueError):self.ns['wizard_preview'](self.ctx,self.b)
        self.assertIsNone(self.s.wizard_marker);self.assertFalse(self.ready())
if __name__=='__main__':unittest.main()
