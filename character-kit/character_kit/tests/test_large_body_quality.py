import unittest,sys,types,pathlib,importlib,numpy as np
pkg=types.ModuleType('ck_large_quality_test');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1])];sys.modules[pkg.__name__]=pkg
q=importlib.import_module(pkg.__name__+'.large_body_quality')
class Selection(unittest.TestCase):
    def result(self,fs,rough):
        return np.zeros((3,3)),dict(channel_factors=dict(zip(q.NAMES,fs)),normalized_roughness=rough)
    def test_medial_limit(self):
        x=np.array([-.02,-.01,0.,.01,.02,.5])
        d=np.array([.1,.1,0.,-.1,-.1,.01])
        y=x+q.modern.limit_medial_motion(x,d,0.)
        self.assertTrue(np.all(np.sign(y)==np.sign(x)))
        self.assertAlmostEqual(y[-1],.51)
        self.assertTrue(np.all(np.abs(y[:2])>=.2*np.abs(x[:2])-1e-10))
    def test_no_channel_regression(self):
        a=self.result([1]*13,.1);b=self.result([.9]+[1]*12,.02)
        self.assertIs(q.choose(a,b,np.ones(13,bool)),a)
    def test_transition_guard(self):
        a=self.result([1]*13,.10);a[1]['normalized_transition_p95']=.10
        b=self.result([1]*13,.08);b[1]['normalized_transition_p95']=.13
        self.assertIs(q.choose(a,b,np.ones(13,bool)),a)
    def test_smoother_equal_strength(self):
        a=self.result([1]*13,.1);b=self.result([1]*13,.08)
        self.assertIs(q.choose(a,b,np.ones(13,bool)),b)
    def test_more_strength_requires_quality(self):
        a=self.result([.5]*13,.1);b=self.result([1]*13,.15)
        self.assertIs(q.choose(a,b,np.ones(13,bool)),a)
        c=self.result([1]*13,.105)
        self.assertIs(q.choose(a,c,np.ones(13,bool)),c)
if __name__=='__main__':unittest.main()
