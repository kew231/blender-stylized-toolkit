import unittest,sys,types,pathlib,importlib,numpy as np
pkg=types.ModuleType('ck_large_quality_test');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1])];sys.modules[pkg.__name__]=pkg
q=importlib.import_module(pkg.__name__+'.large_body_quality')
class Selection(unittest.TestCase):
    def result(self,fs,rough):
        return np.zeros((3,3)),dict(channel_factors=dict(zip(q.NAMES,fs)),normalized_roughness=rough)
    def test_no_channel_regression(self):
        a=self.result([1]*13,.1);b=self.result([.9]+[1]*12,.02)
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
