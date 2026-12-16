import importlib.util,pathlib,unittest,numpy as np
spec=importlib.util.spec_from_file_location('ck_core_fast',pathlib.Path(__file__).resolve().parents[1]/'core.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
def mat(x=0,y=0,z=0):
    m=np.eye(4);m[:3,3]=[x,y,z];return m
class Prepared(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(17);self.a=rng.normal(size=(300,3));self.controls={};self.weights={};self.curr={}
        for i in range(12):
            k=str(i);r=mat(*rng.normal(size=3));self.controls[k]={'rest':r.tolist(),'parent':str(i-1) if i in (3,4,9) else None,'strength':rng.uniform(.2,1.),'enabled':i!=7};self.weights[k]=rng.uniform(0,1,len(self.a));self.curr[k]=r.copy()
        for i in (0,2,3,4,6,9):self.curr[str(i)][0,3]+=.05;self.curr[str(i)][1,1]*=1.05
        self.protect=rng.uniform(0,1,len(self.a));self.prepared=core.prepare_deform(self.a,self.controls,self.weights,self.protect)
    def test_balanced_equivalence(self):np.testing.assert_allclose(core.deform_prepared(self.a,self.curr,self.prepared),core.deform(self.a,self.controls,self.curr,self.weights,self.protect),atol=1e-12,rtol=0)
    def test_direct_equivalence(self):np.testing.assert_allclose(core.deform_prepared(self.a,self.curr,self.prepared,'DIRECT'),core.deform(self.a,self.controls,self.curr,self.weights,self.protect,'DIRECT'),atol=1e-12,rtol=0)
    def test_rest_exact(self):np.testing.assert_array_equal(core.deform_prepared(self.a,{},self.prepared),self.a)
    def test_repeated(self):
        expected=core.deform_prepared(self.a,self.curr,self.prepared,'DIRECT')
        for i in range(5):np.testing.assert_array_equal(core.deform_prepared(self.a,self.curr,self.prepared,'DIRECT'),expected)
    def test_bad_transform(self):
        self.curr['1'][0,0]=0
        with self.assertRaises(ValueError):core.deform_prepared(self.a,self.curr,self.prepared)
    def test_empty(self):np.testing.assert_array_equal(core.deform_prepared(self.a,{},core.prepare_deform(self.a,{},{})),self.a)
    def test_cache_weights_frozen(self):
        expected=core.deform_prepared(self.a,self.curr,self.prepared);self.weights['0'][:]=0
        np.testing.assert_array_equal(core.deform_prepared(self.a,self.curr,self.prepared),expected)
    def test_bad_mode(self):
        with self.assertRaises(ValueError):core.deform_prepared(self.a,self.curr,self.prepared,'oops')
