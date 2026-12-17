import unittest,sys,types,pathlib,importlib,numpy as np
pkg=types.ModuleType('ck_large_body_test');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1])];sys.modules[pkg.__name__]=pkg
m=importlib.import_module(pkg.__name__+'.large_body')
class LargeBody(unittest.TestCase):
    def test_axial_extreme_monotonic(self):
        k=np.array([0.,1.,2.,3.]);s=np.array([.6,1.4,.6]);z=np.linspace(-1,4,5001)
        self.assertTrue(np.all(np.diff(z+m.axial(z,k,s))>0))
        np.testing.assert_allclose(np.diff(k+m.axial(k,k,s)),s)
        self.assertGreater(np.min(np.diff(z+m.axial(z,k,s))/np.diff(z)),.35)
    def test_sections_continuous(self):
        z=np.array([1-1e-6,1,1+1e-6]);v=m.profile(z,[0,1,2],[.5,-.5,.5])
        np.testing.assert_allclose(v,-.5,atol=1e-10)
    def test_arm_distal_rigid(self):
        a=np.array([[2.1,.1,0],[2.2,.2,0],[0,0,0]])
        d=m.arm_delta(a,np.array([0.,0,0]),np.array([1.,0,0]),np.array([2.,0,0]),.4,-.3,.5)
        np.testing.assert_allclose(d[:2],[[.1,0,0],[.1,0,0]])
        np.testing.assert_array_equal(d[2],0)
if __name__=='__main__':unittest.main()
