import importlib.util, pathlib, unittest
import numpy as np
spec=importlib.util.spec_from_file_location('precision',pathlib.Path(__file__).resolve().parents[1]/'precision.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.a=np.array([[0.,0,0],[.1,0,0],[.4,0,0],[1,0,0],[2,0,0]])
        self.e=np.array([[0,1],[1,2],[2,3],[3,4]])
        self.w=np.array([1,.97,.4,.1,0]);self.b=self.a+self.w[:,None]*[0,1,0]
    def test_anchors(self):
        b=p.refine(self.a,self.b,self.e,self.w)
        np.testing.assert_allclose(b[[0,1,4]],self.b[[0,1,4]],atol=1e-12)
    def test_protect(self):
        b=p.refine(self.a,self.b,self.e,self.w,protect=[0,0,1,0,0]);np.testing.assert_allclose(b[2],self.b[2])
    def test_no_drift(self):
        x=p.refine(self.a,self.b,self.e,self.w)
        for _ in range(20):np.testing.assert_array_equal(x,p.refine(self.a,self.b,self.e,self.w))
    def test_neutral(self):np.testing.assert_array_equal(self.a,p.refine(self.a,self.a,self.e,self.w))
    def test_no_edges(self):np.testing.assert_array_equal(self.b,p.refine(self.a,self.b,[],self.w))
    def test_no_iterations(self):np.testing.assert_array_equal(self.b,p.refine(self.a,self.b,self.e,self.w,iterations=0))
    def test_degenerate(self):
        a=np.zeros((2,3));np.testing.assert_array_equal(a,p.refine(a,a,[(0,1)],[.5,.5]))
    def test_active_support(self):
        m=np.eye(4);t=m.copy();t[0,3]=1
        c={'a':{'rest':m},'b':{'rest':m},'c':{'rest':m,'enabled':False}}
        np.testing.assert_allclose(p.active_influence(self.a,c,{'a':t,'b':m,'c':t},{'a':self.w,'b':np.ones(5),'c':np.ones(5)}),self.w)
    def test_symmetry(self):
        a=np.array([[-1.,0,0],[-.5,0,0],[0,0,0],[.5,0,0],[1,0,0]])
        w=np.array([0,.5,1,.5,0]);b=a+w[:,None]*[0,0,1];q=p.refine(a,b,self.e,w)
        np.testing.assert_allclose(q[:,2],q[::-1,2])
    def test_rigid_translation(self):
        b=self.a+[1,2,3];np.testing.assert_allclose(p.refine(self.a,b,self.e,np.ones(5)),b)
if __name__=='__main__':unittest.main()
