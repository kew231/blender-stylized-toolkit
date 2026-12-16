import importlib.util,pathlib,unittest
import numpy as np
p=pathlib.Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name,p/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
s=load('surface_smooth'); old=load('precision')
class SurfaceTests(unittest.TestCase):
    def setUp(self):
        n=25;x,y=np.meshgrid(np.linspace(-1,1,n),np.linspace(-1,1,n));self.a=np.c_[x.ravel(),y.ravel(),(.15*(x*x+y*y)).ravel()];self.e=np.array([(i,j) for i in range(n*n) for j in (i+1,i+n) if (j==i+1 and i%n<n-1) or (j==i+n and j<n*n)]);self.w=np.round(np.clip(1-np.hypot(self.a[:,0],self.a[:,1]),0,1)*5)/5;self.b=self.a+self.w[:,None]*[0,0,.5];self.g=s.prepare(self.a,self.e)
    def result(self,**kwargs):return s.smooth_local(self.a,self.b,self.w,self.g,**kwargs)
    def test_reduces_roughness(self):self.assertLess(s.roughness(self.a,self.result(),self.w,self.g),s.roughness(self.a,self.b,self.w,self.g))
    def test_beats_legacy(self):self.assertLess(s.roughness(self.a,self.result(),self.w,self.g),s.roughness(self.a,old.refine(self.a,self.b,self.e,self.w),self.w,self.g))
    def test_anchor(self):np.testing.assert_array_equal(self.result()[self.w>=.95],self.b[self.w>=.95])
    def test_outside(self):np.testing.assert_array_equal(self.result()[self.w==0],self.b[self.w==0])
    def test_protect(self):p=np.ones(len(self.a));np.testing.assert_array_equal(self.result(protect=p),self.b)
    def test_partial_protect(self):p=np.zeros(len(self.a));i=int(np.flatnonzero(self.w==.4)[0]);p[i]=1;np.testing.assert_array_equal(self.result(protect=p)[i],self.b[i])
    def test_neutral(self):np.testing.assert_array_equal(s.smooth_local(self.a,self.a,self.w,self.g),self.a)
    def test_zero_strength(self):np.testing.assert_array_equal(self.result(strength=0),self.b)
    def test_zero_iterations(self):np.testing.assert_array_equal(self.result(iterations=0),self.b)
    def test_repeat(self):np.testing.assert_array_equal(self.result(),self.result())
    def test_empty_edges(self):np.testing.assert_array_equal(s.smooth_local(self.a,self.b,self.w,s.prepare(self.a,[])),self.b)
    def test_degenerate(self):a=np.zeros((2,3));np.testing.assert_array_equal(s.smooth_local(a,a,[.5,.5],s.prepare(a,[(0,1)])),a)
    def test_rigid_translation(self):b=self.a+[1,2,3];np.testing.assert_allclose(s.smooth_local(self.a,b,np.ones(len(self.a)),self.g),b)
    def test_reject_invalid(self):
        with self.assertRaises(ValueError):self.result(protect=[0,1])
    def test_symmetry(self):np.testing.assert_allclose(self.result().reshape(25,25,3)[:,:,2],self.result().reshape(25,25,3)[:,::-1,2],atol=1e-12)
if __name__=='__main__':unittest.main()
