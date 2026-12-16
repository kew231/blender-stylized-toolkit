import importlib.util,pathlib,unittest
import numpy as np
spec=importlib.util.spec_from_file_location('eye',pathlib.Path(__file__).resolve().parents[1]/'eye.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
class EyeTests(unittest.TestCase):
    def setUp(self):
        t=np.linspace(0,2*np.pi,16,endpoint=False);self.a=np.column_stack((np.cos(t),np.sin(t),.2*np.cos(2*t)))
        self.t=np.array([.2,.3,.4]);self.s=1.2;self.r=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        self.ball=np.vstack((np.eye(3),-np.eye(3)))
    def test_neutral(self):np.testing.assert_allclose(e.fit_socket(self.a,self.a),np.eye(4),atol=1e-12)
    def test_rigid(self):
        m=e.fit_socket(self.a,self.a @ self.r.T+self.t);np.testing.assert_allclose(m[:3,:3],self.r,atol=1e-12);np.testing.assert_allclose(m[:3,3],self.t)
    def test_scaled(self):np.testing.assert_allclose(e.fit_socket(self.a,self.a @ self.r.T*self.s+self.t,'SCALE')[:3,:3],self.r*self.s,atol=1e-12)
    def test_gaze(self):np.testing.assert_allclose(e.fit_socket(self.a,self.a @ self.r.T+self.t,'EYE')[:3,:3],np.eye(3))
    def test_eye_scale(self):np.testing.assert_allclose(e.fit_socket(self.a,self.a*self.s+self.t,'EYE_SCALE')[:3,:3],np.eye(3)*self.s,atol=1e-12)
    def test_single_anchor_disturbance(self):
        b=self.a+self.t;b[0,2]+=.2;m=e.fit_socket(self.a,b,'EYE');np.testing.assert_allclose(m[:3,3],self.t+[0,0,.2/16]);np.testing.assert_allclose(m[:3,:3],np.eye(3))
    def test_scale_limit(self):np.testing.assert_allclose(e.fit_socket(self.a,self.a*4,'EYE_SCALE')[:3,:3],np.eye(3)*2)
    def test_degenerate(self):
        with self.assertRaises(ValueError):e.fit_socket(self.a,np.zeros_like(self.a))
    def test_nonfinite(self):
        b=self.a.copy();b[0,0]=np.nan
        with self.assertRaises(ValueError):e.fit_socket(self.a,b)
    def test_weights(self):
        b=self.a+self.t;b[0]+=10;w=np.ones(16);w[0]=0;np.testing.assert_allclose(e.fit_socket(self.a,b,'EYE',w)[:3,3],self.t)
    def test_sphere(self):
        c,r,q=e.sphere_proxy(self.ball*2+self.t);np.testing.assert_allclose(c,self.t);self.assertAlmostEqual(r,2);self.assertLess(q,1e-12)
    def test_clearance(self):
        q=e.clearance([[.9,0,0],[1,0,0],[1.1,0,0]],self.ball);self.assertEqual((q['inside'],q['outside'],q['count']),(1,1,3))
    def test_sphere_degenerate(self):
        with self.assertRaises(ValueError):e.sphere_proxy(np.zeros((6,3)))
    def test_repeat(self):
        b=self.a+self.t; m=e.fit_socket(self.a,b,'EYE');np.testing.assert_array_equal(m,e.fit_socket(self.a,b,'EYE'))
if __name__=='__main__':unittest.main()
