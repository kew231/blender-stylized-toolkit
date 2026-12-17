import unittest,sys,types,pathlib,importlib,numpy as np
pkg=types.ModuleType('ck_detail_shapes_test');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1])];sys.modules[pkg.__name__]=pkg
d=importlib.import_module(pkg.__name__+'.detail_shapes');ss=importlib.import_module(pkg.__name__+'.surface_smooth')
class DetailShapes(unittest.TestCase):
    def test_segment_radial_and_endpoints(self):
        a=np.array([[1,0,0],[1,0,.5],[1,0,1],[-1,0,.5],[1,0,.5]])
        delta,w=d.segment(a,[0,0,0],[0,0,1],np.array([1,1,1,1,0]),.2)
        np.testing.assert_allclose(delta,[[0,0,0],[.2,0,0],[0,0,0],[-.2,0,0],[0,0,0]])
    def test_eye_rim_gap_and_locked(self):
        t=np.linspace(0,2*np.pi,24,endpoint=False)
        a=np.array([(r*np.cos(v),-.3,r*.6*np.sin(v)) for r in (.9,1.1,1.3) for v in t])
        # Explicit sphere radius 1; rim within 30% of sphere.
        a[:24]/=np.linalg.norm(a[:24],axis=1)[:,None]
        points=np.r_[np.eye(3),-np.eye(3)]
        e=[(i,(i//24)*24+(i+1)%24) for i in range(72)]+[(i,i+24) for i in range(48)]
        fixed=np.zeros(72,bool);fixed[-24:]=True
        x,ids,target,mask=d.eye_field(a,points,list(range(24)),None,ss.prepare(a,e),fixed,(),1,.1,.15,.05,4)
        np.testing.assert_allclose(np.linalg.norm(x[ids],axis=1),1,atol=1e-12)
        np.testing.assert_array_equal(x[fixed],a[fixed]);self.assertGreater(np.max(np.abs(x-a)),.01)
    def test_geodesic_does_not_jump_disconnected_skin(self):
        a=np.array([[0,0,0],[.1,0,0],[.2,0,0],[.1,.01,0],[.2,.01,0]])
        graph=ss.prepare(a,[(0,1),(1,2),(3,4)])
        dist,owner=d.geodesic_support(a,graph,np.array([True,False,False,False,False]),np.ones(5,bool),.15)
        self.assertAlmostEqual(dist[1],.1);self.assertEqual(owner[1],0)
        self.assertTrue(np.all(owner[2:]==-1))
    def test_eye_transition_neutral(self):
        ae=importlib.import_module(pkg.__name__+'.adaptive_engine')
        a=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        e=[(0,1),(1,2),(2,0)];ref=ae.distortion_reference(a,e,[(0,1,2)])
        x,err=d.repair_eye_transition(a,a,ref,ss.prepare(a,e),np.zeros(3,bool),[0],np.ones(3,bool),())
        np.testing.assert_array_equal(x,a);self.assertEqual(err,0)
    def test_safe_key_reports_backoff(self):
        a=np.zeros((3,3));fixed=np.array([True,False,False])
        def make(f):
            x=a.copy();x[1,0]=f;return x,{}
        x,m=d.safe_key(a,make,fixed,None,lambda x: {(0,1)} if x[1,0]>.8 else set(),lambda x,r:(0,0))
        self.assertEqual(m['factor'],.7)
if __name__=='__main__':unittest.main()
