import unittest,sys,types,pathlib,importlib,numpy as np
pkg=types.ModuleType('ck_final_quality_test');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1])];sys.modules[pkg.__name__]=pkg
eye=importlib.import_module(pkg.__name__+'.eye');ss=importlib.import_module(pkg.__name__+'.surface_smooth');pr=importlib.import_module(pkg.__name__+'.proportion');q=importlib.import_module(pkg.__name__+'.quick_shape')
class FinalQuality(unittest.TestCase):
    def test_rim_proxy_and_protection(self):
        angles=np.linspace(0,2*np.pi,16,endpoint=False)
        a=np.array([(r*np.cos(t),r*np.sin(t),0.) for r in (1.02,1.2,1.4) for t in angles])
        sphere=np.r_[np.eye(3),-np.eye(3)]
        edges=np.array([(i,(i//16)*16+(i+1)%16) for i in range(48)]+[(i,i+16) for i in range(32)])
        raw=a.copy();raw[:16,:2]*=.9
        locked=np.zeros(len(a),bool);locked[0]=True
        p=np.zeros(len(a));p[1]=1
        out,used,before,after=eye.correct_rim(a,raw,sphere,sphere,np.arange(16),ss.prepare(a,edges),p,locked,())
        self.assertTrue(used);self.assertLess(after,before)
        np.testing.assert_array_equal(out[:2],raw[:2]);np.testing.assert_array_equal(eye.correct_rim(a,raw,sphere,sphere,np.arange(16),ss.prepare(a,edges),p,locked,(),lambda x:False)[0],raw)
    def test_rim_invalid(self):
        with self.assertRaises(ValueError):eye.rim_reference(np.ones((10,3))*5,np.r_[np.eye(3),-np.eye(3)],np.arange(8))
    def test_axial_exact_and_monotone(self):
        k=np.array([.1,.3,.5,.8]);s=np.array([1.2,.8,1.1]);z=np.linspace(0,1,1001)
        off=pr.axial_offset(z,k,s);self.assertTrue(np.all(np.diff(z+off)>0))
        np.testing.assert_allclose(np.diff(k+pr.axial_offset(k,k,s)),np.diff(k)*s)
        self.assertAlmostEqual(off[0],0);self.assertAlmostEqual(off[-1],.03)
    def test_proportion_arm_and_protection(self):
        a=np.array([[0,0,.1],[0,0,.3],[0,0,.5],[0,0,.8],[.3,0,.4],[0,0,.9],[0,0,.2]])
        out=pr.deform(a,[.1,.3,.5,.8],.75,[1.1,1.1,1.1],np.array([0,0,0,0,1,0,0]),np.array([0,0,0,0,0,0,1]),())
        self.assertAlmostEqual(out[4,2]-.4,pr.axial_offset(np.array([.75]),[.1,.3,.5,.8],[1.1]*3)[0])
        np.testing.assert_array_equal(out[6],a[6])
    def test_profile_idempotent(self):
        controls={}
        for region in ('ORBIT','JAW','CHEEK'):
            for side in (-1,1):
                k=region+str(side);m=np.eye(4);m[:3,3]=[side*.04,0,.9]
                controls[k]=dict(region=region,kind='SCALE' if region=='ORBIT' else 'SURFACE',rest=m.tolist(),pair=region+str(-side))
        m={k:np.array(v['rest']) for k,v in controls.items()};a=np.array([[0,0,0],[0,0,1.]])
        x,actions=q.profile_targets(a,controls,m,0,-1,'STYLIZED',.7)
        m.update(x);y,_=q.profile_targets(a,controls,m,0,-1,'STYLIZED',.7)
        self.assertGreaterEqual(len(actions),3)
        for k in x:np.testing.assert_array_equal(x[k],y[k])
if __name__=='__main__':unittest.main()
