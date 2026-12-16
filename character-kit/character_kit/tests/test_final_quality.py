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
    def test_silhouette_controls_and_protection(self):
        sh=importlib.import_module(pkg.__name__+'.silhouette')
        a=np.array([(r*np.cos(t),r*.8*np.sin(t),z) for z in np.linspace(0,1,51) for t in np.linspace(0,2*np.pi,24,endpoint=False) for r in [.12]])
        c={}
        for region,z in [('CHIN',.2),('JAW',.3),('CHEEK',.48),('ORBIT',.60)]:
            for side in ([0] if region=='CHIN' else [-1,1]):
                m=np.eye(4);m[:3,3]=[side*.1,-.06,z];c[region+str(side)]=dict(region=region,rest=m.tolist())
        p=np.zeros(len(a));p[0]=1
        x=sh.deform(a,c,0,-1,[-.2,.1,.1,-.1],p,())
        self.assertGreater(np.max(np.abs(x-a)),.01)
        np.testing.assert_array_equal(x[0],a[0])
        np.testing.assert_array_equal(sh.deform(a,c,0,-1,[0,0,0,0],p,()),a)
    def test_exact_translation_filter_stored_precision(self):
        m=importlib.import_module(pkg.__name__+'.mesh_audit')
        a=np.array([[.008587568998,-.109556838870,1.495123267174],[-1.612764855e-8,-.110717438161,1.495115280151],[-1.612764855e-8,-.112167358398,1.493806481361],[-1.612764855e-8,-.107144340873,1.495577692986],[-1.612764855e-8,-.106907263398,1.496518015862],[-.008404456079,-.106145180762,1.496456861496]],np.float32).astype(float)
        b=a+[0,0,.025204361975193157];t=np.array([[0,1,2],[3,4,5]])
        self.assertEqual(m.exclude_exact_translations(a,b,t,{(0,1)}),(set(),1))
        b=b.astype(np.float32);b[0,2]=np.nextafter(b[0,2],np.float32(np.inf))
        self.assertEqual(m.exclude_exact_translations(a,b,t,{(0,1)}),({(0,1)},0))
    def test_continuous_silhouette_sections(self):
        sh=importlib.import_module(pkg.__name__+'.silhouette')
        z=np.array([.3-1e-6,.3,.3+1e-6,.48-1e-6,.48,.48+1e-6])
        s=sh.section_scale(z,.2,.3,.48,.6,-.2,.08)
        self.assertAlmostEqual(s[1],-.2);self.assertAlmostEqual(s[4],.08)
        self.assertLess(np.max(np.abs(s[[0,2]]-s[1])),1e-8)
        self.assertLess(np.max(np.abs(s[[3,5]]-s[4])),1e-8)
    def test_coherent_contact_repair(self):
        fs=importlib.import_module(pkg.__name__+'.final_solver')
        a=np.array([[0.,0,0],[1,0,0],[0,1,0],[.25,.25,.01],[.5,.25,.01],[.25,.25,.03]])
        raw=a.copy();raw[:3,2]+=.10;raw[3:,2]+=.08
        t=np.array([[0,1,2],[3,4,5]]);e=np.array([[0,1],[1,2],[2,0],[3,4],[4,5],[5,3]])
        def query(x):return {(0,1)} if x[3:,2].min()<=x[0,2]<=x[3:,2].max() else set()
        x,left=fs.coherent_contact_repair(a,raw,t,query(raw),query,ss.prepare(a,e),np.zeros(6),(),limit=.05)
        self.assertEqual(left,0);self.assertGreater(np.mean(x[:,2]-a[:,2]),.07)
    def test_contact_separation(self):
        fs=importlib.import_module(pkg.__name__+'.final_solver')
        a=np.array([[0.,0,0],[1,0,0],[0,1,0],[.25,.25,-.01],[.5,.25,-.01],[.25,.25,.01]])
        t=np.array([[0,1,2],[3,4,5]]);e=np.array([[0,1],[1,2],[2,0],[3,4],[4,5],[5,3]])
        def query(x):return {(0,1)} if x[3:,2].min()<=0<=x[3:,2].max() else set()
        x,left=fs.separate_contact_candidates(a,t,query(a),query,ss.prepare(a,e),np.array([1,1,1,0,0,0]),(),limit=.1)
        self.assertEqual(left,0);np.testing.assert_array_equal(x[:3],a[:3])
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
