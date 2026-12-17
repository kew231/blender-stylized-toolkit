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
    def test_joint_guard_rejects_compression_despite_roughness(self):
        a=self.result([1]*13,.10);b=self.result([1]*13,.07)
        a[1]['joint_quality']={'knee_0':dict(compression_p95=.1,strain_p95=.1,compression_p99=.12)}
        b[1]['joint_quality']={'knee_0':dict(compression_p95=.2,strain_p95=.2,compression_p99=.25)}
        self.assertIs(q.choose(a,b,np.ones(13,bool)),a)
    def test_joint_improvement_at_comparable_roughness(self):
        a=self.result([1]*13,.10);b=self.result([1]*13,.104)
        a[1]['joint_quality']={'knee_0':dict(compression_p95=.2,strain_p95=.2,compression_p99=.25)}
        b[1]['joint_quality']={'knee_0':dict(compression_p95=.1,strain_p95=.1,compression_p99=.12)}
        self.assertIs(q.choose(a,b,np.ones(13,bool)),b)
    def test_directional_target_tracks_requested_radial_scale(self):
        base=np.array([[i*.01,j*.01,0.] for i in range(4) for j in range(4)])
        e=np.array([(i,i+1) for i in range(16) if i%4!=3])
        lengths=np.linalg.norm(base[e[:,1]]-base[e[:,0]],axis=1)
        ref=(e,lengths,np.empty((0,3),int),np.empty(0))
        plan=dict(h=1.,legs=[(np.array([0,0,.2]),np.zeros(3),np.array([0,0,-.2]),np.ones(16))],arms=[])
        v=np.zeros(13);v[6]=.5
        specs=q.joint_targets(base,plan,v,ref)
        self.assertIn('knee_0',specs)
        self.assertTrue(np.allclose(specs['knee_0'][1],lengths*1.5))
        self.assertLess(q.joint_metrics(base*1.5,specs)['knee_0']['strain_p95'],1e-10)
    def test_local_projection_preserves_protected_and_stationary(self):
        base=np.array([[0.,0.,0.],[.02,0.,0.],[.04,0.,0.],[.06,0.,0.]])
        raw=base.copy();raw[1,0]=.009;raw[2,0]=.018
        e=np.array([[0,1],[1,2],[2,3]])
        specs={'knee_0':(e,np.full(3,.02),np.ones(3),np.ones(4))}
        protect=np.array([1.,0.,0.,0.])
        out=q.joint_polish(base,raw,specs,protect,[],1.)
        self.assertTrue(np.array_equal(out[[0,3]],raw[[0,3]]))
        self.assertLessEqual(np.max(np.linalg.norm(out-raw,axis=1)),.006+1e-10)
        self.assertLess(q.joint_metrics(out,specs)['knee_0']['compression_p95'],q.joint_metrics(raw,specs)['knee_0']['compression_p95'])
    def test_joint_patch_preserves_joint_translation(self):
        a=np.array([[0.,0.,0.],[.02,0.,0.],[.04,0.,0.],[.06,0.,0.]])
        x=a+np.array([.01,0.,0.])
        donor=x+np.array([[.2,0.,0.],[.21,0.,0.],[.19,0.,0.],[.2,0.,0.]])
        specs={'knee_0':(np.array([[1,2]]),np.array([.02]),np.ones(1),np.array([0.,1.,1.,0.]))}
        out=q.joint_patch(a,x,donor,specs,np.zeros(4),[])
        self.assertTrue(np.array_equal(out[[0,3]],x[[0,3]]))
        self.assertTrue(np.allclose(out[[1,2]].mean(axis=0),x[[1,2]].mean(axis=0)))
        self.assertFalse(np.array_equal(out,x))
if __name__=='__main__':unittest.main()
