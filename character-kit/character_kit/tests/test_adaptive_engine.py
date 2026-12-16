import sys,types,pathlib,importlib,unittest,numpy as np
root=pathlib.Path(__file__).resolve().parents[1]
package=types.ModuleType('ck_adaptive_test');package.__path__=[str(root)];sys.modules[package.__name__]=package
m=importlib.import_module('ck_adaptive_test.adaptive_engine')
def control(**kw):
    return dict(rest=np.eye(4).tolist(),kind='SURFACE',weight_source='AUTO',**kw)
class AdaptiveTests(unittest.TestCase):
    def test_triangle_translation_rotation(self):
        a=np.array([[0,0,0],[1,0,0],[0,1,0]],float);p=np.array([.2,.3,.1])
        b=m.bind(a,[[0,1,2]],p,np.ones(3))
        r=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        offset=np.array([.3,.4,.5])
        np.testing.assert_allclose(m.follow(a,a@r.T+offset,b),r@p+offset-p,atol=1e-12)
    def test_degenerate_fallback(self):
        a=np.array([[0,0,0],[1,0,0],[2,0,0]],float)
        b=m.bind(a,[[0,1,2]],[0,0,0],np.ones(3))
        np.testing.assert_allclose(m.follow(a,a+1,b),[1,1,1])
    def test_split_preserves_manual_hierarchy(self):
        c={'a':control(),'b':control(detail_key='b',detail_anchors=['a']),'c':control(detail_key='c',detail_anchors=['a'],parent='b')}
        p,s=m.split_controls(c);self.assertEqual(set(p),set(c));self.assertFalse(s)
    def test_guard_manual(self):
        c={'a':control(region='ORBIT'),'b':control(detail_key='b',detail_anchors=['a'],detail_group='FACE'),'c':control(detail_key='c',detail_anchors=['a'],detail_group='FACE')}
        c['c']['weight_source']='MANUAL';w={'a':np.array([1.,0.]),'b':np.ones(2),'c':np.ones(2)}
        p,s=m.split_controls(c);r=m.protected_weights(c,w,s,np.zeros((2,3)),0)
        np.testing.assert_allclose(r['b'],[.2,1]);np.testing.assert_array_equal(r['c'],[1,1]);np.testing.assert_array_equal(w['b'],[1,1])
    def test_preset_missing_generated_only(self):
        c={'a':control(),'b':control(detail_key='b',detail_anchors=['a'])}
        self.assertEqual(m.preset_controls({'a':c['a']['rest']},c)['b'],c['b']['rest'])
        with self.assertRaises(ValueError):m.preset_controls({},c)
        c['b']['weight_source']='MANUAL'
        with self.assertRaises(ValueError):m.preset_controls({'a':c['a']['rest']},c)
    def test_area_guard(self):
        a=np.array([[0,0,0],[1,0,0],[0,1,0]],float);bad=a.copy();bad[2]*=.1
        np.testing.assert_array_equal(m.area_guard(a,a,bad,[[0,1,2]],np.ones(3)),a)
    def test_curvature_plane(self):
        a=np.array([[0,0,0],[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],float)
        g=[[(j,1.) for j in range(1,5)]]+[[(0,1.)] for _ in range(4)]
        self.assertAlmostEqual(m.curvature_scores(a,g)[0],0)
        a[4,2]=1;self.assertGreater(m.curvature_scores(a,g)[0],0)
    def test_distortion_limit(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        ref=m.distortion_reference(a,[(0,1),(1,2),(2,0)],[(0,1,2)])
        result=a.copy();result[1,0]=4.
        b,f=m.limit_distortion(a,result,ref)
        self.assertLess(f,1.)
        self.assertGreater(f,0.)
        self.assertEqual(m.distortion_counts(b,ref),(0,0))
        np.testing.assert_allclose(b,a+f*(result-a))
        safe=a+1.
        out,f=m.limit_distortion(a,safe,ref)
        self.assertEqual(f,1.)
        np.testing.assert_array_equal(out,safe)
    def test_distortion_collapse(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        ref=m.distortion_reference(a,[(0,1),(1,2),(2,0)],[(0,1,2)])
        b=a.copy();b[2,1]=.03
        out,f=m.limit_distortion(a,b,ref)
        self.assertLess(f,1.)
        self.assertEqual(m.distortion_counts(out,ref),(0,0))
    def test_orphan(self):
        c={'a':control(detail_key='a',detail_anchors=['missing'])}
        p,s=m.split_controls(c);self.assertFalse(s)
if __name__=='__main__':unittest.main()
