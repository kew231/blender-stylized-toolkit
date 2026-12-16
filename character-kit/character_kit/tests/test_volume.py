import importlib.util,pathlib,unittest,numpy as np
root=pathlib.Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name,root/(name+'.py'));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
v=load('volume');core=load('core');precision=load('precision')
class VolumeTests(unittest.TestCase):
    def setUp(self):
        self.a=np.array([[-2,0,0],[-1,0,0],[-.25,0,0],[0,0,0],[.25,0,0],[1,0,0],[2,0,0],[1,1,0],[1,0,1],[-1,1,0],[-1,0,1]],float)
    def test_independent(self):
        w=v.restrict_weights(self.a,np.ones(len(self.a)),0,1,.5)
        self.assertTrue(np.all(w[:4]==0)); self.assertEqual(w[4],.5);self.assertEqual(w[5],1)
    def test_opposite_side(self):
        w=v.restrict_weights(self.a,np.ones(len(self.a)),0,-1,.5)
        self.assertTrue(np.all(w[3:9]==0));self.assertEqual(w[2],.5)
    def test_center_free(self):np.testing.assert_array_equal(v.side_falloff(self.a,0,0,1),np.ones(len(self.a)))
    def test_offset_plane(self):np.testing.assert_array_equal(v.side_falloff(self.a,.5,1,0),(self.a[:,0]>.5).astype(float))
    def test_idempotent(self):
        w=v.restrict_weights(self.a,np.ones(len(self.a)),0,1,.5);np.testing.assert_array_equal(w,v.restrict_weights(self.a,w,0,1,.5))
    def test_pivot_depth(self):
        p,w=v.selection_patch(self.a,[5,6,7,9,10],0,1,.2,.1,-.1)
        np.testing.assert_allclose(p,self.a[[5,6,7]].mean(0)+[-.1,.2,.1]);self.assertEqual(w.sum(),3)
    def test_reject_crossing_pivot(self):
        with self.assertRaises(ValueError):v.selection_patch(self.a,[5,6,7],0,1,offset_x=-5)
    def test_bad_patch(self):
        with self.assertRaises(ValueError):v.selection_patch(self.a,[0,1,5],0,1)
    def test_negative_index(self):
        with self.assertRaises(ValueError):v.selection_patch(self.a,[-1,5,6],0,1)
    def test_mirror(self):
        m=np.array([6,5,4,3,2,1,0,9,10,7,8]);w=v.restrict_weights(self.a,np.ones(len(self.a)),0,1,.5)
        np.testing.assert_allclose(core.mirrored_weights(w,m),v.restrict_weights(self.a,np.ones(len(self.a)),0,-1,.5))
    def test_independent_scale_and_translation(self):
        w=v.restrict_weights(self.a,np.ones(len(self.a)),0,1,.5);r=v.restrict_weights(self.a,np.ones(len(self.a)),0,-1,.5)
        rest=np.eye(4);rest[:3,3]=[1,0,0];left=np.eye(4);left[:3,3]=[-1,0,0];cur=rest.copy();cur[:3,:3]=np.diag([1.1,1.3,.9]);cur[:3,3]+=[.1,.2,.1]
        controls={'p':{'rest':rest,'kind':'VOLUME'},'n':{'rest':left,'kind':'VOLUME'}}
        result=core.deform(self.a,controls,{'p':cur,'n':left},{'p':w,'n':r},blend_mode='DIRECT')
        np.testing.assert_array_equal(result[self.a[:,0]<=0],self.a[self.a[:,0]<=0]);np.testing.assert_allclose(result[5],cur[:3,3]);self.assertTrue(np.isfinite(result).all())
    def test_precision_no_leak(self):
        w=v.restrict_weights(self.a,np.ones(len(self.a)),0,1,.5);raw=self.a+w[:,None]*[0,.2,0]
        result=precision.refine(self.a,raw,[(i,i+1) for i in range(len(self.a)-1)],w)
        np.testing.assert_array_equal(result[w==0],self.a[w==0])
    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):v.restrict_weights(self.a,np.full(len(self.a),np.nan),0,1,.1)
    def test_metadata_region_specs(self):
        self.assertTrue(v.SPECS['CHEST_VOLUME'][1]);self.assertFalse(v.SPECS['STERNUM'][1]);self.assertTrue(v.SPECS['GLUTE'][1])
if __name__=='__main__':unittest.main()
