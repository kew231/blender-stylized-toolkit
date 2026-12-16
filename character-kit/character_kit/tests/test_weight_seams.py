"""Numerical regressions for seam-aware auto weights."""
import importlib.util,pathlib,unittest,numpy as np
p=pathlib.Path(__file__).resolve().parents[1]
def load(n):
    s=importlib.util.spec_from_file_location(n,p/(n+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
w=load('landmark_weights');core=load('core')
class SeamTests(unittest.TestCase):
    def setUp(self):
        self.a=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[1,0,0],[2,0,0],[2,1,0],[1,1,0]],float)
        self.f=[(0,1,2,3),(4,5,6,7)]
        self.p=w.seam_pairs(self.a,self.f,1e-6)
        self.groups=w.seam_groups(len(self.a),self.p)
    def test_matching_seam(self):
        np.testing.assert_array_equal(self.p,[[1,4],[2,7]])
    def test_graph_crosses_seam(self):
        e=[(i,j) for f in self.f for i,j in zip(f,f[1:]+f[:1])]
        graph=core.adjacency(self.a,e)
        before=core.geodesic_weights(graph,[1],1.8,0)
        after=core.geodesic_weights(w.link_graph([list(x) for x in graph],self.p),[1],1.8,0)
        self.assertEqual(before[4],0);self.assertEqual(after[4],1);self.assertGreater(after[5],0)
        self.assertEqual(after[2],after[7])
    def test_point_contact_not_joined(self):
        a=np.r_[self.a[:4],[[1,1,0],[2,1,0],[2,2,0],[1,2,0]]]
        self.assertEqual(len(w.seam_pairs(a,self.f,1e-6)),0)
    def test_duplicate_overlaid_faces_not_joined(self):
        a=np.r_[self.a[:4],self.a[:4]]
        self.assertEqual(len(w.seam_pairs(a,self.f,1e-6)),0)
    def test_opposite_normals_not_joined(self):
        self.assertEqual(len(w.seam_pairs(self.a,[self.f[0],tuple(reversed(self.f[1]))],1e-6)),0)
    def test_ambiguous_seam_not_joined(self):
        a=np.r_[self.a,self.a[4:]]
        self.assertEqual(len(w.seam_pairs(a,self.f+[(8,9,10,11)],1e-6)),0)
    def test_displacement_consistency(self):
        raw=self.a.copy();raw[[1,4],2]+=.1;raw[[2,7],2]+=.3
        result=raw.copy();result[1,2]+=.05
        out=w.synchronize_displacement(self.a,raw,result,self.groups,np.zeros(8),1e-8)
        np.testing.assert_allclose(out[1],out[4]);np.testing.assert_allclose(out[2],out[7])
        self.assertEqual(out[0,2],0)
    def test_near_equal_raw_deltas(self):
        raw=self.a.copy();raw[[1,4],2]+=[.1,.1000001]
        result=raw.copy();result[1,2]+=.05
        out=w.synchronize_displacement(self.a,raw,result,self.groups,np.zeros(8),1e-6)
        np.testing.assert_allclose(out[1],out[4])
    def test_manual_difference_preserved(self):
        raw=self.a.copy();raw[1,2]+=.1
        out=w.synchronize_displacement(self.a,raw,raw,self.groups,np.zeros(8),1e-8)
        np.testing.assert_array_equal(out,raw)
    def test_protection_preserved(self):
        raw=self.a.copy();result=raw.copy();result[1,2]+=.1
        mask=np.zeros(8);mask[4]=1
        np.testing.assert_array_equal(w.synchronize_displacement(self.a,raw,result,self.groups,mask,1e-8),result)
    def test_radius_bounds(self):
        graph=[[(1,.1)],[(0,.1)]]
        self.assertAlmostEqual(w.support_radius(graph,[0],.1),.4)
        self.assertAlmostEqual(w.support_radius(graph,[0],1),1.25)
    def test_weight_sync(self):
        vals=np.zeros(8);vals[1]=.8;vals[4]=.2
        out=w.synchronize_weights(vals,self.groups);self.assertAlmostEqual(out[4],.8)
if __name__=='__main__':unittest.main()
