import pathlib,sys,unittest
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import face
class FaceTests(unittest.TestCase):
    def setUp(self):
        self.a=np.array([[0.,0,0],[1,0,0],[0,1,0],[2,0,0],[3,0,0],[2,1,0]])
        self.nodes={'root':{'indices':[0,1,2],'mode':'SCALE'},'child':{'indices':[3,4,5],'mode':'EYE','parent':'root'},'follow':{'mode':'FOLLOW','parent':'child'}}
        self.t=np.array([.1,.2,.3])
    def test_neutral_tree(self):
        for m in face.socket_tree(self.a,self.a,self.nodes).values():np.testing.assert_allclose(m,np.eye(4),atol=1e-12)
    def test_no_double_translation(self):
        for m in face.socket_tree(self.a,self.a+self.t,self.nodes).values():np.testing.assert_allclose(m[:3,3],self.t,atol=1e-12)
    def test_no_double_scale(self):
        for m in face.socket_tree(self.a,self.a*1.2+self.t,self.nodes).values():np.testing.assert_allclose(m[:3,:3],1.2*np.eye(3),atol=1e-12)
    def test_residual_child(self):
        b=self.a+self.t;b[3:]+=[0,0,.4];m=face.socket_tree(self.a,b,self.nodes);np.testing.assert_allclose(m['root'][:3,3],self.t,atol=1e-12);np.testing.assert_allclose(m['child'][:3,3],self.t+[0,0,.4],atol=1e-12)
    def test_child_follow(self):
        m=face.socket_tree(self.a,self.a+self.t,self.nodes);np.testing.assert_array_equal(m['child'],m['follow'])
    def test_cycle(self):
        self.nodes['root']['parent']='follow'
        with self.assertRaises(ValueError):face.socket_tree(self.a,self.a,self.nodes)
    def test_missing_parent(self):
        self.nodes['child']['parent']='missing'
        with self.assertRaises(ValueError):face.socket_tree(self.a,self.a,self.nodes)
    def test_bad_index(self):
        self.nodes['root']['indices']=[0,1,999]
        with self.assertRaises(ValueError):face.socket_tree(self.a,self.a,self.nodes)
    def test_barycentric(self):
        q=face.barycentric([[.25,.25,0]],self.a[[[0,1,2]]]);np.testing.assert_allclose(q,[[.5,.25,.25]])
    def test_fit_projection_gap(self):
        points=np.array([[.2,.2,.4],[.4,.2,.5]]);close=points.copy();close[:,2]=0
        q=face.bind_surface(points,self.a,[[0,1,2]]*2,close,gap=.01,keep_depth=True)
        p=face.surface_points(self.a,q);np.testing.assert_allclose(p[:,2],[.01,.11],atol=1e-12)
    def test_fit_zero_strength(self):
        points=np.array([[.2,.2,.4],[.4,.2,.5]]);close=points.copy();close[:,2]=0
        q=face.bind_surface(points,self.a,[[0,1,2]]*2,close,strength=0);np.testing.assert_allclose(face.surface_points(self.a,q),points)
    def test_fit_translation(self):
        p=np.array([[.2,.2,.4]]);q=face.bind_surface(p,self.a,[[0,1,2]],[[.2,.2,0]],gap=.02)
        np.testing.assert_allclose(face.surface_points(self.a+self.t,q),face.surface_points(self.a,q)+self.t)
    def test_fit_rotation(self):
        r=np.array([[1,0,0],[0,0,-1],[0,1,0.]])
        p=np.array([[.2,.2,.4]]);q=face.bind_surface(p,self.a,[[0,1,2]],[[.2,.2,0]],gap=.02)
        np.testing.assert_allclose(face.surface_points(self.a @ r.T,q),face.surface_points(self.a,q) @ r.T,atol=1e-12)
    def test_fit_curved_surface(self):
        p=np.array([[.2,.2,0.],[2.2,.2,0.]]);q=face.bind_surface(p,self.a,[[0,1,2],[3,4,5]],p,keep_depth=False)
        b=self.a.copy();b[5,2]=.5;out=face.surface_points(b,q);np.testing.assert_allclose(out[:,2],[0,.1],atol=1e-12)
    def test_fit_degenerate(self):
        with self.assertRaises(ValueError):face.frames(np.zeros((1,3,3)))
    def test_fit_outside(self):
        with self.assertRaises(ValueError):face.bind_surface([[2,2,1]],self.a,[[0,1,2]],[[2,2,0]])
    def test_shape_absolute(self):np.testing.assert_array_equal(face.shape_coordinates(self.a,self.a+self.t),self.a+self.t)
    def test_shape_delta(self):np.testing.assert_allclose(face.shape_coordinates(self.a,self.a+self.t*2,self.a+self.t),self.a+self.t)
    def test_shape_invalid(self):
        with self.assertRaises(ValueError):face.shape_coordinates(self.a,self.a[:3])
    def test_quality_reject_worse(self):
        e=[(0,1),(1,2)];raw=self.a.copy();w=np.ones(len(raw));bad=raw.copy();bad[1]*=2;np.testing.assert_array_equal(face.select_regularized(self.a,raw,bad,e,w),raw)
    def test_quality_choose_better(self):
        e=[(0,1),(1,2)];raw=self.a.copy();raw[1]*=2;w=np.ones(len(raw));np.testing.assert_array_equal(face.select_regularized(self.a,raw,self.a,e,w),self.a)
    def test_region_no_leak(self):
        w=face.clip_region(np.ones(6),self.a,[(0,1),(1,2),(3,4)], [1,1,0,0,0,0]);np.testing.assert_array_equal(w,[1,1,0,0,0,0])
    def test_region_feather(self):
        w=face.clip_region(np.ones(6),self.a,[(0,1),(1,2)], [1,1,0,0,0,0],2);self.assertGreater(w[0],w[1]);self.assertEqual(w[2],0)
    def test_guard_neutral(self):self.assertEqual(sum(face.severe_quality(self.a,self.a,[(0,1)],[[0,1,2]]).values()),0)
    def test_guard_collapse(self):
        b=self.a.copy();b[1]=b[0];q=face.severe_quality(self.a,b,[(0,1)],[[0,1,2]]);self.assertEqual(q['short'],1);self.assertEqual(q['collapsed'],1)
    def test_guard_long(self):
        b=self.a.copy();b[1]*=5;self.assertEqual(face.severe_quality(self.a,b,[(0,1)],[])['long'],1)
    def test_bvh_float_boundary(self):
        a=np.array([[0.,0,1],[.0002,0,1],[0,.0002,1]])
        q=face.bind_surface([[0,0,1.001]],a,[[0,1,2]],[[-1e-8,0,1]],gap=.00001)
        np.testing.assert_allclose(q['bary'],[[1,0,0]],atol=1e-8)
    def test_flat_brow_follows_depth(self):
        a=self.a.copy();a[3:,2]=.5
        source=np.array([[.2,.2,1.],[.4,.2,1.],[2.2,.2,1.],[2.4,.4,1.]])
        close=source.copy();close[:2,2]=0;close[2:,2]=.5
        q=face.bind_surface(source,a,[[0,1,2]]*2+[[3,4,5]]*2,close,gap=.02,keep_depth=True)
        np.testing.assert_allclose(face.surface_points(a,q)[:,2],[.02,.02,.52,.52],atol=1e-12)
    def test_smooth_normals(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,.3]])
        tri=[[0,1,2],[1,3,2]];bary=[[0,.5,.5],[.5,0,.5]]
        q=face.surface_frames(a,tri,bary,tri);np.testing.assert_allclose(q[0,:,2],q[1,:,2],atol=1e-12)
    def test_mixed_relative_keys(self):
        q=face.mix_relative_shapes(self.a+self.t,[(self.a+1,self.a,.5,None)])
        np.testing.assert_allclose(q,self.a+self.t+.5)
    def test_mixed_key_mask(self):
        q=face.mix_relative_shapes(self.a,[(self.a+1,self.a,.5,[1,0,1,0,1,0])])
        np.testing.assert_allclose(q[::2],self.a[::2]+.5);np.testing.assert_allclose(q[1::2],self.a[1::2])
    def test_mixed_key_negative(self):
        np.testing.assert_allclose(face.mix_relative_shapes(self.a,[(self.a+1,self.a,-.5,None)]),self.a-.5)
    def test_mixed_key_nonbasis_reference(self):
        np.testing.assert_allclose(face.mix_relative_shapes(self.a,[(self.a+2,self.a+1,.5,None)]),self.a+.5)
if __name__=='__main__':unittest.main()
