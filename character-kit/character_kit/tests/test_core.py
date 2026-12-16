"""Run outside Blender: python -m unittest discover -s character_kit/tests -v"""
import importlib.util, pathlib, sys, tempfile, unittest, json
import numpy as np
spec=importlib.util.spec_from_file_location('ck_core',pathlib.Path(__file__).resolve().parents[1]/'core.py')
core=importlib.util.module_from_spec(spec); spec.loader.exec_module(core)

def t(x=0,y=0,z=0):
    a=np.eye(4); a[:3,3]=[x,y,z]; return a

def control(rest=None,parent=None,**kw):
    return dict(rest=(np.eye(4) if rest is None else rest).tolist(),parent=parent,strength=1,**kw)

class Tests(unittest.TestCase):
    def test_topology_stable(self): self.assertEqual(core.topology_hash(4,[(0,1,2,3)],[(0,1)]),core.topology_hash(4,[(0,1,2,3)],[(0,1)]))
    def test_topology_reorder(self): self.assertNotEqual(core.topology_hash(4,[(0,1,2,3)]),core.topology_hash(4,[(0,2,1,3)]))
    def test_geodesic_island(self):
        v=np.array([[0,0,0],[1,0,0],[0,.01,0],[1,.01,0]])
        w=core.geodesic_weights(core.adjacency(v,[(0,1),(2,3)]),[0],2)
        self.assertEqual(w[0],1); self.assertGreater(w[1],0); self.assertEqual(w[2],0)
    def test_geodesic_boundary(self):
        v=np.array([[0,0,0],[1,0,0],[2,0,0]])
        w=core.geodesic_weights(core.adjacency(v,[(0,1),(1,2)]),[0],1)
        np.testing.assert_allclose(w,[1,0,0])
    def test_geodesic_mask(self):
        v=np.array([[0,0,0],[1,0,0],[2,0,0]])
        w=core.geodesic_weights(core.adjacency(v,[(0,1),(1,2)]),[0],10,allowed=[1,0,1]); np.testing.assert_allclose(w,[1,0,0])
    def test_bad_radius(self):
        with self.assertRaises(ValueError): core.geodesic_weights([[]],[0],0)
    def test_mirror_map(self):
        m=core.mutual_mirror_map(np.zeros((4,3)),[1,0,2,1],[0,0,0,0],.1); np.testing.assert_array_equal(m,[1,0,2,-1])
    def test_mirror_tolerance(self):
        m=core.mutual_mirror_map(np.zeros((2,3)),[1,0],[.2,0],.1); np.testing.assert_array_equal(m,[-1,-1])
    def test_mirror_weights_preserve_unmatched(self): np.testing.assert_allclose(core.mirrored_weights([.8,.2,.1],[1,0,-1],[.1,.2,.9]),[.2,.8,.9])
    def test_mirror_translation(self): np.testing.assert_allclose(core.mirror_delta(t(1,2,3))[:3,3],[-1,2,3])
    def test_mirror_nonzero_plane(self):
        s=core.reflect_matrix(2); np.testing.assert_allclose(core.transform_points([[3,1,0]],s),[[1,1,0]])
    def test_depths(self): self.assertEqual(core.depths({'a':control(),'b':control(parent='a'),'c':control(parent='b')}),{'a':0,'b':1,'c':2})
    def test_cycle(self):
        with self.assertRaises(ValueError): core.depths({'a':control(parent='b'),'b':control(parent='a')})
    def test_missing_parent(self):
        with self.assertRaises(ValueError): core.depths({'a':control(parent='missing')})
    def test_neutral(self):
        v=np.array([[0,0,0],[1,2,3]]); np.testing.assert_allclose(core.deform(v,{'a':control()},{'a':t()},{'a':[1,.3]}),v)
    def test_translation(self):
        v=np.array([[0.,0,0],[1,2,3]]); np.testing.assert_allclose(core.deform(v,{'a':control()},{'a':t(2)},{'a':[1,.5]}),[[2,0,0],[2,2,3]])
    def test_no_drift(self):
        v=np.zeros((3,3)); c={'a':control()}; w={'a':[1,.5,0]}; a=core.deform(v,c,{'a':t(2)},w)
        for i in range(100): np.testing.assert_allclose(core.deform(v,c,{'a':t(2)},w),a)
        np.testing.assert_allclose(core.deform(v,c,{'a':t()},w),v)
    def test_overlap_continuity(self):
        v=np.zeros((1,3)); c={'a':control(),'b':control()}; w={'a':[1],'b':[1]}
        out=core.deform(v,c,{'a':t(2),'b':t()},w); np.testing.assert_allclose(out,[[1,0,0]])
        np.testing.assert_allclose(core.deform(v,c,{'a':t(2),'b':t(.000001)},w),out,atol=1e-6)
    def test_direct_neutral_sibling(self):
        v=np.array([[0.,0,0],[1,0,0]]);c={'a':control(),'b':control()};w={'a':[1,.5],'b':[1,1]}
        np.testing.assert_allclose(core.deform(v,c,{'a':t(.2),'b':t()},w,blend_mode='DIRECT'),[[.2,0,0],[1.1,0,0]])
    def test_direct_small_motion_continuous(self):
        v=np.array([[0.,0,0],[1,0,0]]);c={'a':control(),'b':control()};w={'a':[1,1],'b':[1,1]}
        a=core.deform(v,c,{'a':t(.2),'b':t()},w,blend_mode='DIRECT')
        b=core.deform(v,c,{'a':t(.2),'b':t(1e-9)},w,blend_mode='DIRECT')
        np.testing.assert_allclose(a,b,atol=1e-8)
    def test_direct_two_active(self):
        v=np.array([[0.,0,0],[1,0,0]]);c={'a':control(),'b':control()};w={'a':[1,1],'b':[1,1]}
        np.testing.assert_allclose(core.deform(v,c,{'a':t(.2),'b':t(-.2)},w,blend_mode='DIRECT'),v)
    def test_direct_protection(self):
        v=np.array([[0.,0,0],[1,0,0]]);c={'a':control(),'b':control()};w={'a':[1,1],'b':[1,1]}
        np.testing.assert_allclose(core.deform(v,c,{'a':t(.2)},w,[1,0],blend_mode='DIRECT'),[[0,0,0],[1.2,0,0]])
    def test_direct_bad_mode(self):
        with self.assertRaises(ValueError):core.deform(np.zeros((1,3)),{}, {}, {}, blend_mode='invalid')
    def test_protect(self): np.testing.assert_allclose(core.deform(np.zeros((2,3)),{'a':control()},{'a':t(2)},{'a':[1,1]},[1,.5]),[[0,0,0],[1,0,0]])
    def test_parent_relative(self):
        c={'p':control(),'c':control(t(1),parent='p')}; v=np.array([[1.,0,0]])
        np.testing.assert_allclose(core.deform(v,c,{'p':t(2),'c':t(3)},{'p':[1],'c':[1]}),[[3,0,0]])
        np.testing.assert_allclose(core.deform(v,c,{'p':t(2),'c':t(4)},{'p':[1],'c':[1]}),[[4,0,0]])
    def test_inherit_weights(self):
        c={'p':control(kind='JOINT'),'c':control(parent='p')}; w={'p':[1,0],'c':[0,1]}
        np.testing.assert_allclose(core.inherited_weights(c,w)['p'],[1,1]); np.testing.assert_allclose(w['p'],[1,0])
    def test_invert_rejected(self):
        m=np.eye(4); m[0,0]=-1
        with self.assertRaises(ValueError): core.deform(np.zeros((1,3)),{'a':control()},{'a':m},{'a':[1]})
    def test_smoothing_neutral(self):
        b=np.array([[0,0,0],[1,0,0],[2,0,0]])
        np.testing.assert_allclose(core.smooth_displacement(b,b,[(0,1),(1,2)],[1,1,1]),b)
    def test_smoothing_protected(self):
        b=np.array([[0.,0,0],[1,0,0],[2,0,0]]); r=b.copy(); r[1,1]=1
        q=core.smooth_displacement(b,r,[(0,1),(1,2)],[1,1,1],protect=[1,0,1]); np.testing.assert_allclose(q[[0,2]],b[[0,2]])
    def test_socket_rigid(self):
        p=np.array([[0,0,0],[1,0,0],[0,1,0]]); a,l=core.socket_frame(p); b,_=core.socket_frame(p+[3,4,5]); np.testing.assert_allclose(b @ np.linalg.inv(a),t(3,4,5))
    def test_socket_scale(self):
        p=np.array([[0,0,0],[1,0,0],[0,1,0]]); a,l=core.socket_frame(p); b,_=core.socket_frame(p*2,True,l); np.testing.assert_allclose(b[:3,:3],2*np.eye(3))
    def test_socket_degenerate(self):
        with self.assertRaises(ValueError): core.socket_frame([[0,0,0],[1,0,0],[2,0,0]])
    def test_quality(self):
        b=np.array([[0.,0,0],[1,0,0],[0,1,0]]); r=b.copy(); r[1]=r[0]; q=core.quality(b,r,[(0,1),(1,2),(2,0)],[(0,1,2)]); self.assertEqual(q['short_edges'],1); self.assertEqual(q['collapsed_faces'],1)
    def test_safe_path(self): self.assertNotIn('/',core.safe_name('../../unsafe')); self.assertTrue(core.safe_name('한글 캐릭터'))
    def test_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)/'x.json'; core.atomic_json(p,{'name':'테스트'}); self.assertEqual(json.loads(p.read_text()),{'name':'테스트'}); core.atomic_json(p,{'new':1}); self.assertEqual(json.loads(p.read_text()),{'new':1}); self.assertEqual(len(list(p.parent.iterdir())),1)
    def test_preset(self): self.assertTrue(core.validate_preset({'schema':1,'template':'a','topology':'b','controls':{'c':t().tolist()}},'a','b',{'c':{}},{}))
    def test_preset_wrong_topology(self):
        with self.assertRaises(ValueError): core.validate_preset({'schema':1,'template':'a','topology':'c'},'a','b',{}, {})
    def test_preset_singular(self):
        with self.assertRaises(ValueError): core.validate_preset({'schema':1,'template':'a','topology':'b','controls':{'c':np.zeros((4,4)).tolist()}},'a','b',{'c':{}},{})
    def test_preset_unknown_control(self):
        with self.assertRaises(ValueError): core.validate_preset({'schema':1,'template':'a','topology':'b','controls':{'x':t().tolist()}},'a','b',{}, {})

    def test_socket_nonfinite(self):
        with self.assertRaises(ValueError): core.socket_frame([[0,0,0],[1,float('nan'),0],[0,1,0]])
    def test_socket_invalid_rest_lengths(self):
        for lengths in ([0,1],[-1,1],[float('nan'),1],[1]):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                core.socket_frame([[0,0,0],[1,0,0],[0,1,0]],True,lengths)
    def test_deform_projective_rejected(self):
        m=t(); m[3,0]=1
        with self.assertRaises(ValueError): core.deform(np.zeros((1,3)),{'a':control()},{'a':m},{'a':[1]})
    def test_preset_negative_control_rejected(self):
        m=t(); m[0,0]=-1
        with self.assertRaises(ValueError): core.validate_preset({'schema':1,'template':'a','topology':'b','controls':{'c':m.tolist()}},'a','b',{'c':{}},{})
    def test_preset_mirrored_part_allowed(self):
        m=t(); m[0,0]=-1
        self.assertTrue(core.validate_preset({'schema':1,'template':'a','topology':'b','parts':{'p':m.tolist()}},'a','b',{}, {'p':{}}))
    def test_preset_projective_rejected(self):
        m=t(); m[3,2]=1
        with self.assertRaises(ValueError): core.validate_preset({'schema':1,'template':'a','topology':'b','parts':{'p':m.tolist()}},'a','b',{}, {'p':{}})

if __name__=='__main__': unittest.main(verbosity=2)
