"""Arm-axis and distal support regression tests, independent of Blender."""
import importlib.util,pathlib,unittest,numpy as np
p=pathlib.Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name,p/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
arm=load('arm_support');core=load('core');seam=load('landmark_weights')
def fixture(slope=0.):
    a=[];e=[]
    for side in (-1,1):
        off=len(a)
        for i,x in enumerate(np.linspace(.09,.72,85)):
            for j,t in enumerate(np.linspace(0,2*np.pi,16,endpoint=False)):
                a.append((side*x,.033*np.cos(t),1.40-slope*(x-.09)+.033*np.sin(t)))
                e.append((off+i*16+j,off+i*16+(j+1)%16))
                if i:e.append((off+(i-1)*16+j,off+i*16+j))
    a.extend([(0.,0.,0.),(0.,0.,1.75)])
    return np.asarray(a,float),e
class ArmTests(unittest.TestCase):
    def test_t_pose(self):
        a,e=fixture();g=core.adjacency(a,e)
        p=arm.detect(a,0,1);self.assertIsNotNone(p)
        previous=-1
        for r in arm.FRACTIONS:
            point=arm.pivot(p,r);self.assertGreater(point[0],previous);previous=point[0]
            w=arm.weights(a,g,p,r,point,.06);self.assertIsNotNone(w)
            self.assertEqual(float(w[a[:,0]<0].max()),0)
            self.assertTrue(np.all(w[a[:,0]>.715]>.99))
    def test_a_pose(self):
        a,e=fixture(.36);p=arm.detect(a,0,1);self.assertIsNotNone(p)
        self.assertGreater(arm.pivot(p,'SHOULDER')[2],arm.pivot(p,'HAND')[2])
    def test_oblique_backup(self):
        a=[];e=[]
        for side in (-1,1):
            start=np.array([side*.13,0.,1.35]);end=np.array([side*.32,0.,.85])
            axis=(end-start)/np.linalg.norm(end-start);u=np.array([0.,1.,0.]);v=np.cross(axis,u);off=len(a)
            for i,t in enumerate(np.linspace(0,1,65)):
                center=start+(end-start)*t
                for j,th in enumerate(np.linspace(0,2*np.pi,16,endpoint=False)):
                    a.append(center+.023*(np.cos(th)*u+np.sin(th)*v))
                    e.append((off+i*16+j,off+i*16+(j+1)%16))
                    if i:e.append((off+(i-1)*16+j,off+i*16+j))
        a.extend([(0.,0.,0.),(0.,0.,1.75)]);a=np.asarray(a)
        self.assertIsNone(arm._detect_slices(a,0,1))
        p=arm.detect(a,0,1);self.assertTrue(p['oblique'])
        w=arm.weights(a,core.adjacency(a,e),p,'ELBOW',arm.pivot(p,'ELBOW'),.06)
        self.assertIsNotNone(w);self.assertTrue(np.all(w[a[:,0]>.31]>.99))
        self.assertFalse(np.any(w[a[:,0]<0]))
    def test_distal_two_hop_islands(self):
        a,e=fixture();n=len(a)
        a=np.vstack([a,[[.69,.051,1.4],[.695,.051,1.4],[.70,.051,1.4]],
                       [[.69,.069,1.4],[.695,.069,1.4],[.70,.069,1.4]]])
        e += [(n,n+1),(n+1,n+2),(n+3,n+4),(n+4,n+5)]
        p=arm.detect(a,0,1);w=arm.weights(a,core.adjacency(a,e),p,'ELBOW',arm.pivot(p,'ELBOW'),.06)
        np.testing.assert_allclose(w[n:],1.)
    def test_invalid_pose(self):
        a,e=fixture();a[:,0]*=.22
        self.assertIsNone(arm.detect(a,0,1))
    def test_wrong_point_not_overridden(self):
        a,e=fixture();p=arm.detect(a,0,1)
        self.assertIsNone(arm.weights(a,core.adjacency(a,e),p,'ELBOW',[.1,0,.7],.06))
    def test_disconnected_mesh(self):
        a,e=fixture();p=arm.detect(a,0,1)
        g=core.adjacency(a,[edge for edge in e if not (min(a[edge[0],0],a[edge[1],0])<.42<max(a[edge[0],0],a[edge[1],0]))])
        self.assertIsNone(arm.weights(a,g,p,'SHOULDER',arm.pivot(p,'SHOULDER'),.06))
    def test_small_distal_attachment_and_remote_island(self):
        a,e=fixture();start=len(a)
        # Separate near-skin nail-like patch and a far-away component.
        a=np.vstack([a,[[.69,.033,1.4],[.695,.034,1.4],[.70,.033,1.4]],[[.69,.3,1.4],[.695,.3,1.4],[.70,.3,1.4]]])
        e+= [(start,start+1),(start+1,start+2),(start+3,start+4),(start+4,start+5)]
        prof=arm.detect(a,0,1);self.assertIsNotNone(prof)
        weights=arm.weights(a,core.adjacency(a,e),prof,'SHOULDER',arm.pivot(prof,'SHOULDER'),.06)
        self.assertIsNotNone(weights)
        np.testing.assert_allclose(weights[start:start+3],1)
        np.testing.assert_allclose(weights[start+3:start+6],0)
    def test_sharp_seam(self):
        a=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[1,0,0],[1,0,-1],[1,1,-1],[1,1,0]],float)
        pairs=seam.seam_pairs(a,[(0,1,2,3),(4,5,6,7)],1e-6)
        np.testing.assert_array_equal(pairs,[[1,4],[2,7]])
if __name__=='__main__':unittest.main()
