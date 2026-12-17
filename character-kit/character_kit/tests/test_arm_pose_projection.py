"""Steep A-pose and arm cross-section continuity regression tests."""
import importlib.util,pathlib,unittest,numpy as np,types,sys
p=pathlib.Path(__file__).resolve().parents[1]
pkg=types.ModuleType('ck_arm_pose_test');pkg.__path__=[str(p)];sys.modules[pkg.__name__]=pkg
def load(n):
    return importlib.import_module(pkg.__name__+'.'+n)
arm=load('arm_support');core=load('core')
def fixture(angle):
    # Tilt round rings rather than shearing them, to test arc coordinates.
    a=[];e=[];angle=np.radians(angle)
    for side in (-1,1):
        off=len(a)
        for i,t in enumerate(np.linspace(0,.63,85)):
            for j,u in enumerate(np.linspace(0,2*np.pi,16,endpoint=False)):
                z=.027*np.sin(u)
                a.append((side*(.145+t*np.cos(angle)+z*np.sin(angle)),.027*np.cos(u),1.40-t*np.sin(angle)+z*np.cos(angle)))
                e.append((off+i*16+j,off+i*16+(j+1)%16))
                if i:e.append((off+(i-1)*16+j,off+i*16+j))
    a.extend([(0.,0.,0.),(0.,0.,1.75)])
    return np.asarray(a,float),e
class PoseTests(unittest.TestCase):
    def test_steep_a_pose(self):
        a,e=fixture(50);prof=arm.detect(a,0,1);self.assertIsNotNone(prof)
        self.assertGreater(prof['length'],prof['tip']-prof['root'])
        w=arm.weights(a,core.adjacency(a,e),prof,'ELBOW',arm.pivot(prof,'ELBOW'),.06)
        self.assertIsNotNone(w)
        self.assertLess(float(w[85*16:85*16+16].max()),.001)
        np.testing.assert_allclose(w[2*85*16-10*16:2*85*16],1)
        self.assertEqual(float(w[a[:,0]<0].max()),0)
    def test_project_cross_section(self):
        a,e=fixture(45);prof=arm.detect(a,0,1);self.assertIsNotNone(prof)
        along,radial=arm.project(a,prof)
        ring=along[85*16+40*16:85*16+41*16]
        self.assertLess(float(np.ptp(ring)),.025)
    def test_confirmed_landmark_fallback(self):
        a,e=fixture(45)
        anchors={r:np.array([.145+np.cos(np.pi/4)*t,0,1.40-np.sin(np.pi/4)*t]) for r,t in zip(('SHOULDER','ELBOW','WRIST','HAND'),(0,.25,.44,.55))}
        prof=arm.from_landmarks(a,0,1,anchors);self.assertIsNotNone(prof)
        np.testing.assert_allclose(arm.pivot(prof,'ELBOW'),anchors['ELBOW'])
        w=arm.weights(a,core.adjacency(a,e),prof,'ELBOW',anchors['ELBOW'],.06)
        self.assertIsNotNone(w);self.assertEqual(float(w[a[:,0]<0].max()),0)
        np.testing.assert_allclose(w[2*85*16-10*16:2*85*16],1)
    def test_incomplete_invalid_anchors(self):
        a,e=fixture(45)
        self.assertIsNone(arm.from_landmarks(a,0,1,{'ELBOW':np.array([.2,0,1.2])}))
        self.assertIsNone(arm.from_landmarks(a,0,1,{r:np.array([.1,0,.5]) for r in arm.REGIONS}))
    def test_elbow_distal_translation(self):
        a,e=fixture(45);prof=arm.detect(a,0,1);self.assertIsNotNone(prof)
        point=arm.pivot(prof,'ELBOW');w=arm.weights(a,core.adjacency(a,e),prof,'ELBOW',point,.06)
        disp=np.array([.06,0.,.03]);r=a+w[:,None]*disp
        np.testing.assert_allclose((r-a)[2*85*16-10*16:2*85*16],np.broadcast_to(disp,(10*16,3)),atol=1e-10)
        self.assertLess(float(np.max(np.linalg.norm(r-a,axis=1))),.068)
if __name__=='__main__':unittest.main()
