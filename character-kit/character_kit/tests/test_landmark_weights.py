import importlib.util,pathlib,unittest,numpy as np
p=pathlib.Path(__file__).resolve().parents[1]
def load(n):
    s=importlib.util.spec_from_file_location(n,p/(n+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
w=load('landmark_weights');g=load('landmark_guide');wiz=load('wizard')
class NewTests(unittest.TestCase):
    def test_face_radius(self):
        a=np.array([[-1,-.3,0],[1,.3,0],[-.1,-.1,1.7],[.1,.1,2.]])
        diag=np.linalg.norm(np.ptp(a,axis=0))
        self.assertLess(w.face_radius_percent(a,diag,3,False,.2),1)
        self.assertEqual(w.face_radius_percent(a,diag,3,True,.2),3)
    def test_radius_floor(self):
        self.assertAlmostEqual(w.effective_radius([[(1,.1)],[(0,.1)]],[0],.1),.26)
        self.assertAlmostEqual(w.effective_radius([[(1,3)],[(0,3)]],[0],.1),.3)
    def test_side(self):
        a=np.array([[-1,0,0],[0,0,0],[.05,0,0],[.1,0,0],[1,0,0]])
        np.testing.assert_allclose(w.side_cap(a,np.ones(5),0,1,.1),[0,0,.5,1,1])
    def test_relocate(self):
        a=np.array([[0,0,0],[1,0,0],[2,0,0]])
        b=a+np.array([[0,0,0],[0,1,0],[0,2,0]])
        np.testing.assert_allclose(w.relocate(a,b,[1,0,0],[0,1,0]),[1,1,0])
    def test_line(self):
        a=np.array([[-2,-1,-3],[2,1,3]])
        pts=w.centerline(a,.25,-1);self.assertEqual(pts[0][0],.25);self.assertEqual(pts[1][0],.25);self.assertLess(pts[0][1],-1)
    def test_all_guides(self):
        self.assertEqual(g.REGIONS,set(wiz.SPECS));self.assertEqual(g.PAIRED,{r[0] for r in wiz.steps('FULL') if r[3]})
        seen=set()
        for r in g.REGIONS:
            img=g.render(r,128);self.assertEqual(img.shape,(128,128,3));self.assertGreater((img[:,:,0]>220).sum(),10)
            self.assertNotIn(img.tobytes(),seen);seen.add(img.tobytes())
            self.assertTrue(g.png_bytes(img).startswith(b'\x89PNG'))
if __name__=='__main__':unittest.main()
