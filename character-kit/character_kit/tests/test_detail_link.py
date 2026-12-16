import importlib.util,pathlib,unittest,numpy as np
spec=importlib.util.spec_from_file_location('detail_link',pathlib.Path(__file__).resolve().parents[1]/'detail_link.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def rec(k,p,w,side=1,group='FACE',recipe='r'):
    return dict(id=k,key=k,point=np.asarray(p,float),spacing=.1,w=np.asarray(w,float),side=side,group=group,recipe=recipe,fraction=.5)
def ctrl(p,**kw):
    a=np.eye(4);a[:3,3]=p
    return dict(rest=a.tolist(),kind='SURFACE',weight_source='AUTO',**kw)
class LinkTests(unittest.TestCase):
    def test_similarity(self):
        w=[0,1,.5,0]
        self.assertTrue(m.response_duplicate(w,w,np.zeros(4)))
        self.assertFalse(m.response_duplicate(w,[0,.1,.05,0],np.zeros(4)))
        self.assertFalse(m.response_duplicate(w,[0,.5,1,0],np.zeros(4)))
        self.assertFalse(m.response_duplicate(w,w,np.ones(4)))
    def test_spatial_side_group(self):
        a=rec('a',[0,0,0],[1,.5,0]);p=np.zeros(3)
        for b in (rec('b',[.3,0,0],[1,.5,0]),rec('b',[0,0,0],[1,.5,0],side=-1),rec('b',[0,0,0],[1,.5,0],group='MOUTH')):
            self.assertIsNone(m.duplicate_of(a,[b],p))
        self.assertEqual(m.duplicate_of(a,[rec('b',[.05,0,0],[1,.5,0])],p),'b')
    def test_pair_preserved(self):
        w=[0,1,.5];a=rec('a',[.1,0,0],w);b=rec('b',[-.1,0,0],w,-1)
        x=rec('x',[.11,0,0],w)
        y=rec('y',[-.11,0,0],w,-1)
        self.assertEqual(len(m.prune_candidates([a,b],[x],np.zeros(3))[0]),2)
        self.assertEqual(len(m.prune_candidates([a,b],[x,y],np.zeros(3))[1]),2)
    def test_sample(self):
        a=np.array([[0,0,0],[1,0,0],[2,0,0]])
        self.assertEqual(m.sample_index(a,[0,0,0],[0,1,.5]),1)
        self.assertIsNone(m.sample_index(a,[0,0,0],[0,0,0]))
    def test_augmentation(self):
        a=np.array([[-1,0,0],[0,0,0],[1,0,0],[2,0,0]],float)
        c={'main':ctrl([1,0,0],weight_side=1),'other':ctrl([2,0,0],weight_side=1),
           'detail':ctrl([1.5,0,0],detail_key='d',detail_anchors=['main','other'],detail_group='FACE')}
        w={'main':np.array([0,0,1,0.],np.float32),'other':np.array([0,0,0,1.],np.float32),'detail':np.array([.5,0,.5,1.],np.float32)}
        m.augment(c,w,a,0,.45)
        np.testing.assert_allclose(w['main'],[0,0,1,.45])
        np.testing.assert_allclose(w['other'],[0,0,.225,1])
        np.testing.assert_array_equal(w['detail'],[.5,0,.5,1])
    def test_manual_unchanged(self):
        c={'main':ctrl([1,0,0]),'detail':ctrl([2,0,0],detail_key='d',detail_anchors=['main'],detail_group='FACE')}
        c['main']['weight_source']='MANUAL'
        w={'main':np.array([1.,0.]),'detail':np.array([0.,1.])}
        m.augment(c,w,np.array([[1,0,0],[2,0,0]]),0,.65)
        np.testing.assert_array_equal(w['main'],[1,0])
if __name__=='__main__':unittest.main()
