import unittest,sys,types,pathlib,importlib,numpy as np
pkg=types.ModuleType('ck_quick_test');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1])];sys.modules[pkg.__name__]=pkg
q=importlib.import_module(pkg.__name__+'.quick_shape')
class QuickTests(unittest.TestCase):
    def setUp(self):
        self.a=np.array([[0,0,0],[0,0,1.]]);self.c={}
        for k,r,x,z,kind,pair in [('l','ORBIT',.04,.93,'SCALE','r'),('r','ORBIT',-.04,.93,'SCALE','l'),('w','WAIST',0,.57,'VOLUME',None),('n','NOSE',0,.90,'SURFACE',None),('ch','CHIN',0,.82,'SURFACE',None)]:
            m=np.eye(4);m[:3,3]=[x,0,z];self.c[k]=dict(region=r,kind=kind,rest=m.tolist(),pair=pair)
        self.m={k:np.array(v['rest']) for k,v in self.c.items()}
    def test_pair_absolute(self):
        r=q.targets(self.a,self.c,self.m,0,-1,'EYE_SPACING',5)
        self.assertAlmostEqual(r['l'][0,3],.046);self.assertAlmostEqual(r['r'][0,3],-.046)
        self.m.update(r);r2=q.targets(self.a,self.c,self.m,0,-1,'EYE_SPACING',5)
        np.testing.assert_array_equal(r['l'],r2['l'])
        r=q.targets(self.a,self.c,self.m,0,-1,'EYE_SPACING',0);np.testing.assert_array_equal(r['l'],self.c['l']['rest'])
    def test_area(self):
        self.m['w'][2,3]+=.04;r=q.targets(self.a,self.c,self.m,0,-1,'WAIST_WIDTH',-20,True)['w']
        self.assertAlmostEqual(r[0,0],.8);self.assertAlmostEqual(r[0,0]*r[1,1],1.);self.assertAlmostEqual(r[2,3],.61)
    def test_front(self):
        for front in (-1,1):
            r=q.targets(self.a,self.c,self.m,0,front,'NOSE_PROJECTION',5)['n'];self.assertAlmostEqual(r[1,3],front*.006)
    def test_invalid(self):
        for x in (float('nan'),50):
            with self.assertRaises(ValueError):q.targets(self.a,self.c,self.m,0,-1,'EYE_SPACING',x)
        self.c['l']['parent']='w';self.assertFalse(q.eligible(self.c,'EYE_SPACING'))
        self.m['w'][0,1]=.1
        with self.assertRaises(ValueError):q.targets(self.a,self.c,self.m,0,-1,'WAIST_WIDTH',10)
    def test_scale(self):
        for k,m in q.targets(self.a,self.c,self.m,0,-1,'EYE_WIDTH',20).items():
            self.assertAlmostEqual(m[0,0],1.2);np.testing.assert_array_equal(m[:3,3],self.m[k][:3,3])
if __name__=='__main__':unittest.main()
