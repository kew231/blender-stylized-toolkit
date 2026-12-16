import unittest,sys,types,pathlib,importlib,numpy as np
pkg=types.ModuleType('ck_quality_test');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1])];sys.modules[pkg.__name__]=pkg
q=importlib.import_module(pkg.__name__+'.shape_quality')
ss=importlib.import_module(pkg.__name__+'.surface_smooth');ae=importlib.import_module(pkg.__name__+'.adaptive_engine')
class Quality(unittest.TestCase):
    def test_fixed_and_bounded(self):
        a=np.array([(x,y,0.) for y in range(9) for x in range(9)],float)*.01
        t=np.array([(i,i+1,i+9) for i in range(72) if i%9!=8]+[(i+1,i+10,i+9) for i in range(72) if i%9!=8])
        e=np.array(sorted(set(tuple(sorted((x,y))) for i,j,k in t for x,y in ((i,j),(j,k),(k,i)))))
        w=np.clip(1-np.linalg.norm(a[:,:2]-.04,axis=1)/.05,0,1);raw=a.copy();raw[:,2]+=w*.004;raw[31,2]+=.002
        locked=np.zeros(len(a),bool);locked[31]=True;p=np.zeros(len(a));p[32]=1
        out,used,before,after=q.polish(a,raw,ae.distortion_reference(a,e,t),ss.prepare(a,e),w,locked,p,())
        fixed=(w==0)|(w>=.9)|locked|(p>0)
        np.testing.assert_array_equal(out[fixed],raw[fixed]);self.assertLessEqual(after,before);self.assertLessEqual(np.max(np.linalg.norm(out-raw,axis=1)),.15*np.max(np.linalg.norm(raw-a,axis=1))+1e-12)
        np.testing.assert_array_equal(q.polish(a,raw,ae.distortion_reference(a,e,t),ss.prepare(a,e),w,locked,p,(),lambda x:False)[0],raw)
    def test_bust_region(self):
        wiz=importlib.import_module(pkg.__name__+'.wizard')
        lw=importlib.import_module(pkg.__name__+'.landmark_weights')
        a=np.array([(x,y,z) for z in np.linspace(0,1,101) for x in (-.08,0,.08) for y in (-.05,.05)])
        old=wiz.suggest(a,0,'CHIN',True,-1,.2)
        new=wiz.suggest(a,0,'CHIN',True,-1,.2,.65)
        self.assertGreater(new[2],old[2]+.2)
        self.assertLess(lw.wizard_radius(a,1.,'CHIN',3,True,.2,.65),lw.wizard_radius(a,1.,'CHIN',3,True,.2))
    def test_head_only_span(self):
        quick=importlib.import_module(pkg.__name__+'.quick_shape')
        a=np.array([[0,0,0],[0,0,.35]]);self.assertAlmostEqual(quick.face_span(a,{},True),.2275);self.assertAlmostEqual(quick.face_span(a,{}),.07)
if __name__=='__main__':unittest.main()
