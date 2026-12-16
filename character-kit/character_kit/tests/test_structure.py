import sys,types,pathlib,importlib,unittest,numpy as np
root=pathlib.Path(__file__).resolve().parents[1]
pkg=types.ModuleType('ck_struct_test');pkg.__path__=[str(root)];sys.modules[pkg.__name__]=pkg
s=importlib.import_module(pkg.__name__+'.structure');f=importlib.import_module(pkg.__name__+'.final_solver');ss=importlib.import_module(pkg.__name__+'.surface_smooth')
def fixture():
    a=np.array([(r*np.cos(t),r*.7*np.sin(t),z) for z in np.linspace(0,1,101) for t in np.linspace(0,2*np.pi,24,endpoint=False) for r in [.09 if z<.82 else .045]])
    a=np.r_[a,[[.28,0,.57],[-.28,0,.57]]];controls={}
    for k,z in [('HEAD',.94),('WAIST',.57),('PELVIS_VOLUME',.48),('NECK',.82)]:
        m=np.eye(4);m[2,3]=z;controls[k]=dict(region=k,rest=m.tolist(),kind='SCALE' if k=='HEAD' else 'VOLUME',weight_source='AUTO',enabled=True,strength=1.)
    return a,controls
class StructureTests(unittest.TestCase):
    def test_exact_section_scaling(self):
        a,c=fixture();p=s.prepare(a,c,0,np.zeros(len(a)));self.assertEqual(set(p),set(c))
        m={k:np.array(v['rest']) for k,v in c.items()};m['WAIST'][0,0]=.8
        out,legacy,used=s.separate(a,c,m,p);self.assertEqual(used,['WAIST']);ids=np.isclose(a[:,2],.57)&(abs(a[:,0])<.2)
        np.testing.assert_allclose(out[ids,0],a[ids,0]*.8,atol=1e-12);np.testing.assert_array_equal(out[-2:],a[-2:]);np.testing.assert_array_equal(legacy['WAIST'],c['WAIST']['rest'])
    def test_simultaneous_torso_widths(self):
        a,c=fixture();p=s.prepare(a,c,0,np.zeros(len(a)));m={k:np.array(v['rest']) for k,v in c.items()}
        m['WAIST'][0,0]=.83;m['PELVIS_VOLUME'][0,0]=1.08
        out,_,used=s.separate(a,c,m,p);self.assertEqual(set(used),{'WAIST','PELVIS_VOLUME'})
        for k,ratio in [('WAIST',.83),('PELVIS_VOLUME',1.08)]:
            band=p[k][2];np.testing.assert_allclose(out[band,0],a[band,0]*ratio,atol=1e-12)
        np.testing.assert_array_equal(out[-2:],a[-2:])
    def test_protected_manual_hierarchy(self):
        a,c=fixture();protect=np.zeros(len(a));protect[::3]=1;c['WAIST']['weight_source']='MANUAL';c['NECK']['parent']='HEAD';p=s.prepare(a,c,0,protect);self.assertNotIn('WAIST',p);self.assertNotIn('HEAD',p);self.assertNotIn('NECK',p)
        m={k:np.array(v['rest']) for k,v in c.items()};m['PELVIS_VOLUME'][0,0]=1.2
        out,_,_=s.separate(a,c,m,p);np.testing.assert_array_equal(out[::3],a[::3])
    def test_translation_and_neutral(self):
        a,c=fixture();p=s.prepare(a,c,0,np.zeros(len(a)));m={k:np.array(v['rest']) for k,v in c.items()};m['HEAD'][2,3]+=.02
        out,legacy,used=s.separate(a,c,m,p);np.testing.assert_array_equal(out,a);self.assertFalse(used);np.testing.assert_array_equal(legacy['HEAD'],m['HEAD'])
        m['HEAD'][0,0]=1.15;out,legacy,used=s.separate(a,c,m,p);self.assertIn('HEAD',used);self.assertAlmostEqual(legacy['HEAD'][2,3],m['HEAD'][2,3]);ids=a[:,2]>=.92;np.testing.assert_allclose(out[ids,0],a[ids,0]*1.15)
    def test_invalid_layout_and_rotated_fallback(self):
        a,c=fixture();self.assertFalse(s.prepare(a,{'HEAD':c['HEAD']},0,np.zeros(len(a))))
        p=s.prepare(a,c,0,np.zeros(len(a)));m={k:np.array(v['rest']) for k,v in c.items()};m['HEAD'][0,1]=.1
        out,legacy,used=s.separate(a,c,m,p);self.assertFalse(used);np.testing.assert_array_equal(out,a);np.testing.assert_array_equal(legacy['HEAD'],m['HEAD'])
    def test_regional_collision(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0],[.2,.2,1],[.3,.2,1],[.2,.3,1],[4,0,0],[5,0,0],[4,1,0]])
        t=np.arange(9).reshape(-1,3);e=np.array([(x,y) for i,j,k in t for x,y in ((i,j),(j,k),(k,i))]);g=ss.prepare(a,e);raw=a.copy();raw[3:6,2]=0;raw[6:]+=1
        def query(x):return {(0,1)} if x[3,2]<.05 else set()
        out,left,factor=f.resolve_collisions_regional(a,raw,t,query(raw),query,g,np.zeros(len(a)),());self.assertEqual(left,0);self.assertEqual(factor,1);np.testing.assert_array_equal(out[6:],raw[6:]);self.assertFalse(query(out))
if __name__=='__main__':unittest.main()
