import importlib.util,pathlib,unittest,numpy as np
P=pathlib.Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name,P/(name+'.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
d=load('auto_detail');core=load('core')
def grid():
    xs=np.linspace(-1,1,41);zs=np.linspace(0,1,21)
    a=np.array([(x,0,z) for z in zs for x in xs],float)
    e=[]
    for i in range(len(zs)):
        for j in range(len(xs)):
            k=i*len(xs)+j
            if j+1<len(xs):e.append((k,k+1))
            if i+1<len(zs):e.append((k,k+len(xs)))
    return a,core.adjacency(a,e)
def info(region,p):
    m=np.eye(4);m[:3,3]=p
    return {'region':region,'rest':m.tolist()}
def controls():
    return {'chin':info('CHIN',(0,0,.1)),'jawL':info('JAW',(.7,0,.25)),
            'jawR':info('JAW',(-.7,0,.25)),'cheekL':info('CHEEK',(.7,0,.7)),
            'cheekR':info('CHEEK',(-.7,0,.7))}
class DetailTests(unittest.TestCase):
    def test_pair_and_scope(self):
        a,g=grid();p,s=d.plan(a,g,controls(),0,2.24,scope='FACE')
        self.assertGreaterEqual(len(p),4)
        self.assertTrue(all(x['side']*x['point'][0]>0 for x in p))
        self.assertEqual({i['side'] for i in p if i['recipe']=='jaw_cheek'},{-1,1})
        self.assertFalse(d.plan(a,g,controls(),0,2.24,scope='BODY')[0])
    def test_disconnected(self):
        a,g=grid();p,s=d.plan(a,[[] for _ in a],controls(),0,2.24)
        self.assertFalse(p);self.assertGreater(s['disconnected'],0)
    def test_protected(self):
        a,g=grid();p,s=d.plan(a,g,controls(),0,2.24,protect=np.ones(len(a)))
        self.assertFalse(p);self.assertGreater(s['protected'],0)
    def test_deterministic_and_duplicate(self):
        a,g=grid();c=controls();p,_=d.plan(a,g,c,0,2.24)
        again,_=d.plan(a,g,c,0,2.24)
        self.assertEqual([i['key'] for i in p],[i['key'] for i in again])
        for i,x in enumerate(p):c[str(i)]=dict(info('CUSTOM',x['point']),detail_key=x['key'])
        nextp,_=d.plan(a,g,c,0,2.24)
        self.assertFalse(nextp)
    def test_caps(self):
        self.assertEqual(d.candidate_limit(10000,62,'NORMAL'),48)
        self.assertEqual(d.candidate_limit(100000,62,'HIGH'),32)
        self.assertEqual(d.candidate_limit(10000,159,'HIGH'),1)
        self.assertEqual(d.candidate_limit(10000,160,'NORMAL'),0)
    def test_contour_interior_and_scope(self):
        a,g=grid();c=controls()
        c.update(mouthL=info('MOUTH',(.32,0,.36)),mouthR=info('MOUTH',(-.32,0,.36)),
                 lidL=info('EYE_LOW',(.4,0,.85)),lidR=info('EYE_LOW',(-.4,0,.85)),
                 earL=info('EAR',(.94,0,.77)),earR=info('EAR',(-.94,0,.77)),
                 browL=info('BROW',(.4,0,.95)),browR=info('BROW',(-.4,0,.95)))
        p,_=d.plan(a,g,c,0,2.24,'HIGH','CONTOUR')
        patches=[v for v in p if v['recipe'] in {r[0] for r in d.CONTOUR_PATCHES}]
        self.assertGreaterEqual(len(patches),6)
        self.assertTrue(all(v['group']=='FACE' and len(v['anchors'])==3 for v in patches))
        self.assertTrue(all(v['side']*v['point'][0]>0 and v['radius_pct']>0 for v in patches))
        self.assertTrue(any(v['recipe'].startswith('jaw_') for v in patches))
        self.assertTrue(any('cheek' in v['recipe'] for v in patches))
        self.assertFalse(d.plan(a,g,c,0,2.24,'HIGH','BODY')[0])
        self.assertFalse(d.plan(a,[[] for _ in a],c,0,2.24,'HIGH','CONTOUR')[0])
    def test_face_scale_independent_of_body_extent(self):
        a,g=grid();c=controls();index={}
        for k,v in c.items():
            p=np.array(v['rest'])[:3,3];side=int(np.sign(p[0]))
            index[v['region'],side]=k,p
        self.assertAlmostEqual(d.face_scale(index,3),d.face_scale(index,9))
        p,_=d.plan(a,g,c,0,3,'HIGH','CONTOUR')
        q,_=d.plan(a,g,c,0,9,'HIGH','CONTOUR')
        self.assertEqual([v['key'] for v in p],[v['key'] for v in q])
        np.testing.assert_allclose([v['radius_pct']*3 for v in p],[v['radius_pct']*9 for v in q])
    def test_contour_protect_and_no_disconnected_patch(self):
        a,g=grid();c=controls();c.update(mouthL=info('MOUTH',(.32,0,.36)),mouthR=info('MOUTH',(-.32,0,.36)))
        p,_=d.plan(a,g,c,0,2.24,'HIGH','CONTOUR',protect=np.ones(len(a)))
        self.assertFalse(p)
    def test_focused_scope_filters(self):
        for key in d.JAW_DETAIL:
            self.assertTrue(d.scope_allows('JAW_DETAIL',key,'FACE'))
            self.assertFalse(d.scope_allows('CHEEK_DETAIL',key,'FACE'))
        for key in d.CHEEK_DETAIL:
            self.assertTrue(d.scope_allows('CHEEK_DETAIL',key,'FACE'))
            self.assertFalse(d.scope_allows('JAW_DETAIL',key,'FACE'))
        self.assertFalse(d.scope_allows('JAW_DETAIL','upper_arm','LIMBS'))
    def test_contour_recipe_coefficients(self):
        for key,label,regions,coef,tier,radius in d.CONTOUR_PATCHES:
            self.assertEqual(len(set(regions)),3);self.assertAlmostEqual(sum(coef),1.)
            self.assertTrue(all(v>0 for v in coef));self.assertGreater(radius,0)
    def test_no_mutation(self):
        a,g=grid();c=controls();before=repr(c);d.plan(a,g,c,0,2.24);self.assertEqual(repr(c),before)
if __name__=='__main__':unittest.main()
