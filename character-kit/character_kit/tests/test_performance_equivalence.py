"""Optimization equivalence; no timing assertions on arbitrary hardware."""
import importlib.util,pathlib,unittest,numpy as np
P=pathlib.Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name,P/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
ss=load('surface_smooth');face=load('face');lw=load('landmark_weights');core=load('core');precision=load('precision')
class Equivalence(unittest.TestCase):
    def fixture(self):
        x,y=np.meshgrid(np.arange(30)*.11,np.arange(20)*.11)
        a=np.stack([x.ravel(),y.ravel(),np.sin(x.ravel())*.1],axis=1)
        e=[];t=[]
        for j in range(20):
            for i in range(30):
                k=j*30+i
                if i<29:e.append((k,k+1))
                if j<19:e.append((k,k+30))
                if i<29 and j<19:t.extend([(k,k+1,k+30),(k+1,k+31,k+30)])
        return a,e,t
    def test_sparse_matches_full_reference(self):
        a,e,_=self.fixture();p=ss.prepare(a,e);rng=np.random.default_rng(117)
        for radius in (.2,.5,1.):
            w=np.clip(1-np.linalg.norm(a-a[240],axis=1)/radius,0,1)
            mask=(rng.random(len(a))<.08).astype(float)
            raw=a+(w*(1-mask))[:,None]*[.012,-.025,.035]
            alpha=.65*.65*np.clip(4*w*(1-w),0,1)*(1-mask)
            alpha[(w<=1e-8)|(w>=.95)|(mask>=1-1e-8)]=0
            original=raw-a;delta=original.copy();best=delta.copy()
            best_score=ss.roughness(a,raw,w,p)
            for _ in range(6):
                target=.85*ss.average(delta,p)+.15*original
                delta+=(target-delta)*alpha[:,None]
                score=ss.roughness(a,a+delta,w,p)
                if score<best_score:best=delta.copy();best_score=score
            expected=a+best;expected[alpha==0]=raw[alpha==0]
            np.testing.assert_array_equal(ss.smooth_local(a,raw,w,p,6,.65,mask),expected)
    def test_cached_quality_matches(self):
        a,e,t=self.fixture();ref=face.quality_reference(a,e,t);rng=np.random.default_rng(19)
        for scale in (.001,.05,.7):
            w=np.zeros(len(a));w[200:250]=rng.random(50)
            raw=a+rng.normal(size=a.shape)*w[:,None]*scale
            refined=a+.8*(raw-a)
            np.testing.assert_array_equal(face.select_regularized_cached(a,raw,refined,w,ref),face.select_regularized(a,raw,refined,e,w))
            self.assertEqual(face.severe_quality_cached(a,raw,ref),face.severe_quality(a,raw,e,t))
    def test_quality_empty(self):
        a=np.zeros((3,3));ref=face.quality_reference(a,[],[])
        self.assertEqual(face.severe_quality_cached(a,a,ref),{'short':0,'long':0,'collapsed':0})
    def test_seam_batches_match(self):
        rng=np.random.default_rng(30);a=rng.normal(size=(19,3))
        raw=a.copy();raw[:6]+=1;raw[6:8]+=2
        result=raw+rng.normal(size=a.shape)*.01
        protect=np.zeros(len(a));protect[7]=1
        groups=tuple(np.array(x) for x in [(0,1),(2,3),(4,5),(6,7),(8,9,10),(11,12,13),(14,15,16,17)])
        batches=lw.prepare_seam_batches(groups)
        np.testing.assert_array_equal(lw.synchronize_displacement_batched(a,raw,result,batches,protect,1e-6),lw.synchronize_displacement(a,raw,result,groups,protect,1e-6))
    def test_inplace_inheritance(self):
        d={'a':{'parent':None,'kind':'JOINT'},'b':{'parent':'a','kind':'SURFACE'}}
        w={'a':np.array([.125,0],np.float32),'b':np.array([0,.25],np.float32)}
        expected=core.inherited_weights(d,w);actual=core.inherited_weights(d,w,copy=False)
        self.assertIs(actual,w)
        for k in w:np.testing.assert_array_equal(actual[k],expected[k])
    def test_vectorized_active_influence(self):
        rng=np.random.default_rng(832);a,e,_=self.fixture()
        rest=np.eye(4);controls={str(i):{'rest':rest.tolist(),'enabled':i%7!=0} for i in range(80)}
        weights={k:rng.random(len(a),dtype=np.float32) for k in controls}
        for count in (0,1,7,40,80):
            current={}
            for i in range(count):
                m=rest.copy();m[0,3]=1e-10 if i%5==0 else .01*(i+1);current[str(i)]=m
            expected=np.zeros(len(a))
            for k,v in controls.items():
                if v['enabled'] and not np.allclose(current.get(k,rest),rest,rtol=0,atol=1e-9):
                    expected=np.maximum(expected,np.clip(weights[k],0,1))
            np.testing.assert_array_equal(precision.active_influence(a,controls,current,weights),expected)
    def test_quality_multiple_regions(self):
        a,e,t=self.fixture();ref=face.quality_reference(a,e,t);rng=np.random.default_rng(93)
        for count in (1,10,100,600):
            ix=rng.choice(len(a),count,replace=False);w=np.zeros(len(a));w[ix]=rng.random(count)
            raw=a+rng.normal(size=a.shape)*w[:,None]*.02
            refined=a+.92*(raw-a)
            np.testing.assert_array_equal(face.select_regularized_cached(a,raw,refined,w,ref),face.select_regularized(a,raw,refined,e,w))
if __name__=='__main__':unittest.main()
