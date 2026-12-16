import importlib.util,pathlib,unittest,numpy as np
spec=importlib.util.spec_from_file_location('ck_wizard',pathlib.Path(__file__).resolve().parents[1]/'wizard.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)

def sphere(center=(0,0,0),scale=(.7,.5,1.2)):
    theta=np.linspace(0,np.pi,40);phi=np.linspace(0,2*np.pi,80,endpoint=False)
    t,p=np.meshgrid(theta,phi);a=np.stack((np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)),axis=-1).reshape(-1,3)
    return a*np.array(scale)+np.array(center)

class WizardTests(unittest.TestCase):
    def test_essential_count(self):self.assertEqual(len(w.steps('ESSENTIAL')),14)
    def test_quick_count(self):self.assertEqual(len(w.steps('QUICK')),25)
    def test_full_count(self):self.assertEqual(len(w.steps('FULL')),39)
    def test_unique_steps(self):self.assertEqual(len({x[0] for x in w.steps('FULL')}),39)
    def test_eye_center_snap_policy(self):
        for kind in ('SCALE','SURFACE','FREE','JOINT','VOLUME'):
            self.assertFalse(w.surface_snap_allowed('ORBIT',kind,True))
        self.assertTrue(w.surface_snap_allowed('EYE_OUT','SURFACE',True))
        self.assertFalse(w.surface_snap_allowed('EYE_OUT','SURFACE',False))
        self.assertFalse(w.surface_snap_allowed('ELBOW','JOINT',True))
    def test_center_policy(self):
        for region in ('CHIN','FOREHEAD','NOSE_ROOT','NOSE_BRIDGE','NOSE','PHILTRUM','MOUTH_CENTER','LIP_UP','LIP_LOW','HEAD','NECK','WAIST','STERNUM','PELVIS_VOLUME','COLUMELLA','CHIN_CREASE'):self.assertTrue(w.centered(region),region)
    def test_bilateral_policy(self):
        for region in ('JAW','CHEEK','ORBIT','EYE_OUT','NOSE_WING','MOUTH','CHEST_VOLUME','ELBOW','KNEE','CUSTOM'):self.assertFalse(w.centered(region),region)
    def test_center_nonzero_plane(self):
        a=sphere((2,0,0));p=w.suggest(a,2,'CHIN',True);self.assertEqual(p[0],2)
    def test_paired_side(self):
        a=sphere();self.assertGreater(w.suggest(a,0,'ORBIT',True)[0],0)
    def test_front_direction(self):
        a=sphere();self.assertLess(w.suggest(a,0,'NOSE',True,-1)[1],0);self.assertGreater(w.suggest(a,0,'NOSE',True,1)[1],0)
    def test_approximate_order(self):
        a=sphere();self.assertGreater(w.suggest(a,0,'ORBIT',True)[2],w.suggest(a,0,'CHIN',True)[2]);self.assertGreater(w.suggest(a,0,'NOSE',True)[2],w.suggest(a,0,'MOUTH_CENTER',True)[2])
    def test_head_fraction(self):
        a=sphere();self.assertGreater(w.suggest(a,0,'CHIN',False,head_fraction=.2)[2],w.suggest(a,0,'CHIN',False,head_fraction=.4)[2])
    def test_suggestions_finite_all(self):
        a=sphere()
        for region in w.SPECS:self.assertTrue(np.isfinite(w.suggest(a,0,region)).all(),region)
    def test_bad_geometry(self):
        for a in ([],np.zeros((4,3)),np.array([[np.nan,0,0]])):
            with self.assertRaises(ValueError):w.suggest(a,0,'CHIN')
    def test_bad_front(self):
        with self.assertRaises(ValueError):w.suggest(sphere(),0,'NOSE',True,0)
    def test_legacy_label_filter(self):
        labels={'턱 중심':'CHIN','눈꼬리':'EYE_OUT'};d={'a':{'label':'턱 중심.L'},'b':{'label':'눈꼬리.R'},'c':{'label':'새 이름','region':'NOSE'}}
        self.assertEqual(w.filter_ids(d,labels,'FACE'),['a']);self.assertEqual(w.filter_ids(d,labels,'EYES'),['b']);self.assertEqual(w.filter_ids(d,labels,'NOSE'),['c'])
    def test_filter_query(self):
        d={'a':{'label':'Eye Left','region':'ORBIT'},'b':{'label':'Eye Right','region':'ORBIT'},'c':{'label':'Eye Test','region':'NOSE'}}
        self.assertEqual(w.filter_ids(d,{},'EYES','RIGHT'),['b']);self.assertEqual(w.filter_ids(d,{},'ALL','eye'),['a','b','c'])
    def test_volume_legacy_filter(self):self.assertEqual(w.classify({'label':'다른 이름','volume_region':'CHEST_VOLUME'},{}),'TORSO')
    def test_detail_display_filters(self):
        controls={'a':{},'b':{},'x':{'detail_key':'x','detail_anchors':['a']},'y':{'detail_key':'y','detail_anchors':['b']}}
        ids=list(controls)
        self.assertEqual(w.display_ids(controls,ids,'PRIMARY'),['a','b'])
        self.assertEqual(w.display_ids(controls,ids,'LINKED','a'),['a','b','x'])
        self.assertEqual(w.display_ids(controls,ids,'LINKED','x'),['a','b','x'])
        self.assertEqual(w.display_ids(controls,ids,'ALL','x'),ids)
    def test_unmapped_group(self):self.assertEqual(w.classify({'label':'custom'},{}),'OTHER')

if __name__=='__main__':unittest.main()
