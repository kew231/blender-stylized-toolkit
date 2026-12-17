import unittest,sys,types,pathlib,importlib,numpy as np
pkg=types.ModuleType('ck_large_quality_test');pkg.__path__=[str(pathlib.Path(__file__).resolve().parents[1])];sys.modules[pkg.__name__]=pkg
q=importlib.import_module(pkg.__name__+'.large_body_quality')
class Selection(unittest.TestCase):
    def result(self,fs,rough):
        return np.zeros((3,3)),dict(channel_factors=dict(zip(q.NAMES,fs)),normalized_roughness=rough)
    def test_medial_limit(self):
        x=np.array([-.02,-.01,0.,.01,.02,.5])
        d=np.array([.1,.1,0.,-.1,-.1,.01])
        y=x+q.modern.limit_medial_motion(x,d,0.)
        self.assertTrue(np.all(np.sign(y)==np.sign(x)))
        self.assertAlmostEqual(y[-1],.51)
        self.assertTrue(np.all(np.abs(y[:2])>=.2*np.abs(x[:2])-1e-10))
    def test_no_channel_regression(self):
        a=self.result([1]*13,.1);b=self.result([.9]+[1]*12,.02)
        self.assertIs(q.choose(a,b,np.ones(13,bool)),a)
    def test_transition_guard(self):
        a=self.result([1]*13,.10);a[1]['normalized_transition_p95']=.10
        b=self.result([1]*13,.08);b[1]['normalized_transition_p95']=.13
        self.assertIs(q.choose(a,b,np.ones(13,bool)),a)
    def test_smoother_equal_strength(self):
        a=self.result([1]*13,.1);b=self.result([1]*13,.08)
        self.assertIs(q.choose(a,b,np.ones(13,bool)),b)
    def test_more_strength_requires_quality(self):
        a=self.result([.5]*13,.1);b=self.result([1]*13,.15)
        self.assertIs(q.choose(a,b,np.ones(13,bool)),a)
        c=self.result([1]*13,.105)
        self.assertIs(q.choose(a,c,np.ones(13,bool)),c)
    def test_joint_guard_rejects_compression_despite_roughness(self):
        a=self.result([1]*13,.10);b=self.result([1]*13,.07)
        a[1]['joint_quality']={'knee_0':dict(compression_p95=.1,strain_p95=.1,compression_p99=.12)}
        b[1]['joint_quality']={'knee_0':dict(compression_p95=.2,strain_p95=.2,compression_p99=.25)}
        self.assertIs(q.choose(a,b,np.ones(13,bool)),a)
    def test_joint_improvement_at_comparable_roughness(self):
        a=self.result([1]*13,.10);b=self.result([1]*13,.104)
        a[1]['joint_quality']={'knee_0':dict(compression_p95=.2,strain_p95=.2,compression_p99=.25)}
        b[1]['joint_quality']={'knee_0':dict(compression_p95=.1,strain_p95=.1,compression_p99=.12)}
        self.assertIs(q.choose(a,b,np.ones(13,bool)),b)
    def test_directional_target_tracks_requested_radial_scale(self):
        base=np.array([[i*.01,j*.01,0.] for i in range(4) for j in range(4)])
        e=np.array([(i,i+1) for i in range(16) if i%4!=3])
        lengths=np.linalg.norm(base[e[:,1]]-base[e[:,0]],axis=1)
        ref=(e,lengths,np.empty((0,3),int),np.empty(0))
        plan=dict(h=1.,legs=[(np.array([0,0,.2]),np.zeros(3),np.array([0,0,-.2]),np.ones(16))],arms=[])
        v=np.zeros(13);v[6]=.5
        specs=q.joint_targets(base,plan,v,ref)
        self.assertIn('knee_0',specs)
        self.assertTrue(np.allclose(specs['knee_0'][1],lengths*1.5))
        self.assertLess(q.joint_metrics(base*1.5,specs)['knee_0']['strain_p95'],1e-10)
    def test_local_projection_preserves_protected_and_stationary(self):
        base=np.array([[0.,0.,0.],[.02,0.,0.],[.04,0.,0.],[.06,0.,0.]])
        raw=base.copy();raw[1,0]=.009;raw[2,0]=.018
        e=np.array([[0,1],[1,2],[2,3]])
        specs={'knee_0':(e,np.full(3,.02),np.ones(3),np.ones(4))}
        protect=np.array([1.,0.,0.,0.])
        out=q.joint_polish(base,raw,specs,protect,[],1.)
        self.assertTrue(np.array_equal(out[[0,3]],raw[[0,3]]))
        self.assertLessEqual(np.max(np.linalg.norm(out-raw,axis=1)),.006+1e-10)
        self.assertLess(q.joint_metrics(out,specs)['knee_0']['compression_p95'],q.joint_metrics(raw,specs)['knee_0']['compression_p95'])
    def test_joint_patch_preserves_joint_translation(self):
        a=np.array([[0.,0.,0.],[.02,0.,0.],[.04,0.,0.],[.06,0.,0.]])
        x=a+np.array([.01,0.,0.])
        donor=x+np.array([[.2,0.,0.],[.21,0.,0.],[.19,0.,0.],[.2,0.,0.]])
        specs={'knee_0':(np.array([[1,2]]),np.array([.02]),np.ones(1),np.array([0.,1.,1.,0.]))}
        out=q.joint_patch(a,x,donor,specs,np.zeros(4),[])
        self.assertTrue(np.array_equal(out[[0,3]],x[[0,3]]))
        self.assertTrue(np.allclose(out[[1,2]].mean(axis=0),x[[1,2]].mean(axis=0)))
        self.assertFalse(np.array_equal(out,x))
    def test_contour_metric_ignores_uniform_radial_scale(self):
        z=np.linspace(0,1,101);angles=np.linspace(0,2*np.pi,16,endpoint=False)
        a=np.array([[.1*np.cos(t),.1*np.sin(t),v] for v in z for t in angles])
        plan=dict(legs=[(np.array([0,0,1.]),np.array([0,0,.5]),np.zeros(3),np.ones(len(a)))],arms=[])
        specs=q.contour_specs(a,plan)
        self.assertEqual(len(specs),2)
        scaled=a*np.array([1.4,1.4,.7])
        self.assertTrue(all(v['bend_p95']<1e-10 for v in q.contour_metrics(scaled,specs).values()))
        pinched=scaled.copy();pinched[:,:2]*=(1.-.5*np.exp(-((a[:,2]-.74)/.035)**2))[:,None]
        self.assertGreater(q.contour_metrics(pinched,specs)['leg_0_thigh']['bend_p95'],.05)
    def test_contour_guard_rejects_new_limb_ridge(self):
        a=self.result([1]*13,.10);b=self.result([1]*13,.07)
        a[1]['limb_contour']={'leg_0_thigh':dict(bend_p95=.05,step_p95=.07)}
        b[1]['limb_contour']={'leg_0_thigh':dict(bend_p95=.18,step_p95=.20)}
        self.assertIs(q.choose(a,b,np.ones(13,bool)),a)
    def test_limb_patch_preserves_axial_coordinate_and_protection(self):
        z=np.linspace(0,1,51);angles=np.linspace(0,2*np.pi,12,endpoint=False)
        a=np.array([[.1*np.cos(t),.1*np.sin(t),v] for v in z for t in angles])
        x=a*np.array([1.2,1.2,.8]);donor=a*np.array([1.4,1.4,.9])+np.array([.02,0.,.3])
        plan=dict(legs=[(np.array([0,0,1.]),np.array([0,0,.5]),np.zeros(3),np.ones(len(a)))],arms=[])
        protect=np.zeros(len(a));protect[310]=1
        out=q.limb_patch(a,x,donor,plan,protect,[],'knee',1.)
        self.assertTrue(np.array_equal(out[:,2],x[:,2]))
        self.assertTrue(np.array_equal(out[310],x[310]))
        self.assertTrue(np.array_equal(out[[0,-1]],x[[0,-1]]))
        self.assertFalse(np.array_equal(out,x))
    def test_contact_blend_rolls_back_only_contact_neighborhood(self):
        a=np.array([[i*.02,j*.02,0.] for i in range(20) for j in range(3)])
        e=np.array([(i,i+3) for i in range(57)]+[(i,i+1) for i in range(60) if i%3!=2])
        tri=np.array([[0,1,3],[3,4,6]])
        graph=q.surface_smooth.prepare(a,e)
        ref=q.adaptive_engine.distortion_reference(a,e,tri)
        safe=a+np.array([0.,0.,.01]);donor=safe+np.array([0.,0.,.005])
        def query(x):
            return [(0,1)] if x[0,2]>.012 else []
        out=q.contact_blend(a,safe,donor,np.zeros(len(a)),[],ref,graph,query,tri)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out[0,2],safe[0,2],places=7)
        self.assertGreater(out[-1,2],safe[-1,2]+.003)
        self.assertFalse(query(out))
    def test_arm_axial_exact_landmarks_and_distal_translation(self):
        s=np.zeros(3);e=np.array([.3,0.,0.]);w=np.array([.55,.05,0.])
        a=np.array([s,e,w,w+(w-e)*.2])
        d=q.modern.arm_delta_axial(a,s,e,w,-.2,.25,0.)
        np.testing.assert_allclose(d[0],0.,atol=1e-12)
        np.testing.assert_allclose(d[1],-.2*(e-s),atol=1e-12)
        np.testing.assert_allclose(d[2:],np.tile(-.2*(e-s)+.25*(w-e),(2,1)),atol=1e-12)
    def test_triangle_quality_detects_compression_and_slivers(self):
        a=np.array([[0.,0.,0.],[1.,0.,0.],[.5,np.sqrt(3.)*.5,0.]])
        t=np.array([[0,1,2]])
        area,compact=q.triangle_measure(a[t])
        self.assertAlmostEqual(compact[0],1.)
        specs={'knee_0':(t,area,compact)}
        self.assertAlmostEqual(q.joint_face_metrics(a,specs)['knee_0']['aspect_loss_p95'],0.)
        b=a.copy();b[2,1]*=.2
        m=q.joint_face_metrics(b,specs)['knee_0']
        self.assertGreater(m['area_compression_p95'],1.)
        self.assertGreater(m['aspect_loss_p95'],.5)
    def test_face_guard_rejects_new_slivers(self):
        a=self.result([1]*13,.10);b=self.result([1]*13,.07)
        a[1]['joint_face_quality']={'knee_0':dict(area_compression_p95=.1,aspect_loss_p95=.1)}
        b[1]['joint_face_quality']={'knee_0':dict(area_compression_p95=.1,aspect_loss_p95=.2)}
        self.assertIs(q.choose(a,b,np.ones(13,bool)),a)
    def test_anatomical_profile_is_c2_at_sections(self):
        field=q.large_body_field
        x=np.array([0.,.4,1.]);y=np.array([0.,.35,.1])
        np.testing.assert_allclose(field.profile(x,x,y),y)
        eps=1e-4
        p=field.profile(np.array([.4-2*eps,.4-eps,.4,.4+eps,.4+2*eps]),x,y)
        self.assertLess(abs(p[2]-p[1])/eps,1e-5)
        self.assertLess(abs(p[3]-p[2])/eps,1e-5)
        self.assertLess(abs(p[2]-2*p[1]+p[0])/eps**2,.05)
        self.assertLess(abs(p[4]-2*p[3]+p[2])/eps**2,.05)
    def test_anatomical_centerline_has_continuous_tangent(self):
        field=q.large_body_field
        z=np.array([0.,.4,1.]);x=np.array([.1,.15,.12])
        np.testing.assert_allclose(field.centerline(z,z,x),x)
        e=1e-5;p=field.centerline(np.array([.4-e,.4,.4+e]),z,x)
        self.assertLess(abs((p[2]-2*p[1]+p[0])/e),1e-4)
    def test_anatomical_arm_has_exact_landmark_translation(self):
        s=np.zeros(3);e=np.array([.3,0.,0.]);w=np.array([.55,.05,0.])
        a=np.array([s,e,w,w+(w-e)*.2])
        d=q.large_body_field.arm_field(a,s,e,w,-.2,.25,.35,.2)
        np.testing.assert_allclose(d[0],0.,atol=1e-12)
        np.testing.assert_allclose(d[1],-.2*(e-s),atol=1e-12)
        np.testing.assert_allclose(d[2:],np.tile(-.2*(e-s)+.25*(w-e),(2,1)),atol=1e-12)
    def test_whole_chain_profile_detects_local_knee_notch(self):
        z=np.linspace(0,1,201);angles=np.linspace(0,2*np.pi,24,endpoint=False)
        a=np.array([[.15+.08*np.cos(t),.08*np.sin(t),v] for v in z for t in angles])
        plan=dict(legs=[(np.array([.15,0,1.]),np.array([.15,0,.5]),np.array([.15,0,0.]),np.ones(len(a)))],arms=[])
        specs=q.chain_profile_specs(a,plan)
        self.assertIn('leg_0',specs)
        b=a.copy();b[:,:2]=(b[:,:2]-[.15,0.])*1.3+[.15,0.]
        uniform=q.chain_profile_metrics(b,specs)['leg_0']
        self.assertLess(max(uniform.values()),1e-10)
        b[:,:2]=(b[:,:2]-[.15,0.])*(1-.5*np.exp(-((a[:,2]-.5)/.045)**2))[:,None]+[.15,0.]
        self.assertGreater(max(q.chain_profile_metrics(b,specs)['leg_0'].values()),.03)
    def test_c2_axial_monotonic_at_extreme_requests(self):
        import itertools
        field=q.large_body_field
        k=np.array([0.,.22,.52,.85,1.])
        x=np.linspace(-.1,1.1,4001)
        for scales in itertools.product((.6,1.,1.4),repeat=4):
            scales=np.asarray(scales)
            y=x+field.axial_c2(x,k,scales)
            self.assertTrue(np.all(np.diff(y)>0))
            expected=k[0]+np.r_[0.,np.cumsum(np.diff(k)*scales)]
            np.testing.assert_allclose(k+field.axial_c2(k,k,scales),expected,atol=1e-12)
    def test_c2_axial_shared_slope_and_curvature(self):
        field=q.large_body_field;k=np.array([0.,.4,1.]);s=[.6,1.4]
        eps=1e-4;x=.4+eps*np.arange(-2,3)
        p=x+field.axial_c2(x,k,s)
        self.assertLess(abs(p[2]-2*p[1]+p[0])/eps**2,.04)
        self.assertLess(abs(p[4]-2*p[3]+p[2])/eps**2,.04)
    def test_plateau_axial_monotonic_and_exact_extremes(self):
        import itertools
        field=q.large_body_field;k=np.array([0.,.22,.52,.85,1.])
        x=np.linspace(-.1,1.1,4001)
        for scales in itertools.product((.6,1.,1.4),repeat=4):
            s=np.array(scales);y=x+field.axial_plateau(x,k,s)
            self.assertTrue(np.all(np.diff(y)>0))
            expected=k[0]+np.r_[0.,np.cumsum(np.diff(k)*s)]
            np.testing.assert_allclose(k+field.axial_plateau(k,k,s),expected,atol=1e-12)
        x=np.array([.1,.2,.3,.4])
        y=x+field.axial_plateau(x,[0.,.5,1.],[.65,1.35])
        np.testing.assert_allclose(np.diff(y),np.diff(y)[0],atol=1e-12)
    def test_section_clearance_preserves_width_and_neutral(self):
        field=q.large_body_field
        z=np.repeat(np.linspace(0,1,81),3)
        x=np.tile([.02,.07,.12],81)
        mask=np.ones(len(z))
        np.testing.assert_array_equal(field.section_clearance(z,x,np.zeros(len(z)),mask,1.,0.,0.,1.),0.)
        dx=np.full(len(z),-.04)
        shift=field.section_clearance(z,x,dx,mask,1.,0.,0.,1.)
        out=x+dx+shift
        self.assertTrue(np.all(out>=.15*x-1e-10))
        np.testing.assert_allclose(np.diff(out.reshape(-1,3),axis=1),.05,atol=1e-12)
        np.testing.assert_allclose(field.section_clearance(z,-x,-dx,mask,-1.,0.,0.,1.),-shift)
    def test_measured_center_corrects_offcenter_anatomical_guide(self):
        field=q.large_body_field
        z=np.linspace(0,1,101);ang=np.linspace(0,2*np.pi,24,endpoint=False)
        a=np.array([[.2+.04*4*t*(1-t)+.08*np.cos(u),.07*np.sin(u),t] for t in z for u in ang])
        p=np.array([.2,0.,1.]);k=np.array([.2,0.,.5]);an=np.array([.2,0.,0.])
        c=field.measured_leg_center(a,p,k,an,np.ones(len(a)))
        mid=np.isclose(a[:,2],.5)
        self.assertLess(abs(c[mid,0].mean()-.24),.015)
        np.testing.assert_allclose(c[np.isclose(a[:,2],0.),0],.2)
        np.testing.assert_allclose(c[np.isclose(a[:,2],1.),0],.2)
    def test_mass_profile_fills_narrow_section_more_than_broad_section(self):
        field=q.large_body_field.large_body_profiles
        z=np.linspace(0,1,201);ang=np.linspace(0,2*np.pi,24,endpoint=False)
        rad=.12-.055*np.exp(-((z-.5)/.13)**2)
        a=np.array([[r*np.cos(u),r*np.sin(u),t] for t,r in zip(z,rad) for u in ang])
        g=field.mass_gain(a,a[:,2],np.ones(len(a)),(np.array([1.,0.,0.]),np.array([0.,1.,0.])))
        self.assertGreater(float(g[np.isclose(a[:,2],.5)].mean()),float(g[np.isclose(a[:,2],.25)].mean())+.1)
        self.assertTrue(np.all((g>=.78-1e-12)&(g<=1.65+1e-12)))
    def test_soft_mass_intent_does_not_change_athletic_requests(self):
        p=q.large_body_field.large_body_profiles
        v=np.zeros(13);v[0]=.35;v[2]=-.25;v[5]=.3
        self.assertFalse(p.soft_mass_request(v))
        v[2]=.4;v[3]=.3;v[9]=-.3
        self.assertTrue(p.soft_mass_request(v))
    def test_mass_selection_requires_fullness_and_no_regression(self):
        a=self.result([1]*13,.10);b=self.result([1]*13,.101)
        for item in (a,b):item[1]['normalized_transition_p95']=.1
        a[1]['joint_fullness']={'knee_0':dict(width_ratio=.60,depth_ratio=.80)}
        b[1]['joint_fullness']={'knee_0':dict(width_ratio=.75,depth_ratio=.81)}
        self.assertIs(q.choose_structural(a,b,np.ones(13,bool),mass=True),b)
        b[1]['joint_fullness']['knee_0']['depth_ratio']=.60
        self.assertIs(q.choose_structural(a,b,np.ones(13,bool),mass=True),a)
    def test_chord_field_preserves_anatomical_landmarks(self):
        s=np.zeros(3);e=np.array([.3,0.,.02]);w=np.array([.55,.05,-.02])
        a=np.array([s,e,w,w+(w-s)*.2])
        d=q.large_body_field.arm_chord(a,s,e,w,-.2,.25,.35,.2)
        np.testing.assert_allclose(d[0],0.,atol=1e-12)
        np.testing.assert_allclose(d[1],-.2*(e-s),atol=1e-12)
        np.testing.assert_allclose(d[2:],np.tile(-.2*(e-s)+.25*(w-e),(2,1)),atol=1e-12)
    def test_chord_field_has_uniform_radial_gain_across_straight_elbow(self):
        s=np.zeros(3);e=np.array([.3,0.,0.]);w=np.array([.55,0.,0.])
        t=np.linspace(.15,.40,251);ang=np.linspace(0,2*np.pi,24,endpoint=False)
        a=np.array([[v,.04*np.cos(u),.03*np.sin(u)] for v in t for u in ang])
        y=a+q.large_body_field.arm_chord(a,s,e,w,-.2,-.15,.35,0.)
        spans=np.ptp(y.reshape(len(t),24,3),axis=1)
        np.testing.assert_allclose(spans[:,1],.08*1.35,atol=1e-12)
        np.testing.assert_allclose(spans[:,2],.06*1.35,atol=1e-12)
    def test_balanced_gain_redistributes_without_zero_or_negative_growth(self):
        p=q.large_body_field.large_body_profiles
        z=np.linspace(0,1,201);ang=np.linspace(0,2*np.pi,32,endpoint=False)
        rad=.08+.045*np.exp(-((z-.34)/.11)**2)-.018*np.exp(-((z-.62)/.10)**2)
        a=np.array([[r*np.cos(u),r*np.sin(u),t] for t,r in zip(z,rad) for u in ang])
        mask=np.ones(len(a));axes=(np.array([1.,0.,0.]),np.array([0.,1.,0.]))
        g=p.balanced_gain(a,a[:,2],mask,axes,.35)
        self.assertTrue(np.all((g>=.42-1e-12)&(g<=1.85+1e-12)))
        self.assertLess(g[np.isclose(a[:,2],.34)].mean(),g[np.isclose(a[:,2],.62)].mean())
        np.testing.assert_array_equal(p.balanced_gain(a,a[:,2],mask,axes,0.),1.)
        np.testing.assert_array_equal(p.balanced_gain(a,a[:,2],mask,axes,-.3),1.)
    def test_prominence_detects_bulges_and_notches(self):
        z=np.linspace(0,1,201);ang=np.linspace(0,2*np.pi,32,endpoint=False)
        a=np.array([[.15+.08*np.cos(u),.08*np.sin(u),t] for t in z for u in ang])
        plan=dict(legs=[(np.array([.15,0,1.]),np.array([.15,0,.5]),np.array([.15,0,0.]),np.ones(len(a)))],arms=[])
        spec=q.chain_profile_specs(a,plan)
        normal=q.prominence_metrics(a,spec)['leg_0']
        b=a.copy();gain=1+.4*np.exp(-((a[:,2]-.34)/.08)**2)-.25*np.exp(-((a[:,2]-.64)/.08)**2)
        b[:,:2]=(a[:,:2]-[.15,0.])*gain[:,None]+[.15,0.]
        changed=q.prominence_metrics(b,spec)['leg_0']
        self.assertGreater(changed['peak_p95'],normal['peak_p95']+.05)
        self.assertGreater(changed['notch_p95'],normal['notch_p95']+.05)
    def test_balanced_selection_never_rewards_weaker_expansion(self):
        a=self.result([1]*13,.10);b=self.result([1]*13,.102)
        for item in (a,b):item[1]['normalized_transition_p95']=.1
        a[1]['prominence']={'leg_0':dict(peak_p95=.18,notch_p95=.16,mean_scale=1.35)}
        b[1]['prominence']={'leg_0':dict(peak_p95=.12,notch_p95=.11,mean_scale=1.34)}
        self.assertIs(q.choose_balanced(a,b,np.ones(13,bool)),b)
        b[1]['prominence']['leg_0']['mean_scale']=1.20
        self.assertIs(q.choose_balanced(a,b,np.ones(13,bool)),a)
    def test_directional_growth_retains_cross_section_axes(self):
        f=q.large_body_field;s=np.zeros(3);e=np.array([.3,0.,0.]);w=np.array([.6,0.,0.])
        u=np.linspace(0,2*np.pi,32,endpoint=False)
        a=np.column_stack((np.full(len(u),.3),.05*np.cos(u),.03*np.sin(u)))
        for field in (f.arm_field,f.arm_chord):
            y=a+field(a,s,e,w,0.,0.,.30,0.,radial_gain=.5,depth_gain=1.5)
            np.testing.assert_allclose(np.ptp(y,axis=0)[1:],[.10*1.45,.06*1.15],atol=1e-12)
            y=a+field(a,s,e,w,0.,0.,0.,0.,radial_gain=.5,depth_gain=1.5)
            np.testing.assert_allclose(y,a,atol=1e-12)
    def test_section_fit_basis_preserves_protection_and_ends(self):
        z=np.linspace(0,1,101);ang=np.linspace(0,2*np.pi,24,endpoint=False)
        a=np.array([[.2+.08*np.cos(u),.07*np.sin(u),t] for t in z for u in ang])
        p=np.array([.2,0.,1.]);k=np.array([.2,0.,.5]);an=np.array([.2,0.,0.])
        plan=dict(legs=[(p,k,an,np.ones(len(a)))],arms=[])
        fixed=(a[:,2]>.3)&(a[:,2]<.32)
        b=q.large_body_fit.basis(a,plan,'legs',fixed,[])
        self.assertEqual(b.shape,(len(a),3,17))
        np.testing.assert_array_equal(b[fixed],0.)
        np.testing.assert_array_equal(b[(a[:,2]==0)|(a[:,2]==1)],0.)
        self.assertTrue(np.isfinite(b).all())
    def test_section_fit_reduces_measured_distortion_without_reducing_width(self):
        z=np.linspace(0,1,141);ang=np.linspace(0,2*np.pi,24,endpoint=False)
        a=np.array([[.2+.08*np.cos(u),.08*np.sin(u),t] for t in z for u in ang])
        p=np.array([.2,0.,1.]);k=np.array([.2,0.,.5]);an=np.array([.2,0.,0.])
        plan=dict(legs=[(p,k,an,np.ones(len(a)))],arms=[],h=1.)
        raw=a.copy()
        gain=1.3+.16*np.exp(-((a[:,2]-.34)/.11)**2)-.10*np.exp(-((a[:,2]-.62)/.11)**2)
        raw[:,:2]=(raw[:,:2]-[.2,0.])*gain[:,None]+[.2,0.]
        n=len(ang);edges=[]
        for i in range(len(z)):
            for j in range(n):
                v=i*n+j;edges.append((v,i*n+(j+1)%n))
                if i<len(z)-1:edges.append((v,v+n))
        edges=np.array(edges);target=np.linalg.norm(raw[edges[:,1]]-raw[edges[:,0]],axis=1)
        spec={'knee_0':(edges,target,np.ones(len(edges)),np.ones(len(a)))}
        cs=q.chain_profile_specs(a,plan)
        fit,report=q.large_body_fit.fit(a,raw,plan,np.zeros(len(a)),[],cs,spec)
        old=q.prominence_metrics(raw,cs)['leg_0'];new=q.prominence_metrics(fit,cs)['leg_0']
        self.assertLess(new['peak_p95']+new['notch_p95'],old['peak_p95']+old['notch_p95'])
        self.assertLess(abs(new['mean_scale']-old['mean_scale']),.035)
        self.assertIn('legs',report)
    def test_exact_material_cut_width_and_interpolation(self):
        z=np.array([0.,.13,.32,.59,.81,1.]);ang=np.linspace(0,2*np.pi,64,endpoint=False)
        a=np.array([[.2+.08*np.cos(u),.06*np.sin(u),t] for t in z for u in ang])
        p=np.array([.2,0.,1.]);k=np.array([.2,0.,.5]);an=np.array([.2,0.,0.])
        plan=dict(legs=[(p,k,an,np.ones(len(a)))],arms=[])
        n=len(ang);e=np.array([(i*n+j,(i+1)*n+j) for i in range(len(z)-1) for j in range(n)])
        f=q.large_body_fit;spec=f.cut_specs(a,plan,e)
        self.assertIn('leg_0',spec)
        self.assertGreaterEqual(sum(c is not None for c in spec['leg_0'][2]),19)
        b=a.copy();b[:,:2]=(a[:,:2]-[.2,0.])*1.3+[.2,0.]
        m=f.cut_metrics(b,spec)['leg_0']
        self.assertAlmostEqual(m['mean_scale'],1.3,places=10)
        self.assertLess(m['peak_p95']+m['notch_p95'],1e-10)
        c=next(c for c in spec['leg_0'][2] if c is not None)
        basis=np.zeros((len(a),3,1));basis[:,0,0]=a[:,0]-.2
        width,deriv=f.cut_width(a,c,np.array([1.,0.,0.]),basis)
        self.assertAlmostEqual(width,deriv[0],places=10)
    def test_v2_signed_sections_detect_diagonal_bulge(self):
        v=q.large_body_v2
        z=np.linspace(0,1,101);theta=np.linspace(0,2*np.pi,48,endpoint=False)
        a=np.array([[.2+.08*np.cos(u),.08*np.sin(u),t] for t in z for u in theta])
        n=len(theta);e=np.array([(i*n+j,(i+1)*n+j) for i in range(len(z)-1) for j in range(n)])
        plan=dict(legs=[(np.array([.2,0,1]),np.array([.2,0,.5]),np.array([.2,0,0]),np.ones(len(a)))],arms=[],h=1.,plane=0.)
        sec=v.sections(a,plan,e);self.assertEqual(len(sec['leg_0'][0]),32)
        normal=v.describe(a,sec)['leg_0']
        b=a.copy();t=a[:,2];angle=np.tile(theta,len(z))
        gain=1+.35*np.exp(-((t-.5)/.09)**2)*np.maximum(np.cos(angle-np.pi/4),0)**8
        b[:,:2]=(a[:,:2]-[.2,0])*gain[:,None]+[.2,0.]
        changed=v.describe(b,sec)['leg_0']
        self.assertGreater(changed['worst'],normal['worst']+.05)
        B=v.angular_basis(a,plan,'legs',np.zeros(len(a)),[])
        cut=next(c for c in sec['leg_0'][1] if c is not None);axes=sec['leg_0'][0]
        y,j=v.supports(a,axes,cut,B)
        eps=1e-6
        yp,_=v.supports(a+eps*B[:,:,0],axes,cut)
        np.testing.assert_allclose((yp-y)/eps,j[:,0],atol=1e-7)
    def test_v2_hinge_jacobian_and_rigid_endpoints(self):
        v=q.large_body_v2
        a=np.array([[0.,0.,0.],[0.,.2,0.],[0.,0.,.2],[0.,.2,.2]])
        ids=np.arange(4);tri=np.array([[0,1,2],[1,2,3]])
        spec=(ids,tri,np.array([0.,.5,1.,1.]),np.zeros(3),np.array([0]),np.array([1.]),np.array([1.,0.,0.]))
        b=np.random.default_rng(27).normal(size=(4,3,3))*.01
        x=a.copy();y,j=v.pose(x,a,spec,90,b)
        np.testing.assert_allclose(y[0,0],a[0],atol=1e-12)
        np.testing.assert_allclose(y[0,2],[0.,-.2,0.],atol=1e-12)
        for i in range(3):
            yp,_=v.pose(x+1e-5*b[:,:,i],a,spec,90)
            np.testing.assert_allclose((yp-y)/1e-5,j[:,:,:,i],atol=1e-8)
    def test_bridge_outer_transition_preserves_protected_and_remote_vertices(self):
        b=q.large_body_bridge
        z=np.linspace(.20,.95,101);ang=np.linspace(0,2*np.pi,48,endpoint=False)
        a=np.array([[.20+.07*np.cos(t),.07*np.sin(t),v] for v in z for t in ang])
        p=np.array([.20,0.,.65]);j=np.array([.20,0.,.40]);an=np.array([.20,0.,.20])
        plan=dict(legs=[(p,j,an,np.ones(len(a)))],arms=[],plane=0.,h=1.,arm=np.zeros(len(a)))
        n=len(ang);e=np.array([(i*n+k,(i+1)*n+k) for i in range(len(z)-1) for k in range(n)])
        specs=b.prepare(a,plan,e);self.assertIn('hip_0',specs)
        raw=a.copy();raw[:,0]+=.014*np.exp(-((a[:,2]-.65)/.023)**2)
        fixed=(a[:,2]>.67)&(a[:,2]<.68);raw[fixed]=a[fixed]
        x,c=b.optimize(a,raw,plan,fixed,[],specs,'hip')
        self.assertTrue(np.isfinite(x).all());self.assertEqual(len(c),20)
        np.testing.assert_array_equal(x[fixed],a[fixed])
        outside=(a[:,2]<.52)|(a[:,2]>.755)
        np.testing.assert_array_equal(x[outside],raw[outside])
        self.assertLessEqual(np.max(np.linalg.norm(x-raw,axis=1)),.012+1e-12)
        self.assertLess(b.metrics(x,specs,1.)['hip_0']['p95'],b.metrics(raw,specs,1.)['hip_0']['p95'])
    def test_v2_locked_field_preserves_hinge_and_pivot_samples(self):
        v=q.large_body_v2
        z=np.linspace(0,1,81);theta=np.linspace(0,2*np.pi,32,endpoint=False)
        a=np.array([[.20+.08*np.cos(t),.08*np.sin(t),k] for k in z for t in theta])
        p=np.array([.20,0.,1.]);j=np.array([.20,0.,.5]);an=np.array([.20,0.,0.])
        plan=dict(legs=[(p,j,an,np.ones(len(a)))],arms=[],plane=0.,h=1.)
        n=len(theta);tri=np.array([(i*n+k,i*n+(k+1)%n,(i+1)*n+k) for i in range(len(z)-1) for k in range(n)])
        ps=v.pose_specs(a,plan,tri);self.assertIn('knee_0',ps)
        b=v.locked_basis(a,plan,'legs',np.zeros(len(a)),[],ps)
        ids,_,_,_,near,_,_=ps['knee_0']
        np.testing.assert_array_equal(b[np.r_[ids,near]],0.)
        self.assertGreater(np.max(np.abs(b)),.001)
        x=a+np.einsum('ijk,k->ij',b,np.full(b.shape[2],.02))
        for angle in (-120,-90,45,90,120):
            y,_=v.pose(x,a,ps['knee_0'],angle);ref,_=v.pose(a,a,ps['knee_0'],angle)
            np.testing.assert_allclose(y,ref,atol=1e-12)
    def test_anti_crush_polar_reconstruction_of_closed_material_ring(self):
        m=q.large_body_integrity
        z=np.linspace(0,1,101);theta=np.linspace(0,2*np.pi,48,endpoint=False)
        a=np.array([[.20+.075*np.cos(t),.075*np.sin(t),k] for k in z for t in theta])
        n=len(theta);tris=[]
        for i in range(len(z)-1):
            for k in range(n):
                p=i*n+k;r=i*n+(k+1)%n
                tris.extend(((p,r,p+n),(r,r+n,p+n)))
        tris=np.array(tris);edges=np.unique(np.sort(np.concatenate((tris[:,[0,1]],tris[:,[1,2]],tris[:,[2,0]])),axis=1),axis=0)
        p=np.array([.20,0.,1.]);j=np.array([.20,0.,.5]);an=np.array([.20,0.,0.])
        plan=dict(legs=[(p,j,an,np.ones(len(a)))],arms=[],plane=0.,h=1.)
        spec=m.surface_specs(a,plan,tris)
        self.assertIn('legs_0',spec)
        r=m.polar_samples(a,spec['legs_0'])[2]
        self.assertLess(np.max(np.abs(r-.075)),.0004)
        raw=a.copy();gain=1-.22*np.exp(-((a[:,2]-.5)/.038)**2)
        raw[:,:2]=(raw[:,:2]-[.2,0.])*gain[:,None]+[.2,0.]
        fixed=(a[:,2]<.2)|(a[:,2]>.8)
        x=m.polar_restore(a,raw,plan,spec,fixed,[],'legs',axial=.65)
        before=m.polar_measure(raw,spec)['legs_0'];after=m.polar_measure(x,spec)['legs_0']
        self.assertLess(after['notch99'],before['notch99']*.8)
        self.assertLess(after['ring95'],before['ring95'])
        self.assertLess(abs(after['mean_area']/before['mean_area']-1),.045)
        np.testing.assert_array_equal(x[fixed],a[fixed])
        # An open slice cannot silently claim a closed-ring area.
        broken=tris[~((tris[:,0]%n==0)|(tris[:,0]%n==1))]
        self.assertNotIn('legs_0',m.surface_specs(a,plan,broken))
    def test_anti_crush_principal_stretch_reports_collapse_not_rotation(self):
        m=q.large_body_integrity
        a=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        ids=np.array([[0,1,2]]);inv=np.eye(2)[None,:,:]
        rot=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        values,_=m.triangle_values(a @ rot,(ids,inv))
        np.testing.assert_allclose(values,0.,atol=1e-12)
        x=a*np.array([.5,1.,1.]);values,_=m.triangle_values(x,(ids,inv))
        np.testing.assert_allclose(values,np.log(2),atol=1e-12)
        rng=np.random.default_rng(21);b=rng.normal(size=(3,3,4))*.1
        val,jac=m.triangle_values(x,(ids,inv),b)
        for i in range(4):
            plus,_=m.triangle_values(x+1e-6*b[:,:,i],(ids,inv))
            for k in range(3):np.testing.assert_allclose((plus[k]-val[k])/1e-6,jac[k][:,i],atol=1e-6)
    def test_redistribute_projection_stays_on_incident_surface(self):
        r=q.large_body_redistribute
        a=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]])
        tri=np.array([[0,1,2],[1,3,2]])
        active=np.array([True,False,True,False])
        proposed=a+np.array([.2,.1,.5])
        x=r.project(proposed,a,r.projection_specs(a,tri,active))
        np.testing.assert_array_equal(x[~active],a[~active])
        np.testing.assert_allclose(x[active,2],0.,atol=1e-12)
        np.testing.assert_allclose(x[0],[.2,.1,0.],atol=1e-12)
        self.assertGreater(np.linalg.norm(x[0]-a[0]),.1)
    def test_redistribute_analytic_triangle_gradient(self):
        r=q.large_body_redistribute
        x=np.array([[[0.,0.,0.],[.7,.1,0.],[.1,.9,.1]]])
        val,g=r.log_grad(x)
        b=np.random.default_rng(4).normal(size=x.shape)*.1
        plus,_=r.log_grad(x+b*1e-6)
        np.testing.assert_allclose((plus-val)/1e-6,np.sum(g*b[...,None],axis=(1,2)),atol=1e-6)
    def test_redistribute_inverse_rotation_gradient(self):
        r=q.large_body_redistribute
        g=np.array([[[[1.],[0.],[0.]]]])
        axis=np.array([0.,0.,1.])
        np.testing.assert_allclose(r.rotate_back(g,axis,np.array([[np.pi/2]]))[0,0,:,0],[0.,-1.,0.],atol=1e-12)
    def test_clearance_pose_is_rigid_on_full_support_and_never_moves_body(self):
        a=np.array([[.2,0,1.3],[.3,0,1.1],[.4,.05,.9],[.4,-.05,.9],[.1,0,.7],[.2,.1,1.0]])
        plan=dict(arms=[(a[0],a[1],a[2],np.array([0.,1.,1.,1.,0.,0.]))],plane=0.,h=1.5)
        out=q.large_body_field.arm_clearance_pose(a,a,plan,np.zeros(len(a)),[],8.)
        np.testing.assert_array_equal(out[[0,4,5]],a[[0,4,5]])
        self.assertGreater(out[2,0],a[2,0])
        np.testing.assert_allclose(np.linalg.norm(out[1:4,None]-out[None,1:4],axis=2),np.linalg.norm(a[1:4,None]-a[None,1:4],axis=2),atol=1e-12)
        np.testing.assert_array_equal(q.large_body_field.arm_clearance_pose(a,a,plan,np.zeros(len(a)),[],0.),a)
        with self.assertRaises(ValueError):q.large_body_field.arm_clearance_pose(a,a,plan,np.zeros(len(a)),[],17.)
if __name__=='__main__':unittest.main()
