import sys,types,pathlib,importlib,unittest,numpy as np
root=pathlib.Path(__file__).resolve().parents[1]
pkg=types.ModuleType('ck_final_test');pkg.__path__=[str(root)];sys.modules[pkg.__name__]=pkg
s=importlib.import_module(pkg.__name__+'.final_solver');ae=importlib.import_module(pkg.__name__+'.adaptive_engine');ss=importlib.import_module(pkg.__name__+'.surface_smooth');ma=importlib.import_module(pkg.__name__+'.mesh_audit')

def edges(t):return np.array(sorted(set(tuple(sorted((a,b))) for i,j,k in t for a,b in ((i,j),(j,k),(k,i)))))
def tetra():
    a=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1.]])
    t=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
    return a,t
class FinalTests(unittest.TestCase):
    def test_thin_ear_distant_translation(self):
        a=np.array([[0.,0,0],[1,0,0],[.5,.0002,0],[4,0,0],[5,0,0],[4,1,0]])
        t=np.array([[0,1,2],[3,4,5]]);e=edges(t);ref=ae.distortion_reference(a,e,t)
        raw=a.copy();raw[:3]+=[0,.03,0];raw[2,1]+=.015;raw[3:]+=[.2,.1,0]
        graph=ss.prepare(a,e);old=ae.repair_distortion(a,raw,ref,graph,np.zeros(len(a)),(),1e-6)
        new,f,local=s.constrained_strain(a,raw,ref,graph,np.zeros(len(a)),(),ae.distortion_counts,old)
        self.assertEqual(ae.distortion_counts(new,ref),(0,0));self.assertTrue(local);self.assertEqual(f,1.)
        np.testing.assert_array_equal(new[3:],raw[3:]);self.assertLess(np.sum((new-raw)**2),np.sum((old[0]-raw)**2))
        print('thin fixture: old multiplier',old[1],'new',f,'target RMSE',np.sqrt(np.mean((new-raw)**2)))
    def test_stationary_protected_and_safe(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0],[3,0,0],[4,0,0],[3,1,0]])
        t=np.array([[0,1,2],[3,4,5]]);e=edges(t);ref=ae.distortion_reference(a,e,t);g=ss.prepare(a,e)
        raw=a.copy();raw[1,0]=5;raw[2]+=[0,.1,0];p=np.array([0,0,1,0,0,0])
        fallback=(a,0.,False);new,_,_=s.constrained_strain(a,raw,ref,g,p,(),ae.distortion_counts,fallback)
        np.testing.assert_array_equal(new[p==1],raw[p==1]);np.testing.assert_array_equal(new[[0,3,4,5]],a[[0,3,4,5]])
        safe=a+1;out=s.constrained_strain(a,safe,ref,g,p,(),ae.distortion_counts,(safe,1.,False));np.testing.assert_array_equal(out[0],safe)
    def test_seam_correction(self):
        a=np.zeros((4,3));raw=a+1;c=raw.copy();c[0]+=1;c[2]+=2
        result=s.share_correction(raw,c,np.array([True,True,True,False]),(np.array([[0,1],[2,3]]),))
        np.testing.assert_allclose(result[0],result[1]);np.testing.assert_array_equal(result[2:],raw[2:])
    def test_surface_frame_rotation_scale(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0]]);q=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        bind=(0,np.array([0,1,2]),None,None);frame=s.surface_rotation(a,a@q.T+2,bind);np.testing.assert_allclose(frame,q,atol=1e-12)
        r=np.eye(4);r[:3,3]=[.2,.3,.4];m=r.copy();m[:3,:3]=np.diag([2.,1,1]);m[:3,3]+=[.1,.2,.3];off=np.array([2.,1.,0.]);out=s.transport_frame(r,m,off,frame);tr=out @ np.linalg.inv(r)
        np.testing.assert_allclose(tr[:3,:3],np.diag([1.,2,1]),atol=1e-12);np.testing.assert_allclose(tr[:3,:3]@(r[:3,3]+off)+tr[:3,3],m[:3,3]+off)
        np.testing.assert_array_equal(s.transport_frame(r,r,off,q),r)
    def test_degenerate_frame(self):
        a=np.array([[0.,0,0],[1,0,0],[2,0,0]]);np.testing.assert_array_equal(s.surface_rotation(a,a+1,(0,np.arange(3),None,None)),np.eye(3))
    def test_closed_volume_and_open_skip(self):
        a,t=tetra();components=s.closed_components(a,t,np.arange(len(a)));self.assertEqual(len(components),1);self.assertAlmostEqual(abs(components[0][3]),1/6)
        self.assertFalse(s.closed_components(a,t[:-1],np.arange(len(a))))
        bad=t.copy();bad[0]=bad[0][::-1];self.assertFalse(s.closed_components(a,bad,np.arange(len(a))))
        raw=a.copy();raw[3,2]=.5
        out,errors=s.preserve_volume(a,raw,components,np.zeros(len(a)),());self.assertLess(errors[0],.002);np.testing.assert_array_equal(out[:3],a[:3]);self.assertGreater(out[3,2],.99)
        out,errors=s.preserve_volume(a,raw,components,np.ones(len(a)),());np.testing.assert_array_equal(out,raw);self.assertAlmostEqual(errors[0],.5)
    def test_seam_closed(self):
        a,t=tetra();coords=a[t.ravel()];tri=np.arange(12).reshape(-1,3);reps=t.ravel()
        components=s.closed_components(coords,tri,reps);self.assertEqual(len(components),1)
    def test_multi_shell(self):
        a,t=tetra();b=np.r_[a,a+4];tri=np.r_[t,t+4];comp=s.closed_components(b,tri,np.arange(len(b)));self.assertEqual(len(comp),2)
        raw=b.copy();raw[3,2]=.6;out,err=s.preserve_volume(b,raw,comp,np.zeros(len(b)),());self.assertLess(max(err),.002);np.testing.assert_array_equal(out[4:],b[4:])
    def test_collision_local_and_protection(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0],[.2,.2,1],[.3,.2,1],[.2,.3,1],[4,0,0],[5,0,0],[4,1,0]])
        t=np.array([[0,1,2],[3,4,5],[6,7,8]]);g=ss.prepare(a,edges(t));raw=a.copy();raw[3:6,2]=0;raw[6:]+=[1,0,0]
        # Analytic discrete fixture: parallel overlapping triangles at z=0.
        def query(x):return {(0,1)} if abs(x[3,2])<.05 else set()
        out,left,f=s.resolve_collisions(a,raw,t,query(raw),query,g,np.zeros(len(a)),());self.assertFalse(query(out));self.assertEqual(left,0);self.assertEqual(f,1.);np.testing.assert_array_equal(out[6:],raw[6:]);np.testing.assert_array_equal(out[:3],a[:3])
        out,left,_=s.resolve_collisions(a,raw,t,query(raw),query,g,np.ones(len(a)),());self.assertEqual(left,1);np.testing.assert_array_equal(out,raw)
    def test_partial_collision_repair_keeps_unrelated_and_reports_unresolved(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0],[.2,.2,1],[.3,.2,1],[.2,.3,1],[4,0,0],[5,0,0],[4,1,0],[4.2,.2,1],[4.3,.2,1],[4.2,.3,1],[8,0,0],[9,0,0],[8,1,0]])
        t=np.arange(len(a)).reshape(-1,3);g=ss.prepare(a,edges(t));raw=a.copy();raw[3:6,2]=0;raw[9:12,2]=0;raw[12:]+=1
        protect=np.zeros(len(a));protect[9:12]=1
        def query(x):
            return ({(0,1)} if x[3,2]<.05 else set())|({(2,3)} if x[9,2]<.05 else set())
        out,left,f=s.resolve_collisions(a,raw,t,query(raw),query,g,protect,())
        self.assertEqual(left,1);self.assertEqual(query(out),{(2,3)});self.assertEqual(f,1.)
        np.testing.assert_array_equal(out[9:],raw[9:])
    def test_protected_collision_skips_redundant_queries(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0],[.2,.2,1],[.3,.2,1],[.2,.3,1]])
        t=np.arange(6).reshape(-1,3);g=ss.prepare(a,edges(t));raw=a.copy();raw[3:6,2]=0
        def query(x):raise AssertionError('no movable vertex: no additional query needed')
        out,left,f=s.resolve_collisions(a,raw,t,{(0,1)},query,g,np.ones(6),())
        self.assertEqual(left,1);np.testing.assert_array_equal(out,raw)
    def test_singular_frame_safe_fallback(self):
        r=np.eye(4);r[0,0]=0;m=np.eye(4)
        np.testing.assert_array_equal(s.transport_frame(r,m,np.zeros(3),np.eye(3)),m)
        np.testing.assert_array_equal(s.surface_rotation(np.zeros((3,3)),np.zeros((3,3)),None),np.eye(3))
    def test_overlap_vector_filter(self):
        t=np.array([[0,1,2],[2,3,4],[5,6,7],[8,9,10]]);r=ma.representatives(11,[np.array([0,8])]);self.assertEqual(ma.nonadjacent_pairs([(0,1),(0,3),(0,2),(2,0),(0,0)],t,r),{(0,2)})
        with self.assertRaises(ValueError):ma.nonadjacent_pairs([(0,4)],t,r)
if __name__=='__main__':unittest.main()
