import importlib,sys,types,pathlib,unittest,numpy as np
root=pathlib.Path(__file__).resolve().parents[1]
pkg=types.ModuleType('ck_body042_test');pkg.__path__=[str(root)];sys.modules[pkg.__name__]=pkg
bc=importlib.import_module(pkg.__name__+'.body_chain')
ae=importlib.import_module(pkg.__name__+'.adaptive_engine')
ss=importlib.import_module(pkg.__name__+'.surface_smooth')
ma=importlib.import_module(pkg.__name__+'.mesh_audit')

def fixture():
    points=[];edges=[];faces=[]
    def tube(x,zs,r):
        start=len(points);n=12
        for z in zs:
            for t in np.linspace(0,2*np.pi,n,endpoint=False):
                points.append((x+r*np.cos(t),r*np.sin(t),z))
        for k in range(len(zs)-1):
            for i in range(n):
                a=start+k*n+i;b=start+k*n+(i+1)%n;c=b+n;d=a+n
                faces.append((a,b,c,d));edges.extend(((a,b),(b,c),(c,d),(d,a)))
    for side in (-1,1):
        tube(side*.065,np.linspace(.075,.49,15),.026)
        tube(side*.065,np.linspace(0,.075,5),.026)
        # Unrelated hanging island in the same height band.
        tube(side*.15,np.linspace(.26,.42,7),.013)
    tube(0,np.linspace(.48,.82,15),.08)
    tube(0,np.linspace(.82,1.,16),.07)
    a=np.array(points);g=[[] for _ in a]
    for i,j in set(tuple(sorted(e)) for e in edges):
        d=float(np.linalg.norm(a[i]-a[j]));g[i].append((j,d));g[j].append((i,d))
    return a,g

class BodyChainTests(unittest.TestCase):
    def test_detect_and_distal(self):
        a,g=fixture();p=bc.detect(a,0);self.assertIsNotNone(p)
        for s in (-1,1):
            m=bc.leg_component(a,g,p,s);self.assertIsNotNone(m)
            w=bc.weights(a,p,'KNEE',[s*.065,0,.26])*m
            foot=(s*a[:,0]>0)&(a[:,2]<.04)
            self.assertTrue(np.all(w[foot]==1))
            self.assertFalse(np.any(w[s*a[:,0]<0]))
            self.assertFalse(np.any(w[np.abs(a[:,0])>.12]))
    def test_neck(self):
        a,g=fixture();p=bc.detect(a,0);w=bc.weights(a,p,'NECK',[0,0,.81])
        np.testing.assert_array_equal(w[a[:,2]>.90],1.)
        self.assertFalse(w[a[:,2]<.7].any())
    def test_invalid_pose(self):
        a,g=fixture();p=bc.detect(a,0)
        self.assertIsNone(bc.weights(a,p,'KNEE',[.065,0,.65]))
        self.assertIsNone(bc.weights(a,p,'ANKLE',[0,0,.08]))
        self.assertIsNone(bc.detect(a[a[:,2]>.82],0))
    def test_scale(self):
        a,g=fixture();p=bc.detect(a,0);p2=bc.detect(a*7+np.array([3,2,8]),3)
        np.testing.assert_allclose(bc.weights(a,p,'KNEE',[.065,0,.26]),bc.weights(a*7+[3,2,8],p2,'KNEE',np.array([.065,0,.26])*7+[3,2,8]),atol=1e-12)
class Adaptive042Tests(unittest.TestCase):
    def test_transport_pivot(self):
        rest=np.eye(4);rest[:3,3]=[2,3,4];m=rest.copy()
        m[:3,:3]=np.diag([1.2,.9,1.1]);m[:3,3]+=[.1,.2,.3]
        off=np.array([.5,-.2,.4]);out=ae.transport_current(rest,m,off)
        t=out @ np.linalg.inv(rest)
        np.testing.assert_allclose(t[:3,:3]@(rest[:3,3]+off)+t[:3,3],m[:3,3]+off)
    def test_translation_exact(self):
        r=np.eye(4);m=r.copy();m[:3,3]=[1,2,3]
        np.testing.assert_array_equal(ae.transport_current(r,m,[1,-3,.2]),m)
    def test_residual_kind_and_hierarchy(self):
        c={'a':dict(rest=np.eye(4),kind='SURFACE'),'b':dict(rest=np.eye(4),kind='FREE',detail_key='b',detail_anchors=['a'])}
        p,s=ae.split_controls(c);self.assertEqual(set(s),{'b'})
        c['x']=dict(rest=np.eye(4),kind='SURFACE',parent='b')
        self.assertFalse(ae.split_controls(c)[1])
    def test_local_safety(self):
        a=np.array([(x,y,0.) for x in range(8) for y in range(8)]+[(20,0,0),(21,0,0),(20,1,0)],float)
        es=[];ts=[]
        for x in range(7):
            for y in range(7):
                i=x*8+y;j=i+1;k=i+8;l=k+1
                ts.extend([(i,j,k),(j,k,l)]);es.extend([(i,j),(i,k),(j,k),(j,l),(k,l)])
        ts.append((64,65,66));es.extend([(64,65),(65,66),(66,64)])
        es=sorted(set(tuple(sorted(e)) for e in es))
        ref=ae.distortion_reference(a,es,ts);graph=ss.prepare(a,es)
        raw=a+np.array([.1,0,0]);raw[27,0]+=3.
        old,f=ae.limit_distortion(a,raw,ref)
        new,f2,local=ae.repair_distortion(a,raw,ref,graph,np.zeros(len(a)),(),1e-6)
        self.assertEqual(ae.distortion_counts(new,ref),(0,0));self.assertTrue(local)
        self.assertLess(np.sum((new-raw)**2),np.sum((old-raw)**2))
        self.assertGreaterEqual(f2,f)
        safe=a+[.05,.02,0]
        np.testing.assert_array_equal(ae.repair_distortion(a,safe,ref,graph,np.zeros(len(a)),(),1e-6)[0],safe)
    def test_overlap_ignore_adjacent(self):
        t=np.array([[0,1,2],[2,3,4],[5,6,7],[8,9,10]])
        reps=ma.representatives(11,[np.array([0,8])])
        self.assertEqual(ma.nonadjacent_pairs([(0,1),(0,3),(0,2),(2,0),(0,0)],t,reps),{(0,2)})
if __name__=='__main__':unittest.main()
