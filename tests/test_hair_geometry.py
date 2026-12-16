import pathlib
import runpy
import unittest
from collections import Counter

M=runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1]/'scripts/hair_geometry/Stylized_Hair_Strip.py'))

class HairGeometry(unittest.TestCase):
    def test_chain(self):
        self.assertEqual(M['ordered_chain']([(2,3),(1,2)],3),[3,2,1])
        for edges in ([(0,1),(1,2),(1,3)],[(0,1),(1,2),(2,0)],[(0,1),(2,3)]):
            with self.assertRaises(ValueError): M['ordered_chain'](edges)

    def test_open_strip(self):
        path=[(0,0,0),(0,.1,0),(.03,.2,0)]
        for segments in (1,12,32):
            for across in (2,4,8):
                v,f,uv=M['generate'](path,segments,across)
                self.assertEqual(len(v),(segments+1)*(across+1))
                self.assertEqual(len(f),segments*across)
                self.assertEqual(v[across//2],path[0])
                self.assertEqual(v[-1-across//2],path[-1])
                self.assertTrue(all(len(x)==4 for x in f))
                self.assertEqual(len(uv),len(f))

    def test_closed_strip(self):
        v,f,_=M['generate']([(0,0,0),(0,.2,0)],thickness=.001)
        edges=Counter(tuple(sorted((a,b))) for face in f for a,b in zip(face,face[1:]+face[:1]))
        self.assertEqual(set(edges.values()),{2})
        oriented=Counter((a,b) for face in f for a,b in zip(face,face[1:]+face[:1]))
        self.assertTrue(all(oriented[b,a]==n for (a,b),n in oriented.items()))

    def test_smoothing_and_uv(self):
        points=[(0,0,0),(0,.1,0),(.04,.2,0)]
        v,f,uv=M['generate'](points,segments=16,across=6,thickness=.006)
        front=16*6
        self.assertEqual(v[3],points[0])
        self.assertEqual(v[118-3],points[-1])
        self.assertTrue(all(max(u for u,t in face)<.5 for face in uv[:front]))
        self.assertTrue(all(min(u for u,t in face)>.5 for face in uv[front:2*front]))
        for coords in uv:
            a,b,c=coords[:3]
            self.assertGreater(abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])),1e-10)
        v0,_,_=M['generate'](points,segments=16,across=6,smoothness=0)
        self.assertNotEqual(v[:119],v0)

    def test_adaptive_tip_and_twist(self):
        path=[(0,0,0),(0,.1,0),(.04,.2,0)]
        for thickness in (0,.006):
            v,f,uv=M['generate'](path,segments=16,across=8,adaptive=True,twist=25,thickness=thickness)
            full,_,_=M['generate'](path,segments=16,across=8,thickness=thickness)
            self.assertLess(len(v),len(full))
            self.assertIn(path[0],v);self.assertIn(path[-1],v)
            self.assertTrue(any(len(face)==3 for face in f))
            edges=Counter(tuple(sorted((a,b))) for face in f for a,b in zip(face,face[1:]+face[:1]))
            self.assertEqual(set(edges.values()),{2} if thickness else {1,2})
            for coords in uv:
                a,b,c=coords[:3]
                self.assertGreater(abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])),1e-10)
        self.assertEqual(M['generate'](path,segments=16,across=5,adaptive=True)[0],
                         M['generate'](path,segments=16,across=5)[0])

    def test_blade_profile_and_taper(self):
        path=[(0,0,0),(0,.2,0)]
        args=dict(segments=16,across=4)
        blade,f,uv=M['generate'](path,**args)
        rounded,rf,ruv=M['generate'](path,profile='ROUND',**args)
        self.assertEqual((f,uv),(rf,ruv))
        self.assertEqual(blade[2],path[0])
        self.assertEqual(blade[-3],path[-1])
        width=lambda row: M['length'](M['sub'](blade[5*row],blade[5*row+4]))
        self.assertAlmostEqual(width(0),.035)
        self.assertAlmostEqual(width(16),.001)
        self.assertLess(width(8),width(0)*.55)
        self.assertNotEqual(blade[1],rounded[1])
        with self.assertRaises(ValueError):
            M['generate'](path,profile='invalid')

    def test_invalid_reference_and_reversal(self):
        for normal in ((0,0,0),(0,1),(float('nan'),0,1)):
            with self.assertRaises(ValueError):
                M['generate']([(0,0,0),(0,1,0)],reference_normal=normal)
        with self.assertRaises(ValueError):
            M['generate']([(0,0,0),(0,1,0),(0,0,0)],segments=12,smoothness=0)

    def test_invalid(self):
        for kwargs in ({'segments':0},{'across':1},{'tip_width':0},{'roundness':2},{'thickness':.1}):
            with self.assertRaises(ValueError): M['generate']([(0,0,0),(0,1,0)],**kwargs)
        with self.assertRaises(ValueError): M['generate']([(0,0,0),(0,0,0)])
