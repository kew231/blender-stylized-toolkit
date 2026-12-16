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

    def test_invalid(self):
        for kwargs in ({'segments':0},{'across':1},{'tip_width':0},{'roundness':2},{'thickness':.1}):
            with self.assertRaises(ValueError): M['generate']([(0,0,0),(0,1,0)],**kwargs)
        with self.assertRaises(ValueError): M['generate']([(0,0,0),(0,0,0)])
