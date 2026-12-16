import ast
import itertools
import math
import pathlib
import runpy
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / 'scripts'

class TestScripts(unittest.TestCase):
    def test_syntax(self):
        for p in SCRIPTS.rglob('*.py'):
            with self.subTest(script=p.name):
                compile(p.read_text(encoding='utf-8'), str(p), 'exec')

    def check_parts(self, parts):
        self.assertTrue(parts)
        for part in parts:
            vertices, faces = part['v'], part['f']
            self.assertTrue(vertices and faces)
            self.assertTrue(all(len(v)==3 and all(math.isfinite(x) for x in v) for v in vertices))
            for face in faces:
                self.assertGreaterEqual(len(face), 3)
                self.assertEqual(len(face),len(set(face)))
                self.assertTrue(all(0 <= i < len(vertices) for i in face))

    def test_boot_v2(self):
        m = runpy.run_path(str(SCRIPTS / 'footwear' / 'ReferenceBoot_v2_Generate.py'))
        for detail, lace_rows, laces, eyelets, seams, panels in itertools.product(range(3), (2, 5, 8), *([[False, True]]*4)):
            with self.subTest(detail=detail, lace_rows=lace_rows, laces=laces, eyelets=eyelets, seams=seams, panels=panels):
                self.check_parts(m['generate'](detail, lace_rows, laces, eyelets, seams, panels))

    def test_boot_fit_and_bar_laces(self):
        m=runpy.run_path(str(SCRIPTS/'footwear'/'ReferenceBoot_v2_Generate.py'))
        normal=m['generate'](lace_rows=5)
        fit=m['generate'](lace_rows=5,toe_width=1.3,cuff_width=1.4,sole_height=1.5)
        self.assertEqual([p['f'] for p in normal],[p['f'] for p in fit])
        self.assertGreater(max(v[2] for p in fit for v in p['v']),max(v[2] for p in normal for v in p['v']))
        bars=m['generate'](lace_rows=5,lace_style='BAR')
        self.assertEqual(sum(p['mat']=='끈' for p in bars),5)
        self.assertEqual(sum(p['mat']=='끈' for p in normal),9)
        self.check_parts(fit)
        self.check_parts(bars)
        for params in ({'toe_width':0},{'lace_style':'bad'},{'sole_height':2}):
            with self.assertRaises(ValueError):m['generate'](**params)

    def test_refined_surface(self):
        m=runpy.run_path(str(SCRIPTS/'footwear'/'ReferenceBoot_v2_Generate.py'))
        for detail,steps in enumerate((1,2,3)):
            rings,upper=m['make_upper'](detail)
            self.assertEqual(len(rings),5*steps+1)
            surface=m['Surface'](rings)
            for i in range(5):
                self.assertEqual(surface.p(0,i),rings[i*steps][0])
            self.assertTrue(all(len(f)==4 for f in upper['f']))
            parts=m['generate'](detail,eyelets=True,lace_style='BAR')
            self.check_parts(parts)
            self.assertEqual(sum(p['mat']=='아일렛' for p in parts),10)

    def test_sole_and_lace_geometry(self):
        m=runpy.run_path(str(SCRIPTS/'footwear'/'ReferenceBoot_v2_Generate.py'))
        from collections import Counter
        for detail in range(3):
            parts=m['generate'](detail,eyelets=True)
            sole=parts[1]
            edges=Counter(tuple(sorted((a,b))) for face in sole['f'] for a,b in zip(face,face[1:]+face[:1]))
            self.assertEqual(set(edges.values()),{2})
            rings=[p for p in parts if p['mat']=='아일렛']
            self.assertEqual(len(rings),10)
            self.assertTrue(all(len(p['v'])==4*[6,8,10][detail] for p in rings))
            self.assertGreater(max(abs(v[0]) for v in sole['v']),max(abs(v[0]) for v in parts[0]['v']))
    def test_refined_boot_silhouette_and_attachment(self):
        m=runpy.run_path(str(SCRIPTS/'footwear'/'ReferenceBoot_v2_Generate.py'))
        # Quality gates for the new last, not an aesthetic score.
        for detail in range(3):
            parts=m['generate'](detail,eyelets=True)
            upper,sole=parts[:2]
            span=lambda p,a:max(v[a] for v in p['v'])-min(v[a] for v in p['v'])
            self.assertLess(span(sole,0)/span(sole,1),.40)
            self.assertLess(span(sole,2),.030)
            self.assertGreater(max(v[2] for v in upper['v']),.17)
            self.assertAlmostEqual(min(v[2] for v in sole['v']),0.)
            for p in parts:
                for face in p['f']:
                    a,b,c=(p['v'][j] for j in face[:3])
                    self.assertGreater(m['norm'](m['cross'](m['sub'](b,a),m['sub'](c,a))),1e-12,p['name'])
            self.assertGreater(sum(p['name']=='측면 가죽 절개' for p in parts),0)
        # Both plain and detailed scripts use the same refined upper/sole.
        plain=SCRIPTS/'footwear'/'ReferenceBoot_Plain_Generate.py'
        env={}
        exec(plain.read_text(encoding='utf-8').split('import bpy',1)[0],env)
        for detail in range(3):
            self.assertEqual(env['make_upper'](detail),m['make_upper'](detail))
            self.assertEqual(env['sole'](detail),m['sole'](detail))

    def test_boot_uv_atlas(self):
        m=runpy.run_path(str(SCRIPTS/'footwear'/'ReferenceBoot_v2_Generate.py'))
        for detail,eyelets,panels in itertools.product(range(3),(False,True),(False,True)):
            parts=m['generate'](detail=detail,eyelets=eyelets,panels=panels)
            charts=m['atlas_uv'](parts)
            self.assertEqual(len(charts),len(parts))
            bounds=[]
            for p,chart in zip(parts,charts):
                self.assertEqual(len(chart),len(p['f']))
                pts=[uv for face in chart for uv in face]
                bounds.append((min(u for u,v in pts),min(v for u,v in pts),max(u for u,v in pts),max(v for u,v in pts)))
                for face,coords in zip(p['f'],chart):
                    self.assertEqual(len(face),len(coords))
                    self.assertTrue(all(0<=u<=1 and 0<=v<=1 for u,v in coords))
                    area=abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(coords,coords[1:]+coords[:1])))
                    self.assertGreater(area,1e-12,p['name'])
            for a,b in itertools.combinations(bounds,2):
                self.assertTrue(a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1])

    def test_surface_sample(self):
        m = runpy.run_path(str(SCRIPTS / 'footwear' / 'ReferenceBoot_v2_Generate.py'))
        for detail in range(3):
            rings, _ = m['make_upper'](detail)
            surface = m['Surface'](rings)
            for u, v in ((0, 0), (2.5, 2), (-1.2, 4.8)):
                point, normal = surface.sample(u, v, .0031)
                self.assertEqual(point, surface.at(u, v, .0031))
                self.assertEqual(normal, surface.normal(u, v))
                self.assertEqual(surface.at(u, v), surface.p(u, v))

    def test_invalid_boot_parameters(self):
        m = runpy.run_path(str(SCRIPTS / 'footwear' / 'ReferenceBoot_v2_Generate.py'))
        for detail in (-1, 3):
            with self.assertRaises(ValueError):
                m['generate'](detail=detail)
        for rows in (0, 1, 9, 2.5):
            with self.assertRaises(ValueError):
                m['generate'](lace_rows=rows)
        self.check_parts(m['generate'](lace_rows=1, laces=False))

    def test_plain_boot(self):
        p = SCRIPTS / 'footwear' / 'ReferenceBoot_Plain_Generate.py'
        tree = ast.parse(p.read_text(encoding='utf-8'))
        body=[]
        for node in tree.body:
            if isinstance(node, ast.Import) and any(a.name=='bpy' for a in node.names):
                break
            body.append(node)
        env={}
        exec(compile(ast.Module(body=body,type_ignores=[]), str(p), 'exec'), env)
        for detail in range(3):
            with self.subTest(detail=detail):
                self.check_parts([env['make_upper'](detail)[1]] + env['sole'](detail))

if __name__ == '__main__':
    unittest.main()
