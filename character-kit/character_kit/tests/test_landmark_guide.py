"""Validate every schematic and its correspondence to actual wizard steps."""
import importlib.util, pathlib, unittest, struct, zlib
import numpy as np
p=pathlib.Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name,p/(name+'.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
guide=load('landmark_guide');wizard=load('wizard')
class GuideTests(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(guide.REGIONS,set(wizard.SPECS))
        self.assertEqual(guide.PAIRED,{r[0] for r in wizard.steps('FULL') if r[3]})
    def test_all_render_unique(self):
        seen=set()
        for region in sorted(guide.REGIONS):
            img=guide.render(region,128);self.assertEqual(img.shape,(128,128,3))
            self.assertEqual(img.dtype,np.uint8)
            self.assertGreater(np.count_nonzero(img[:,:,0]>220),10,region)
            self.assertNotIn(img.tobytes(),seen,region);seen.add(img.tobytes())
            self.assertTrue(guide.hint(region))
    def test_points(self):
        for r in guide.REGIONS:
            pts=guide.points(r)
            self.assertEqual(len(pts),2 if r in guide.PAIRED else 1)
            if len(pts)==2:self.assertEqual(pts[0][0]+pts[1][0],200)
            else:self.assertEqual(pts[0][0],100)
    def test_png(self):
        p=guide.png_bytes(guide.render('CHIN',128));self.assertEqual(p[:8],b'\x89PNG\r\n\x1a\n')
        i=8;parts={}
        while i<len(p):
            n=struct.unpack('>I',p[i:i+4])[0];tag=p[i+4:i+8];data=p[i+8:i+8+n]
            self.assertEqual(zlib.crc32(tag+data)&0xffffffff,struct.unpack('>I',p[i+8+n:i+12+n])[0])
            parts[tag]=data;i+=12+n
        self.assertEqual(struct.unpack('>II',parts[b'IHDR'][:8]),(128,128))
        self.assertEqual(len(zlib.decompress(parts[b'IDAT'])),128*(1+128*3))
    def test_invalid(self):
        with self.assertRaises(ValueError):guide.render('UNKNOWN')
        with self.assertRaises(ValueError):guide.render('CHIN',0)
if __name__=='__main__':unittest.main()
