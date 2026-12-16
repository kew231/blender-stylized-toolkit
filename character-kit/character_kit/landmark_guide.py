"""Offline schematic landmarks. No model data, external images, or network access."""
import math
import struct
import zlib
import tempfile
from pathlib import Path
import numpy as np

# Coordinates are in a 200x200 drawing, not model-space coordinates.
FACE = {
    'CHIN': (100, 178, '턱 끝의 중앙'),
    'JAW': (58, 157, '턱선이 옆으로 꺾이는 지점'),
    'CHEEK': (46, 111, '눈 바깥 아래의 광대 돌출부'),
    'FOREHEAD': (100, 48, '눈썹 위 이마 중앙'),
    'ORBIT': (68, 89, '눈 구멍 또는 눈 영역의 중심'),
    'EYE_IN': (86, 90, '코에 가까운 눈 안쪽 모서리'),
    'EYE_OUT': (49, 89, '귀에 가까운 눈 바깥 모서리'),
    'EYE_UP': (68, 80, '윗눈꺼풀 가장자리 중앙'),
    'EYE_LOW': (68, 98, '아랫눈꺼풀 가장자리 중앙'),
    'BROW': (68, 69, '눈썹이 놓일 위치의 중심'),
    'NOSE_ROOT': (100, 85, '미간 바로 아래 콧대 시작'),
    'NOSE_BRIDGE': (100, 108, '콧대 중앙'),
    'NOSE': (100, 125, '앞으로 돌출된 코끝'),
    'NOSE_WING': (87, 128, '코끝 옆 콧볼'),
    'PHILTRUM': (100, 139, '코와 윗입술 사이 중앙'),
    'MOUTH_CENTER': (100, 151, '입술이 만나는 중앙'),
    'MOUTH': (79, 151, '입술이 만나는 좌우 끝'),
    'LIP_UP': (100, 145, '윗입술 중앙'),
    'LIP_LOW': (100, 158, '아랫입술 중앙'),
    'EAR': (32, 109, '귀가 연결되는 부위'),
}
BODY = {
    'HEAD': (100, 20, '머리 전체의 중심'),
    'NECK': (100, 39, '목 중앙'),
    'SHOULDER': (72, 48, '팔과 몸통이 연결되는 어깨'),
    'CHEST_VOLUME': (87, 61, '좌우 가슴 볼륨의 중심'),
    'STERNUM': (100, 61, '흉골 중앙'),
    'RIBCAGE': (100, 75, '흉곽 중심'),
    'WAIST': (100, 89, '허리 중앙'),
    'ABDOMEN': (100, 99, '복부 중앙'),
    'PELVIS_VOLUME': (100, 114, '골반 중심'),
    'HIP_SIDE': (78, 113, '골반 바깥쪽'),
    'GLUTE': (87, 117, '뒤쪽 둔부 볼륨의 중심'),
    'ELBOW': (58, 79, '팔이 접히는 팔꿈치 관절'),
    'WRIST': (45, 112, '손과 팔의 연결 관절'),
    'HAND': (42, 124, '손바닥 중심'),
    'THIGH_VOLUME': (88, 136, '허벅지 볼륨 중심'),
    'KNEE': (88, 155, '무릎 관절 중심'),
    'CALF_VOLUME': (88, 169, '종아리 볼륨 중심'),
    'ANKLE': (88, 183, '발과 다리 연결 관절'),
    'FOOT': (85, 191, '발 전체 중심'),
}
PAIRED = frozenset(('JAW','CHEEK','ORBIT','EYE_IN','EYE_OUT','EYE_UP','EYE_LOW','BROW','NOSE_WING','MOUTH','EAR','SHOULDER','CHEST_VOLUME','HIP_SIDE','GLUTE','ELBOW','WRIST','HAND','THIGH_VOLUME','KNEE','CALF_VOLUME','ANKLE','FOOT'))
REGIONS = frozenset(FACE) | frozenset(BODY)
_PREVIEWS = None
_TEMP = None
_FAILED = set()

def hint(region):
    return (FACE if region in FACE else BODY)[region][2]

def points(region):
    x,y,_ = (FACE if region in FACE else BODY)[region]
    return ((x,y),(200-x,y)) if region in PAIRED else ((x,y),)

def render(region, size=256):
    """Return uint8 RGB schematic with an active highlight, distinct per region."""
    if region not in REGIONS or not 128 <= size <= 512:
        raise ValueError('invalid guide region or size')
    v = (np.arange(size)+.5)*200/size
    xx,yy=np.meshgrid(v,v)
    im=np.zeros((size,size,3),dtype=float)+np.array([32,39,49])
    outline=(163,180,198); detail=(105,126,146); center=(68,87,108)
    def paint(dist, width, color):
        alpha=np.clip((width/2+.65-dist)*size/200,0,1)[...,None]
        im[:]=im*(1-alpha)+np.array(color)*alpha
    def line(a,b,width=1.4,color=outline):
        x,y=a;u,w=b;dx=u-x;dy=w-y
        t=np.clip(((xx-x)*dx+(yy-y)*dy)/max(dx*dx+dy*dy,1e-12),0,1)
        paint(np.hypot(xx-x-t*dx,yy-y-t*dy),width,color)
    def chain(coords,width=1.4,color=outline):
        for a,b in zip(coords,coords[1:]):line(a,b,width,color)
    def curve(a,b,c,width=1.4,color=outline):
        chain([((1-t)**2*a[0]+2*t*(1-t)*b[0]+t*t*c[0],(1-t)**2*a[1]+2*t*(1-t)*b[1]+t*t*c[1]) for t in np.linspace(0,1,17)],width,color)
    def circle(x,y,r,width=1.5,color=outline):
        paint(np.abs(np.hypot(xx-x,yy-y)-r),width,color)
    for y in range(12,190,12):line((100,y),(100,y+6),.7,center)
    if region in FACE:
        curve((36,101),(18,15),(100,15),1.8)
        curve((100,15),(182,15),(164,101),1.8)
        curve((36,101),(32,150),(100,178),1.8)
        curve((164,101),(168,150),(100,178),1.8)
        for sign in (1,-1):
            def p(x,y):return (100+sign*(x-100),y)
            curve(p(36,96),p(16,85),p(28,119),1.4)
            curve(p(28,119),p(34,128),p(40,121),1.4)
            curve(p(49,89),p(65,71),p(86,90),1.7)
            curve(p(49,89),p(68,108),p(86,90),1.4)
            circle(*p(68,89),8,1.0,detail)
            curve(p(48,72),p(66,62),p(85,70),2.0)
            curve(p(45,113),p(54,122),p(65,119),1.,detail)
        chain([(100,85),(96,108),(94,121)],1.1,detail)
        curve((88,128),(87,119),(96,123),1.2)
        curve((96,123),(100,130),(104,123),1.5)
        curve((104,123),(113,119),(112,128),1.2)
        curve((98,132),(96,139),(100,141),.9,detail)
        curve((79,151),(90,142),(100,145),1.5)
        curve((100,145),(110,142),(121,151),1.5)
        curve((79,151),(100,153),(121,151),1.7)
        curve((79,151),(100,166),(121,151),1.3)
        curve((87,168),(100,173),(113,168),.9,detail)
        chain([(72,164),(70,192)],1.3);chain([(128,164),(130,192)],1.3)
    else:
        curve((88,24),(83,4),(100,5),1.6)
        curve((100,5),(117,4),(112,24),1.6)
        curve((88,24),(90,35),(100,35),1.6)
        curve((112,24),(110,35),(100,35),1.6)
        for sign in (1,-1):
            def p(x,y):return (100+sign*(x-100),y)
            chain([p(93,34),p(92,40),p(72,46),p(65,55),p(52,78),p(42,110),p(35,121),p(39,131),p(46,129),p(49,116),p(62,83),p(76,61)],1.6)
            curve(p(76,61),p(82,76),p(83,89),1.5)
            curve(p(83,89),p(73,108),p(77,122),1.5)
            curve(p(77,122),p(79,145),p(81,157),1.5)
            chain([p(81,157),p(82,182),p(75,190),p(76,195),p(93,195),p(94,184),p(96,155),p(96,136),p(100,123)],1.5)
            if region=='GLUTE':
                curve(p(82,108),p(76,125),p(100,125),1.3,detail)
            else:
                curve(p(78,60),p(86,70),p(97,64),1.1,detail)
                curve(p(82,77),p(88,80),p(96,78),.9,detail)
            line(p(82,155),p(95,155),.9,detail)
        if region=='GLUTE':line((100,109),(100,124),1.4,detail)
        else:
            line((100,50),(100,78),1.1,detail)
            circle(100,99,1.2,1.2,detail)
    for i,(x,y) in enumerate(points(region)):
        # dark halo + amber primary dot, second dot outlines the mirrored site.
        r=4.5 if region in FACE else 4.0
        paint(np.maximum(np.hypot(xx-x,yy-y)-(r+2.2),0),1.2,(25,31,39))
        circle(x,y,r+4.2,1.4,(255,189,80))
        if i==0:
            paint(np.maximum(np.hypot(xx-x,yy-y)-r,0),.7,(255,189,80))
        else:
            circle(x,y,r,2.2,(255,189,80))
        for a,b in [((x-r-8,y),(x-r-5,y)),((x+r+5,y),(x+r+8,y)),((x,y-r-8),(x,y-r-5)),((x,y+r+5),(x,y+r+8))]:
            line(a,b,1.2,(255,220,155))
    return np.clip(im,0,255).astype(np.uint8)

def png_bytes(rgb):
    h,w,c=rgb.shape
    if c!=3:raise ValueError('RGB required')
    def chunk(tag,data):
        return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
    data=b''.join(b'\x00'+row.tobytes() for row in rgb)
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(data,6))+chunk(b'IEND',b'')

def icon(region):
    """Lazy cached Blender UI icon. Failure must not block registration."""
    global _PREVIEWS,_TEMP
    if region not in REGIONS or region in _FAILED:return 0
    try:
        import bpy.utils.previews as previews
        if _PREVIEWS is None:_PREVIEWS=previews.new()
        if region not in _PREVIEWS:
            if _TEMP is None:_TEMP=tempfile.TemporaryDirectory(prefix='ck_landmark_')
            path=Path(_TEMP.name)/(region+'.png')
            path.write_bytes(png_bytes(render(region)))
            _PREVIEWS.load(region,str(path),'IMAGE')
        return _PREVIEWS[region].icon_id
    except Exception as exc:
        _FAILED.add(region)
        print('[Character Kit] Landmark guide:',region,str(exc))
        return 0

def close():
    global _PREVIEWS,_TEMP
    if _PREVIEWS is not None:
        try:
            import bpy.utils.previews as previews
            previews.remove(_PREVIEWS)
        finally:_PREVIEWS=None
    if _TEMP is not None:
        _TEMP.cleanup();_TEMP=None
    _FAILED.clear()
