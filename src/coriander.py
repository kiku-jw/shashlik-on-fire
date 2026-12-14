"""Photo-registered curls and articulated coriander.

Each leaf has a stem attachment, a bend across the central vein, tip
flutter, a different pitch/rate, and a delayed, damped final touch.
"""

from math import cos, exp, sin

import cv2 as cv
import numpy as np

from geometry import about, batch, grid
from glcore import mat, sm


def spline(points):
    p = np.asarray(points, "f4")
    t = np.linspace(0.0, 1.0, 10, endpoint=False)[None, :, None]
    left, p0, p1, right = [np.roll(p, -j, axis=0)[:, None, :] for j in (-1, 0, 1, 2)]
    h = (
        2 * p0
        + (p1 - left) * t
        + (2 * left - 5 * p0 + 4 * p1 - right) * t * t
        + (-left + 3 * p0 - 3 * p1 + right) * t * t * t
    ) * 0.5
    return np.round((h.reshape(-1, 2) * 0.5 + [930.0, 188.0]) * 16).astype("i4")


def mattes(e):
    img = cv.imread("assets/hero.png")
    b, g, r = cv.split(img.astype("f4"))
    m = np.zeros(img.shape[:2], "uint8")
    # Follow the two actual cuts in the onion. The far arcs continue
    # behind the browned shoulder once the garnish comes to rest.
    outer = [
        (116, 388),
        (96, 359),
        (62, 299),
        (34, 235),
        (29, 204),
        (36, 165),
        (54, 134),
        (83, 102),
        (116, 82),
        (148, 70),
        (182, 66),
        (229, 52),
        (281, 48),
        (345, 54),
        (414, 71),
        (475, 97),
        (536, 132),
        (583, 173),
        (616, 217),
        (634, 261),
        (635, 299),
        (621, 335),
        (593, 372),
        (553, 402),
        (546, 421),
        (520, 452),
        (491, 471),
        (478, 480),
        (447, 471),
        (471, 451),
        (441, 455),
        (435, 430),
        (435, 412),
        (466, 406),
        (513, 391),
        (537, 381),
        (541, 345),
        (536, 303),
        (510, 249),
        (483, 212),
        (448, 180),
        (399, 145),
        (386, 135),
        (366, 136),
        (327, 123),
        (280, 108),
        (226, 102),
        (203, 103),
        (165, 125),
        (135, 163),
        (114, 209),
        (110, 251),
        (116, 289),
        (131, 318),
        (152, 340),
        (179, 361),
        (182, 369),
        (149, 383),
    ]
    inner = [
        (452, 137),
        (485, 154),
        (509, 170),
        (542, 197),
        (573, 235),
        (596, 274),
        (602, 304),
        (593, 333),
        (577, 351),
        (575, 319),
        (565, 278),
        (547, 240),
        (522, 203),
        (488, 167),
    ]
    strip = [
        (292, 401),
        (328, 409),
        (396, 439),
        (491, 488),
        (575, 531),
        (682, 583),
        (740, 606),
        (779, 624),
        (790, 622),
        (786, 642),
        (781, 651),
        (756, 647),
        (698, 624),
        (600, 580),
        (462, 512),
        (350, 455),
        (297, 424),
    ]
    cv.fillPoly(m, [spline(outer)], 255, lineType=cv.LINE_AA, shift=4)
    cv.fillPoly(m, [spline(inner)], 0, lineType=cv.LINE_AA, shift=4)
    # Interior gaps are part of the curled geometry, kept in the depth pass.
    pink = (b - g > -19.0) & (b - r * 0.43 > 0.0) & (r > 63.0)
    white = (b > 143.0) & (g > 132.0) & (r > 152.0)
    pigment = cv.morphologyEx(
        ((pink | white) * 255).astype("uint8"), cv.MORPH_CLOSE, np.ones((3, 3), "uint8")
    )
    m = cv.min(m, pigment)
    tongue = np.zeros_like(m)
    cv.fillPoly(tongue, [spline(strip)], 255, lineType=cv.LINE_AA, shift=4)
    tongue = cv.min(tongue, cv.dilate(pigment, np.ones((3, 3), "uint8")))
    prem = np.zeros_like(m)
    cv.fillPoly(
        prem,
        [
            np.array(
                [
                    [416, 681],
                    [441, 688],
                    [469, 692],
                    [509, 692],
                    [551, 686],
                    [590, 677],
                    [614, 669],
                    [615, 686],
                    [593, 693],
                    [556, 703],
                    [508, 709],
                    [477, 708],
                    [440, 703],
                    [412, 697],
                ],
                "i4",
            )
        ],
        255,
        lineType=cv.LINE_AA,
    )
    prem = cv.min(prem, pigment)
    blend = ((g > 0.858 * r) & (g > b * 1.296) & (g > 30.0) & (r > 9.0) & (r < 189.0)).astype("uint8")
    herbs = np.zeros_like(m)
    for x, y, x2, y2 in [(256, 614, 430, 746), (562, 250, 817, 386), (1031, 661, 1244, 782)]:
        z = blend[y:y2, x:x2]
        n, l, stats, _ = cv.connectedComponentsWithStats(z)
        ok = stats[:, 4] > 205
        ok[0] = False
        herbs[y:y2, x:x2] = cv.morphologyEx(
            (ok[l] * 255).astype("uint8"),
            cv.MORPH_CLOSE,
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)),
        )
    # registration is at texel centres

    e.raw["accents"] = e.image(np.stack([m, herbs, prem, tongue], axis=2))


PETALV = """
in vec2 coord;
uniform mat4 cam,placement;
uniform vec4 box;
uniform vec3 lift;
uniform float phase,air;
uniform int kind,underside;
out vec2 st;
out vec3 viewP,worldP;
out float tilt;
uniform vec2 aperture;
uniform float focus;
void main(){
 vec2 px=mix(box.xy,box.zw,coord);
 st=px/vec2(1672.,941.);
 vec2 param=coord;
 if(underside>0){
   // Continue the occluded lower edge behind the meat. As the ring
   // comes down the near shoulder hides most of the bottom edge.
   float k=coord.x; float h=1.-k;
   vec2 a=vec2(993.,369.);
   vec2 b=vec2(1020.,412.);
   vec2 c=vec2(1094.,418.);
   vec2 d=vec2(1160.,401.);
   if(underside==2){
     a=vec2(1008.,368.); b=vec2(1055.,406.);
     c=vec2(1117.,449.); d=vec2(1166.,421.);
   }
   vec2 slope=normalize(h*h*(b-a)+2.*k*h*(c-b)+k*k*(d-c));
   vec2 ribbon=h*h*h*a+3.*h*h*k*b+3.*k*k*h*c+k*k*k*d;
   px=ribbon+vec2(-slope.y,slope.x)*(coord.y-.5)*(underside==2?13.:20.);
   param=(px-box.xy)/(box.zw-box.xy);
   // Map the colouring along the photographed cut on the same onion.
   float tx=1188.-26.*k;
   float ty=391.41-.271*(tx-1162.)-.0048*(tx-1162.)*(tx-1162.);
   st=vec2(tx,ty+.87+coord.y*(18.48+1.46*k))/vec2(1672.,941.);
 }
 vec2 q=param-.5;
 float z0;
 if(kind==0)px+=vec2(-5.,12.);
 if(kind==1)px+=vec2(-5.,3.);
 if(kind==0){
   // One edge of the loop has fallen markedly ahead of the other.
   z0=-.041+.097*param.y+.014*param.x-.012*cos(q.x*7.1);
   z0-=.093*ss(.608,.835,param.y)+.014*ss(.72,.87,param.y)*gaus((param.x-.494)*4.1);
   if(underside==1)z0-=.004;
   if(underside==2)z0-=.008;
 }else if(kind==1){
   z0=.039+.052*coord.y+.006*sin(q.x*6.2);
 }else if(kind==2){
   z0=-.027+.065*coord.y-.003*coord.x+.014*sin(q.x*6.1);
 }else{
   z0=.128+.106*coord.y+.017*cos(q.x*4.3)+.006*sin(q.x*11.+q.y*7.);
 }
 vec3 p=vec3((px/vec2(1672.,941.)-.5)*WH*(1.-z0/L),z0);
 if(kind<2){
   // A damped flex propagates from the lower edge to the free arc.
   float s=sin(phase+q.x*4.377+q.y*2.4);
   p.y+=air*(.015*s-.008*q.x*q.x);
   p.z+=air*.032*cos(phase*.813+q.x*2.9+q.y*3.1);
   p.x+=air*.0053*cos(phase*1.183+q.y*5.);
   tilt=s;
 }else{
   float v=cos(phase+q.y*4.27+q.x*1.723);
   float flip=(kind==4?1.:-1.);
   float axial=abs(q.y+.253*flip*q.x);
   float tip=ss(-.21,.51,q.x*flip);
   p.y+=air*(v*.039*axial+.023*tip);
   p.z+=air*(.039*v*tip+.066*axial*axial*sin(phase*.82+q.x*3.11));
   p.x+=air*.011*sin(phase+.7*q.x+q.y*5.112)*axial;
   tilt=v;
 }
 worldP=(placement*vec4(p,1.)).xyz+lift;
 viewP=(cam*vec4(worldP,1.)).xyz;
 gl_Position=project(viewP);
 gl_Position.xy+=aperture*(viewP.z-focus)*gl_Position.w/WH;
}
"""
PETALF = """
in vec2 st;
in vec3 viewP,worldP;
in float tilt;
uniform sampler2D tex,tex1;
uniform int kind,underside;
uniform float air,beam;
out vec4 frag;
void main(){
 vec4 matte=textureLod(tex1,st,.0);
 float a=kind<2?(kind==0?matte.r:matte.a):matte.g;
 if(a<.49 && underside==0)discard;
 vec3 c=texture(tex,st).rgb;
 if(underside>0){
    if(c.b-c.g<-.063||c.b<.399*c.r)c=textureLod(tex,st+vec2(0.,.0032),.4).rgb;
    if(c.b-c.g<-.061||c.b<.394*c.r)c=vec3(.84,.542,.611);
    c=mix(c,vec3(.718,.293,.457),.089);
    c*=underside==2?.978:1.019;
 }
 // Backlight through the cut side of the onion and the underside of the leaves.
 float shine=gaus((viewP.x-beam-viewP.y*.42)*2.72);
 c*=.943+.054*shine+air*.062*tilt;
 if(kind<2){
    c=mix(vec3(luma(c)),c,.834)*(.96-.15*ss(.29,.56,st.y));
    c+=vec3(.105,.072,.041)*shine*ss(.38,.83,luma(c));
 }else{
    c=mix(vec3(luma(c)),c,.874)*vec3(.99,1.014,.919);
    c+=air*vec3(.032,.053,.013)*ss(-.27,.61,tilt);
 }
 frag=vec4(c,viewP.z);
}
"""
# type, screen bounds, pivot, first contact, horizontal and deep throw,
# pitch, yaw, roll, gravity, phase
FLIGHT = [
    (
        0,
        (939, 201, 1258, 440),
        (0.25, -0.15, 0.009),
        1081.64,
        0.0021,
        0.0045,
        -0.48,
        0.29,
        -0.39,
        0.00025,
        2.11,
    ),
    (
        1,
        (1066, 383, 1336, 523),
        (0.305, 0.021, 0.087),
        1070.75,
        -0.0038,
        0.0061,
        0.351,
        -0.224,
        0.462,
        0.00031,
        0.89,
    ),
    (
        2,
        (558, 248, 814, 386),
        (-0.16, -0.148, 0.026),
        1091.18,
        -0.0043,
        0.0042,
        0.63,
        -0.59,
        -0.72,
        0.000205,
        3.84,
    ),
    (
        3,
        (257, 614, 432, 744),
        (-0.505, 0.207, 0.184),
        1066.23,
        0.0054,
        0.003,
        0.66,
        0.63,
        0.79,
        0.000268,
        0.77,
    ),
    (
        4,
        (1029, 660, 1246, 782),
        (0.296, 0.231, 0.176),
        1060.29,
        -0.0057,
        0.0018,
        -0.51,
        0.61,
        -0.76,
        0.000289,
        4.37,
    ),
]


def garnish(e, f, cam, beam, focus, aperture):
    for kind, box, pivot, contact, dx, dz, rx, ry, rz, grav, phase in FLIGHT:
        d = f - contact
        if d < -46:
            continue
        ahead = max(0.0, -d)
        t = max(0.0, d)
        leaf = kind >= 2
        decay = exp(-t * (0.117 if leaf else 0.166))
        enter = min(1.0, ahead * 0.0218)
        flick = 0.34 if leaf else 0.43
        # A light garnish decelerates in the air before the stem touches.
        high = (0.0283 if leaf else 0.0266) * ahead - grav * ahead * ahead
        high += max(0.0, (0.027 if leaf else 0.022) * sin(flick * t) * decay)
        pulse = sin(t * flick) * decay
        swing = (1.0 - sm(-36.0, 5.0, d)) * 0.82 + 0.18 * decay
        phase += flick * d * 0.57
        xc = -dx * ahead + 0.009 * pulse
        zc = dz * ahead + 0.0065 * pulse
        angle = enter * 1.45 + 0.148 * pulse
        flip = sin(phase * 0.814) * swing * (0.48 if leaf else 0.21)
        yaw = cos(phase * 0.762) * swing * (0.37 if leaf else 0.193)
        twist = sin(phase * 1.184) * swing * (0.283 if leaf else 0.107)
        deform = about(pivot, mat(rx=rx * angle + flip, ry=ry * angle + yaw, rz=rz * angle + twist))
        for under in range(3) if kind == 0 else range(1):
            batch(
                e,
                "felza",
                PETALV,
                PETALF,
                lambda: grid(123, 91),
                "2f",
                ["coord"],
                ["hero", "accents"],
                cam=cam,
                placement=deform,
                kind=kind,
                underside=under,
                box=box,
                lift=(xc, -high, zc),
                beam=beam,
                air=swing,
                phase=phase,
                focus=focus,
                aperture=aperture,
            )
