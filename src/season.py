from functools import lru_cache
from math import pi, sin

import cv2 as cv
import numpy as np

from fx import bokeh, dots, rand, sparks, whip
from glcore import BACK, A, L, bell, clamp, film_layer, mat, out, proj, sm


# Salt is rendered as beveled, chipped three-dimensional crystals with ballistic bounces.
@lru_cache(maxsize=4)
def crystals(N):
    from itertools import product

    def face(vs):
        for j in range(1, len(vs) - 1):
            tris.extend([vs[0], vs[j], vs[j + 1]])

    tris = []
    eye = np.eye(3)
    signs = (-1, 1)
    for axis in range(3):
        a = eye[axis]
        b = eye[(axis + 1) % 3]
        c = eye[(axis + 2) % 3]
        for i in signs:
            corners = [i * a + j * b * 0.67 + k * c * 0.67 for j, k in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
            face(corners)
        for i, j in product(signs, signs):
            face(
                [i * a + j * b * 0.67 + c * k * 0.67 for k in signs]
                + [i * a * 0.67 + j * b + c * k * 0.67 for k in signs[::-1]]
            )
    for signs3 in product(signs, repeat=3):
        face([(eye[i] * 0.33 + 0.67) * signs3 for i in range(3)])
    v = np.array(tris, "f4")
    rng = np.random.default_rng(442)
    pts, idx = np.unique(v, axis=0, return_inverse=True)
    coords = pts[None, :, :] * (rng.uniform(0.75, 1.18, (N, len(pts), 3))).astype("f4")
    coords *= rng.uniform(0.69, 1.17, (N, 1, 3)).astype("f4")
    return coords[:, idx, :]


SV = """
in vec3 xyz;
in vec3 pt;
in float k;
out vec3 pos,local;
out float saltId;
void main(){gl_Position=project(xyz);pos=xyz;local=pt;saltId=k;}
"""
SF = """
in vec3 pos,local;
in float saltId;
out vec4 frag;
void main(){
 vec3 n=normalize(cross(dFdx(pos),dFdy(pos)));
 vec3 l=normalize(vec3(-.65,-.69,.53));
 vec3 eye=normalize(vec3(0,0,L)-pos);
 float fr=pow(1.-abs(dot(n,eye)),2.);
 float mo=noise(local.xy*13.+local.z*2.8+saltId*15.);
 float imp=.7+.21*sin(saltId*15.);
 float scatter=.57+.26*dot(n,l)+.32*fr+.24*mo;
 float flake=fbm(local.xy*6.+saltId+local.z*2.1);
 scatter+=.49*(flake-.5);
 float spec=pow(max(dot(reflect(-eye,n),l),0.),12.)*.73;
 vec3 co=mix(vec3(.95,.80,.62),vec3(.97,1.,1.05),sat(.21+.57*imp+.25*n.y));
 vec3 col=co*scatter+spec+vec3(.13,.09,.035)*max(0.,n.x-n.z);
 col+=.185*ss(.83,1.12,length(local));
 if(pos.z>1.08){
   n=faceforward(n,-eye,n);
   vec3 refr=refract(-eye,n,.651);
   float ice=fbm(local.xy*29.+.84*saltId+local.z*4.21);
   float m=abs(dot(n,eye));
   float clear=.25+.34*fbm(local.xy*3.+local.z);
   vec3 edge=vec3(.65,.704,.767)*(.52+.56*ss(-.13,.66,dot(n,l))+.21*ice);
   vec3 bck=mix(vec3(.24,.188,.15),vec3(.76,.51,.26),ss(-.3,.68,refr.y));
   col=mix(edge,bck,.26+clear*.28);
   col+=.1+.41*fr+.58*spec+.177*ice+.16*(mo-.4)+.35*ss(.72,.93,ice);
   col+=.13*ss(.68,.9,abs(local.y*local.x));
 }
 frag=vec4(col,1.);
}
"""


def draw_crystals(e, center, sizes, rotations, ids):
    N = len(center)
    if N == 0:
        return
    v = crystals(N)
    if N == 1:
        v = v / np.max(np.abs(v), axis=1, keepdims=True) * np.array([1.0, 1.0, 0.86])
    points = (v @ np.swapaxes(rotations, 1, 2)) * sizes[:, None, None] + center[:, None, :]
    idx = np.broadcast_to(ids[:, None, None], (N, v.shape[1], 1))
    e.live(
        "crystal",
        SV,
        SF,
        np.concatenate([points, v, idx], axis=2).astype("f4").reshape(-1, 7),
        "3f 3f 1f",
        ["xyz", "pt", "k"],
        depth=True,
    )


@lru_cache(maxsize=1)
def crustDepth():
    a = cv.imread("assets/crust_depth.png", -1).astype(np.float32) / 65535
    return cv.dilate(a, cv.getStructuringElement(cv.MORPH_ELLIPSE, (23, 23)))


def saltLoc(uv):
    depth = crustDepth()
    h, w = depth.shape
    z = (depth[(uv[:, 1] * h).astype(int), (uv[:, 0] * w).astype(int)].clip(0.48, 1) - 0.65) * 0.41
    return np.column_stack([((uv - 0.5) * [A, 1]) * (1.0 - z[:, None] / L), z])


def rotation(a, b, c):
    X, Y, Z = np.cos(a), np.cos(b), np.cos(c)
    i, j, k = np.sin(a), np.sin(b), np.sin(c)
    return np.asarray(
        [
            [Y * Z, i * j * Z - X * k, X * j * Z + i * k],
            [Y * k, i * j * k + X * Z, X * j * k - i * Z],
            [-j, i * Y, X * Y],
        ],
        "f4",
    ).transpose(2, 0, 1)


def stars(e, xx, yy, amp, warm=False):
    if not np.any(np.asarray(amp) > 0.001):
        return
    c = (1.37, 0.86, 0.36) if warm else (1.2, 1.27, 1.4)
    for x, y, r, g in [
        (0.003, -0.0003, 0.004, 1.5),
        (0.022, -0.003, 0.0007, 1.0),
        (0.0025, 0.015, 0.00078, 0.83),
    ]:
        dots(e, xx, yy, 0.0, x * amp, y * amp, r, 0.0001, c, amp * g)


def garnish(e, m, kind, blur=0.0, tint=(1.0, 1.0, 1.0), depth=True):
    rect = [(0.0, 0.0, 0.48, 1.0), (0.565, 0.005, 0.93, 0.48), (0.58, 0.49, 0.94, 0.99)][kind]
    size = ((0.975, 1.0), (1.54, 1.0), (1.46, 1.0))[kind]
    e.surface(
        "garnish",
        m,
        size,
        0.0,
        0.5,
        8,
        0.55,
        rect,
        tint,
        focus=0.0,
        blur=0.0,
        edge=blur,
        depth=depth,
        custom=["garnish", "hero_depth"],
    )


def saltground(e, f, obscure):
    a = sm(310, 360, f)
    j = (f - 310) / 70.0
    d = sm(349, 366, f)
    e.screen(BACK, col=(0.013, 0.012, 0.017))
    film_layer(e, "smoke", 147 + 0.48 * (f - 310), (-0.32, -0.23, 2.73, 1.62), 0.39, (0.78, 0.82, 0.95))
    bokeh(e, f, 71, 0.44, 273, y0=0.01)
    sparks(e, f, 55, 0.52, 47, y0=0.21, spd=0.43)
    s = 1.58 + 0.22 * j + 0.21 * (1 - sm(310, 324, f))
    # Camera rides just above the textured top face.
    M = mat(
        0.087 - 0.223 * j,
        0.419 * s - 0.069 - 0.077 * a,
        0.036 * j,
        s,
        rx=-0.034 + 0.062 * j,
        ry=-0.044 + 0.075 * j,
        rz=-0.09 + 0.116 * j,
    )
    e.surface(
        "crust",
        M,
        (A, 1.0),
        0.41,
        0.65,
        mode=3,
        detail=1.32,
        tint=(0.93, 0.869, 0.838),
        light=-0.56 + 1.17 * j,
        focus=0.53,
        blur=6.7,
        edge=0.1 + 0.87 * d + 3.05 * obscure,
    )
    N = 86
    v = rand(22, N)
    hit = 320 + v[0] * 41.5 + v[4] * 2.0
    hit[:5] = [324, 328, 338, 350, 356]
    age = f - hit
    uv = np.column_stack((0.236 + v[1] * 0.528, 0.098 + 0.14 * v[2]))
    uv[:5] = [[0.451, 0.152], [0.632, 0.182], [0.397, 0.161], [0.565, 0.135], [0.51, 0.14]]
    R = 0.0016 + 0.0064 * v[3] ** 2
    R[:5] = [0.0091, 0.0069, 0.008, 0.0078, 0.0068]
    duration = 9 + v[6] * 8.0
    arc = np.clip(age / duration, 0, 1)
    bounce1 = (0.028 + v[7] * 0.078) * arc * (1.0 - arc) * 4.0
    arc2 = np.clip((age - duration) / (duration * 0.47), 0, 1)
    bounce2 = 0.018 * arc2 * (1 - arc2) * 4.0
    dist = np.maximum(0, -age)
    above = bounce1 + bounce2 + dist * 0.0315 - 0.000293 * dist**2
    slide = (v[5] - 0.5) * np.minimum(age, 1.5 * duration) * 0.0023
    uv[:, 0] += slide
    uv[:, 1] += 0.0005 * np.minimum(np.maximum(age, 0), duration)
    ground = saltLoc(uv)
    yShift = above + 0.005
    center = ground.copy()
    center[:, 1] -= yShift
    center[:, 2] += 0.007 + 0.37 * R + above * 0.15
    loc = center @ M[:3, :3].T + M[:3, 3]
    ph = np.minimum(age, duration * 1.26)
    rot = rotation(v[3] * 5.0 + ph * (v[5] - 0.5) * 0.52, v[10] * 4 + ph * 0.16, v[8] * 7.0 - ph * 0.17)
    # For shots in which salt is still falling, inactive instances stay out of view.
    loc[age < -26, 1] = -3.0
    shade = np.clip(1.0 - np.abs(above) * 10.0, 0.0, 1.0)
    ground2 = ground @ M[:3, :3].T + M[:3, 3]
    gain = shade * 0.47
    if np.any(gain > 0.02):
        shadows(
            e, ground2[:, 0] + 0.005, ground2[:, 1] + 0.009, ground2[:, 2], R * s * 2.6, R * s * 1.28, gain
        )
    draw_crystals(e, loc, R * s, rot, np.arange(N, dtype="f4"))
    star = np.exp(-np.square((age - 1.65) / 1.36)) * np.array(
        [1.0, 0.65, 1.0, 0.89, 0.95] + [0.0] * (N - 5)
    )
    xy = loc[:, :2] * L / (L - loc[:, 2:])
    stars(e, xy[:, 0] + 0.002, xy[:, 1] - 0.004, star)
    film_layer(e, "smoke", 98 + 0.47 * (f - 310), (0.41, 0.01, 1.91, 1.15), 0.112, (1.0, 0.88, 0.73))


SHAD_V = """
in vec2 pos,st;
in float a;
out vec2 q;
out float amp;
void main(){
 gl_Position=vec4(2.*pos/WH,0.,1.);
 q=st;amp=a;
}"""
SHAD_F = """
in vec2 q;
in float amp;
out vec4 frag;
void main(){frag=vec4(.056,.029,.012,exp(-dot(q,q)*2.35)*amp);}
"""


def shadows(e, x, y, z, rx, ry, a):
    k = a > 0.008
    if not np.any(k):
        return
    factor = L / (L - z[k])
    center = np.column_stack((x[k], y[k])) * factor[:, None]
    corners = np.array([[-1, -1], [1, -1], [-1, 1], [-1, 1], [1, -1], [1, 1]], "f4") * 1.6
    v = np.broadcast_to(corners[None, :, :], (len(center), 6, 2))
    rad = np.column_stack((rx[k], ry[k])) * factor[:, None]
    xyz = center[:, None, :] + v * rad[:, None, :]
    strength = np.broadcast_to(a[k, None, None], (len(center), 6, 1))
    data = np.concatenate([xyz, v, strength], axis=2)
    e.live(
        "blob",
        SHAD_V,
        SHAD_F,
        data.reshape(-1, 5).astype("f4"),
        "2f 2f 1f",
        ["pos", "st", "a"],
        blend="alpha",
    )


from produce import ring

BLUR_PLANE = """
uniform vec2 spread;
uniform float grade;
void main(){
 vec3 c=vec3(0.);
 float cnt=0.;
 for(int i=-12;i<=12;i++){
   float x=float(i)/12.;
   vec3 z=texture(tex,uv+spread*x/WH).rgb;
   float v=.5+.5*cos(x*PI*.894);
   float w=v*(1.+.78*ss(.31,.81,luma(z)));
   c+=z*w;
   cnt+=w;
 }
 frag=vec4(grade*c/max(.01,cnt),1.);
}"""


def outfocus(e, r, grade=1):
    if r < 0.0004:
        return
    e.fx(BLUR_PLANE, spread=(r, 0.0), grade=grade)
    e.fx(BLUR_PLANE, spread=(0.0, r), grade=1.0)


def flake_shot(e, f):
    u = clamp((f - 690) / 24)
    # A salt grain tumbles along the near plane of the lens.
    z = 1.0 + 1.542 * u
    k = 1.0 - z / L
    x = -0.198 + 0.141 * u
    y = -0.576 + 0.306 * u + 0.092 * u * u
    a = 0.0127 + 0.00014 * sm(698, 714, f)
    rv = rotation(np.array([0.49 + 3.83 * u]), np.array([1.91 * u]), np.array([0.973 + 1.482 * u]))
    draw_crystals(e, np.array([[x * k, y * k, z]]), np.array([a]), rv, np.array([4.0]))
    stars(e, x - 0.54 * a / k, y - 0.41 * a / k, bell(f, 712.42, 1.99) * 1.23)


def onion_drop(e, f):
    t = f - 714
    u = clamp(t / 54)
    x = -0.057 + 0.218 * u - 0.107 * u * u
    y = -0.178 + 0.01071 * t + 0.000165 * t * t + 0.0000023 * max(0.0, t - 22) ** 3
    z = 0.91 + 1.039 * u + 0.313 * u * u
    k = 1.0 - z / L
    radius = 0.113 + 0.217 * out(u * 1.82) + 0.298 * u * u * u
    yaw = 0.396 - 0.76 * sm(717, 757, f)
    tilt = 0.21 + 0.74 * sin(0.121 * t + 0.21) + 0.018 * t
    roll = -0.441 + 1.29 * u
    M = mat(x * k, y * k, z, radius * k, rx=tilt, ry=yaw, rz=roll)
    # One uninterrupted lamella gives the match cut a clean silhouette.
    ring(e, M, 3, False, 0.974, True, 0.25)
    # Tiny droplets keep the angular velocity of the layer as they are cast off.
    v = rand(38, 46)
    age = t - 5 - v[0] * 19
    ang = v[1] * 2.0 * pi
    tr = 1.0 + np.maximum(age, 0.0) * (0.0054 + 0.025 * v[2])
    local = np.column_stack((tr * np.cos(ang), tr * np.sin(ang), 0.117 + v[4] * 0.12))
    a = local @ M[:3, :3].T + M[:3, 3]
    a[:, 1] += 0.000036 * k * np.maximum(age, 0.0) ** 2.0
    size = 0.00097 + v[5] ** 5 * 0.0042
    glow = np.clip(age / 6.0, 0, 1) * np.clip(1.0 - age / 32.0, 0.0, 1.0)
    dots(
        e, *a.T, 0.0, 0.00045, size * k, 0.00042 * k, (1.23, 1.01, 0.78), glow * (0.43 + 0.73 * v[7]), True
    )
    if f < 737:
        q = proj(M, (-0.714, -0.696, 0.121))
        stars(e, *q, 0.81 * bell(f, 717, 2.34) + 0.411 * bell(f, 730, 2.0))
    if f > 752:
        outfocus(e, 0.033 * sm(752, 770, f))


def seasoning(e, f):
    rack = sm(686, 713, f)
    d = f - 624
    v = 310.0 + d * 0.544 - 0.254 * max(0.0, f - 711.0)
    e.frame = v
    saltground(e, v, rack)
    e.frame = f
    outfocus(e, 0.039 * rack + 0.016 * sm(712, 748, f), 1.0 - 0.362 * rack)
    if 690 <= f < 714:
        flake_shot(e, f)
    elif f >= 714:
        onion_drop(e, f)
    whip(
        e,
        0.06 * (1 - sm(624, 635, f)),
        0.023 * bell(f, 714, 1.79) + 0.071 * sm(759, 769, f),
        spin=0.026 * sm(759, 768, f),
        zoom=0.047 * bell(f, 714, 2.2) + 0.046 * sm(761, 768, f),
    )
