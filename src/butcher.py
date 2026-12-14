"""A textured solid slice, moving edge, elastic contact and strands, in set coordinates."""

from functools import lru_cache
from math import pi

import cv2 as cv
import numpy as np

from fx import rand, whip
from glcore import (
    A,
    L,
    bell,
    clamp,
    film_layer,
    grid_indices,
    mat,
    proj,
    silhouette,
    sm,
)
from kitchen import meshrender
from season import stars

CUTV = """
in vec3 pt;
in vec2 uv0;
in float kind;
uniform mat4 M;
uniform vec4 edge;
uniform vec4 hinge;
out vec2 st;
out vec3 world,local;
out float section;
out float bending;
float edgeAt(float x){
 float k=sat((x-edge.x)/1.345);
 return edge.y+edge.z*(x-.162)-.277*pow(1.-k,2.27)-.024*(1.-k);
}
void main(){
 st=uv0;
 section=kind;
 vec3 p=pt;
 float contact=ss(-.38,.38,edgeAt(p.x));
 float weight=ss(.355,-.438,p.y);
 float skew=.88+.12*cos(4.22*p.x+2.*p.y);
 float pressure=hinge.x*weight*skew;
 float angle=hinge.y;
 float flean=ss(.252,-.371,p.y);
 float bend=pressure*(.094+.027*sin(5.2*p.x+.68))*(.77+.23*ss(-.47,-.29,edgeAt(p.x)));
 float ex=.043*hinge.x*(1.-weight*.84);
 if(kind<.5){
    float cover=ss(.846,.601,abs(p.x))*ss(.42,.26,p.y)*ss(-.53,-.342,p.y);
    p.y+=bend*cover;
    p.x+=(ex*p.x+.021*pressure)*cover;
    p.z+=(.033*pressure-.011*hinge.z*flean)*cover;
 }else{
    float flex=sin(2.72*p.x+.45)*.075+.032*sin(12.2*p.x-.7);
    float delta=ss(.0,.58,angle);
    float offset=delta*(1.-ss(.81,1.45,angle));
    float roll=angle+offset*flex+.013*sin(11.03*p.x+f*.041)*weight*hinge.x;
    float bendAway=weight*weight*.051*hinge.x*(.79+.21*sin(5.*p.x));
    p.y+=bend*(1.06+.31*hinge.x);
    p.x+=p.x*ex+.019*pressure-.079*delta*weight;
    p.z+=bendAway+.024*pressure;
    p.yz=rot(-roll)*(p.yz-vec2(.348,.073))+vec2(.348,.073);
    p.x+=hinge.w*(-.147+.125*p.y);
    p.y+=hinge.w*(.511-.12*p.x);
    p.z+=.027*delta+.131*hinge.w;
 }
 bending=pressure;
 local=p;
 world=(M*vec4(p,1.)).xyz;
 gl_Position=project(world);
}"""
CUTF = """
uniform sampler2D tex,tex1,tex2;
uniform vec4 edge,hinge;
uniform vec3 look;
in vec2 st;
in vec3 world,local;
in float section,bending;
out vec4 frag;
void main(){
 vec3 n=normalize(cross(dFdx(world),dFdy(world)));
 vec3 V=normalize(vec3(0,0,L)-world);
 n=faceforward(n,-V,n);
 float d=abs(world.z-look.x)*look.y;
 float lod=clamp(d-.075+1.44*ss(.63,1.03,abs(world.x)),0.,5.35);
 vec3 c=textureLod(tex,st,lod).rgb;
 if(section>.5 && section<1.5){
   vec4 al=textureLod(tex1,st,lod);
   if(textureLod(tex1,st,0.).a<.51)discard;
   c=al.rgb/max(.50,al.a);
   c*=1.-.23*ss(.4,-.04,local.y)*hinge.y;
 }
 if(section>1.5){
   float l=ss(.0,.23,st.y)*ss(1.,.81,st.y);
   vec2 cr=vec2(.5+local.x*.479,.049+st.y*.067+.91*st.x*.11);
   vec3 charred=textureLod(tex2,vec2(st.x*1.14-.037,.323+st.y*.047+.063*st.x),lod*.72).rgb;
   vec3 wet=textureLod(tex,vec2(.16+st.x*.71,.371+st.y*.051+.09*st.x),lod+.11).rgb;
   c=mix(charred,wet,ss(.34,.92,st.y)*.773);
   c*=.57+.11*l+.154*noise(st*vec2(335.,36.));
 }
 float w=local.x-edge.x;
 float u=sat(w/1.345);
 float h=edge.y+edge.z*(local.x-.162)-.277*pow(1.-u,2.27)-.024*(1.-u);
 if(section<.5){
    float cut=gaus((local.y-h-.016)/.047)*ss(-.05,.094,w);
    float fall=ss(-.12,.14,w)*ss(-.01,.36,h-local.y)*ss(.68,.3,h-local.y);
    c*=1.-.48*cut-.26*fall;
    float deep=ss(1.14,.612,hinge.y)*ss(.08,.19,hinge.y);
    c*=1.-.32*deep*gaus((local.y+.201-hinge.y*.234)/.091);
    float border=ss(-.051,.27,local.y+.12)*ss(.621,.439,abs(local.x));
    float patch=fbm(st*vec2(16.,38.));
    float sweat=ss(.41,.79,patch)*(1.-.77*ss(.13,.44,abs(local.x)));
    c*=vec3(.975,.90,.872)+sweat*vec3(.08,.021,.014)*border;
    c+=vec3(.081,.051,.04)*sweat*ss(.2,.57,look.z);
 }else{
    c*=vec3(.928,.868,.817);
    c*=1.-.25*hinge.w;
 }
 float amt=ss(.17,.64,luma(c));
 float spec=pow(max(0.,dot(n,normalize(V+vec3(-.37+.63*look.z,-.71,.52)))),23.);
 float hot=gaus((local.x+.44-.81*look.z-.36*local.y)*5.2);
 float glass=spec*(.083+.19*amt)+hot*amt*.121;
 c+=c*glass+vec3(.43,.37,.31)*glass*amt;
 c+=hinge.x*.033*vec3(.61,.44,.22)*bending;
 frag=vec4(c,1.);
}
"""


def loadcurves(n):
    img = cv.imread("assets/crust.png")
    mask = silhouette(img) > 122
    h, w = mask.shape
    a = np.linspace(0.158, 0.815, n)
    b = np.clip((a * w).astype(int), 0, w - 1)
    valid = mask[:, b].any(axis=0)
    lower = h - 1.0 - np.argmax(mask[::-1, b], axis=0)
    upper = np.argmax(mask[:, b], axis=0).astype(float)
    fil = lambda v: np.interp(a, a[valid], v[valid]) / h
    smoothed = cv.GaussianBlur(fil(upper)[None, :], (9, 1), 1.67)[0]
    return a, smoothed, fil(lower)


def vertexcloud(arr, n, m):
    x = np.stack(np.broadcast_arrays(*arr), axis=-1).astype("f4")
    return x, grid_indices(n, m)


@lru_cache(maxsize=3)
def cut_mesh(which):
    n, m = (486, 293)
    if which == 0:
        # Overscan at the edges lets the camera rack laterally while keeping the board covered.
        u = np.linspace(-0.32, 1.32, n)[None, :]
        v = np.linspace(-0.25, 1.22, m)[:, None]
        dep = cv.imread("assets/slice_depth.png", -1).astype(np.float32) / 65535.0
        dep = cv.GaussianBlur(dep, (15, 15), 3.98)
        x, y = np.broadcast_arrays(u, v)
        a = cv.remap(
            dep,
            (x * dep.shape[1]).astype("f4"),
            (y * dep.shape[0]).astype("f4"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        z = (a - 0.732) * 0.242
        z = np.maximum(z, -0.119)
        return vertexcloud(((u - 0.5) * A * (1 - z / L), (v - 0.5) * (1 - z / L), z, u, v, 0.0), n, m)
    u, top, bottom = loadcurves(n)
    u = u[None, :]
    if which == 1:
        y = np.linspace(0.0, 1.0, m)[:, None]
        v = (1.0 - y) * top[None, :] + y * bottom[None, :]
        d = cv.imread("assets/crust_depth.png", -1).astype(np.float32) / 65535.0
        d = cv.GaussianBlur(d, (7, 7), 2.7)
        X, Y = np.broadcast_arrays(u, v)
        z = cv.remap(d, (X * d.shape[1]).astype("f4"), (Y * d.shape[0]).astype("f4"), cv.INTER_LINEAR)
        z = 0.145 + 0.084 * (np.maximum(0.44, z) - 0.54) + 0.012 * np.sin(X * 23.61) * np.sin(Y * 16.2)
        x = (u - 0.491) * A * 1.189 * (1.0 - z / L)
        y = ((v - 0.5) * 0.771 + 0.043) * (1.0 - z / L)
        return vertexcloud((x, y, z, u, v, 1.0), n, m)
    if which == 2:
        # Expose the torn top surface, rather than a zero-thickness layer.
        m = 35
        point = cut_mesh(1)[0][0]
        w = np.linspace(0.0, 1.0, m)[:, None]
        X, Y, Z = point[:, :3].T
        x = X[None, :] * (1.0 + 0.039 * w)
        y = Y[None, :] - 0.031 * w - 0.014 * np.sin(3.14 * w) + 0.004 * np.sin(215.0 * x) * w
        z = (1.0 - w) * Z[None, :] + 0.077 * w
        return vertexcloud((x, y, z, u, w, 2.0), n, m)


def foodpart(e, M, i, edge, hinge, look):
    meshrender(
        e,
        ("fillet", i),
        CUTV,
        CUTF,
        cut_mesh(i),
        ["3f 2f 1f", "pt", "uv0", "kind"],
        ["slice", "crust", "sear"],
        depth=True,
        M=M,
        edge=edge,
        hinge=hinge,
        look=look,
    )


BLADEV = """
in vec2 st;
uniform mat4 M;
uniform vec4 edge;
out vec3 world,obj;
out vec2 local;
void main(){
  float x=st.x*3.37;
  float k=sat(x/1.345);
  float h=edge.y+edge.z*(x+edge.x-.162)-.277*pow(1.-k,2.27)-.024*(1.-k);
  float width=.893-.277*pow(1.-k,2.27)+x*.027;
  width*=ss(0.,.21,x);
  float up=st.y*width;
  local=vec2(x,up);
  obj=vec3(x+edge.x,h-up,.061+up*.049+.012*ss(.0,.064,up)+.007*edge.w);
  world=(M*vec4(obj,1.)).xyz;
  gl_Position=project(world);
}"""
BLADEF = """
in vec3 world,obj;
in vec2 local;
uniform sampler2D tex,tex1,tex2;
uniform vec4 edge;
uniform vec3 look;
out vec4 frag;
void main(){
 float x=local.x,y=local.y;
 float h=ss(0.,.8,x);
 float hair=.043*(noise(local*vec2(3.,1224.))-.41)+.046*(noise(local*vec2(5.7,315.))-.33);
 float grad=ss(.0,.527,y);
 float a=x-1.56*y-1.24+.43*edge.w;
 float band=gaus((a-.01)/.368);
 float slip=gaus((a+.097)/.067);
 float reflectance=gaus((a-.58)/.116);
 vec3 environment=textureLod(tex,vec2(.5+obj.x*.43+.036*edge.w,.081+1.47*y),3.8+1.15*y).rgb;
 vec3 charcoal=textureLod(tex1,vec2(.461+.22*x,.26+.72*y),4.16).rgb;
 vec3 steel=mix(vec3(.256,.292,.319),vec3(.069,.081,.101),grad);
 steel+=vec3(.439,.503,.557)*(band+.12*slip)+.19*reflectance+hair;
 steel+=.11*charcoal+.11*environment;
 steel+=vec3(.176,.093,.066)*ss(.37,.014,y);
 steel+=.029*noise(local*vec2(78.,872.));
 float bevel=.028+.047*h;
 vec3 polish=vec3(.056,.077,.089)+.37*environment+vec3(.143,.073,.032)*ss(.279,.0,y);
 polish+=gaus((x-.64-2.4*y-.32*edge.w)*5.1)*vec3(.406,.422,.441);
 vec3 blade=mix(polish,steel,ss(bevel-.002,bevel+.001,y));
 blade+=vec3(.153,.145,.129)*gaus((y-bevel)/.003);
 float glint=.71+.663*gaus((x-.547-.469*edge.w)*5.);
 blade=mix(blade,vec3(1.05,1.,.922)*glint,ss(.009,.002,y));
 blade+=.224*gaus((y-.006)/.002)+.022*hair;
 blade+=vec3(.254,.088,.012)*gaus((x-.19)*4.)*ss(.24,.0,y);
 blade*=.82+.18*ss(.72,.14,abs(world.x));
 blade+=.111*textureLod(tex2,vec2(.4+.23*obj.x,.56+1.07*y),4.).rgb;
 frag=vec4(blade,1.);
}"""


@lru_cache(maxsize=1)
def knife_surface():
    n, m = 216, 38
    x = np.linspace(0.0, 1.0, n)[None, :]
    y = np.linspace(0.0, 1.0, m)[:, None]
    return vertexcloud((x, y), n, m)


def knife(e, M, edge, look):
    meshrender(
        e,
        "edge",
        BLADEV,
        BLADEF,
        knife_surface(),
        ["2f", "st"],
        ["crust", "char", "hero"],
        depth=True,
        M=M,
        edge=edge,
        look=look,
    )


def sliceMotion(f):
    approach = sm(768, 798, f)
    compress = sm(781, 820, f)
    release = sm(821, 857, f)
    draw = sm(794, 835, f)
    depart = sm(827, 855, f)
    open1 = sm(824, 885, f)
    close = sm(863, 945, f)
    push = sm(934, 962, f)
    cam = sm(780, 862, f)
    shiver = 0.007 * bell(f, 834, 1.54) - 0.004 * bell(f, 837, 1.8)
    origin = 0.194 - 0.278 * cam + 0.172 * close - 0.033 * push
    sy = 0.397 - 0.152 * approach - 0.239 * cam + 0.193 * close + 0.019 * push + shiver
    scale = 1.676 - 0.51 * cam + 0.086 * approach + 0.378 * close + 0.443 * push
    M = mat(
        origin,
        sy,
        0.0,
        scale,
        rx=-0.033 + 0.067 * cam - 0.038 * close,
        ry=0.098 - 0.187 * cam + 0.14 * close,
        rz=-0.087 + 0.121 * cam - 0.084 * close,
    )
    # Pull the curved blade along its edge as the pressure builds.
    tip = -1.232 + 0.17 * approach - 0.442 * draw + 2.57 * depart
    height = -0.523 + 0.148 * approach + 0.134 * sm(785, 818, f) + 0.651 * sm(798, 835, f) - 0.057 * depart
    slope = -0.203 + 0.19 * draw + 0.145 * depart
    edge = (tip, height, slope, approach * 0.34 + draw * 0.57 + 0.15 * depart)
    press = compress * (1.0 - release) - 0.107 * bell(f, 869, 5.69)
    spin = 0.135 * sm(807, 840, f) + 0.391 * sm(834, 854, f) + 0.987 * sm(841, 914, f)
    hinge = (press, spin, open1, sm(857, 912, f))
    focus = 0.149 + 0.145 * approach - 0.309 * sm(840, 877, f)
    look = (focus, 4.89 - 1.85 * cam + 1.24 * close, -0.454 + 0.72 * approach + 0.131 * cam + 0.47 * close)
    return M, edge, hinge, look


def carving(e, f):
    M, edge, hinge, look = sliceMotion(f)
    foodpart(e, M, 0, edge, hinge, look)
    if f < 856:
        knife(e, M, edge, look)
    if f < 908:
        e.target("c")
        foodpart(e, M, 2, edge, hinge, look)
        foodpart(e, M, 1, edge, hinge, look)
        e.target("a", False)
    if 850.0 < f < 897.0:
        fibres(e, f, M, edge, hinge)
    if f > 858.0:
        sweat(e, f, M)
    if f < 908:
        e.fx(NEAR_CUT, ["c"], radius=0.00067 + 0.0021 * bell(f, 776, 17) + 0.019 * sm(844, 883, f))
    # An edge glint travels with the contact patch.
    if f <= 802:
        x = -0.24 + 0.54 * sm(770, 802, f)
        k = clamp((x - edge[0]) / 1.345)
        y = edge[1] + edge[2] * (x - 0.162) - 0.277 * (1.0 - k) ** 2.27 - 0.024 * (1.0 - k)
        p = proj(M, (x, y, 0.061))
        stars(e, *p, 0.882 * bell(f, 785, 3.12))
    film_layer(
        e,
        "smoke",
        80 + 0.557 * (f - 768),
        (-0.18, -0.37, 2.18, 1.2),
        0.185 + 0.133 * bell(f, 883, 24),
        (0.962, 0.885, 0.78),
    )
    whip(
        e,
        0.024 * bell(f, 841, 4.6) + 0.014 * bell(f, 768, 3.0),
        0.073 * (1.0 - sm(768, 774, f)),
        spin=0.017 * (1.0 - sm(768, 777, f)),
        zoom=0.041 * bell(f, 768, 4.1) + 0.017 * sm(936, 960, f),
    )


from water import wet

THREAD_V = """
in vec3 xyz;
in vec4 layer;
in float u;
out vec4 shine;
out float t;
void main(){gl_Position=project(xyz);shine=layer;t=u;}
"""
THREAD_F = """
in vec4 shine;
in float t;
out vec4 frag;
void main(){
 float lum=.65+.52*gaus((t-.12)/.45);
 frag=vec4(shine.rgb*lum,shine.a*(1.-.42*abs(t)));
}"""


def fibres(e, f, M, edge, hinge):
    # Short groups of thin, damp connections go taut in sequence and spring back.
    rng = rand(561, 38)
    bundle = np.repeat(
        [-0.47, -0.407, -0.21, -0.123, 0.067, 0.163, 0.238, 0.41, 0.486], [3, 5, 3, 7, 4, 6, 2, 4, 4]
    )
    rearX = bundle + (rng[0] - 0.5) * 0.031
    rearY = -0.236 + 0.107 * rng[1] + 0.299 * np.abs(bundle) ** 2
    t0 = 862.6 + (rearY + 0.236) * 29.6 + 3.96 * np.sin(7.8 * bundle) + rng[7] * 0.817
    life = 6.0 + rng[2] * 10.0
    t = np.clip((f - t0) / life, 0.0, 1.0)
    dt = np.maximum(f - t0 - life, 0.0)
    alpha = np.clip((f - t0) / 1.6, 0, 1) * np.clip(1.0 - dt / 4.34, 0, 1)
    k = np.where(alpha > 0.01)[0]
    if k.size == 0:
        return
    X = rearX[k]
    Y = rearY[k]
    N = len(k)
    u = np.linspace(0.0, 1.0, 16)[None, :]
    a = t[k, None]
    b = dt[k, None]
    span = 0.057 + 0.115 * rng[3, k, None]
    free = np.maximum(0.0, 1.0 - b / 3.42) ** 2
    rise = (0.027 + 0.176 * span) * np.sin(u * pi) * a
    x = (
        X[:, None]
        + (rng[5, k, None] - 0.656) * 0.087 * a * u * free
        + 0.0011 * np.sin(u * 9.0 + rng[10, k, None] * 21.0)
    )
    y = (
        Y[:, None]
        + u * a * span * free
        + 0.014 * rise
        + 0.0033 * np.sin(u * pi) * np.cos(11.0 * X[:, None])
    )
    z = (
        0.035
        + 0.001 * np.sin(17.0 * X[:, None])
        + a * u * free * (0.043 + 0.348 * rng[9, k, None])
        - 0.019 * u * b
    )
    line = np.stack((x, y, z), axis=-1)
    p = line @ M[:3, :3].T + M[:3, 3]
    vel = np.gradient(p, axis=1)
    n = np.stack((vel[:, :, 1], -vel[:, :, 0], vel[:, :, 2] * 0.0), axis=-1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 0.00001)
    w = (
        (0.000753 + 0.00116 * rng[12, k, None])
        * (1.22 - 0.51 * a)
        * (0.27 + 1.16 * (np.abs(u - 0.5) * 2) ** 2)
    )
    edge0 = np.array([-1.0, 0.0, 1.0])[None, None, :, None]
    P = p[:, :, None, :] + n[:, :, None, :] * w[:, :, None, None] * edge0
    chan = rng[8, k, None] * 0.33
    C = np.stack(
        np.broadcast_arrays(0.921 + chan, 0.614 + chan, 0.49 + chan, 0.826 * alpha[k, None]), axis=-1
    )
    data = np.concatenate(
        [
            P,
            np.broadcast_to(C[:, :, None, :], (*P.shape[:3], 4)),
            np.broadcast_to(edge0, (*P.shape[:3], 1)),
        ],
        axis=-1,
    )
    e.live(
        "fibril",
        THREAD_V,
        THREAD_F,
        data.reshape(N, -1, 8)[:, grid_indices(3, 16).ravel(), :].reshape(-1, 8).astype("f4"),
        "3f 4f 1f",
        ["xyz", "layer", "u"],
        blend="alpha",
        depth=True,
    )


def beadFlight(f, M=None):
    if M is None:
        M = sliceMotion(f)[0]
    loc = proj(M, (-0.059, -0.152, 0.017))
    wetting = sm(874, 926, f)
    t = clamp((f - 921) / 27.0)
    floatup = 0.019 * wetting - 0.016 * bell(f, 925, 4.42)
    x = loc[0] - 0.031 * wetting + 0.044 * t
    y = loc[1] + floatup + 0.137 * t * t
    r = (0.004 + 0.0222 * wetting + 0.0068 * sm(916, 933, f)) / (1.0 - 0.666 * t * t)
    return x, y, r


def sweat(e, f, M):
    drops = []
    groups = [
        (0.596, 0.323, 0.007, 874.0, 0.026),
        (0.369, 0.365, 0.011, 871.0, 0.03),
        (0.716, 0.303, 0.006, 879.0, 0.007),
        (0.398, 0.494, 0.005, 884.0, 0.013),
        (0.532, 0.288, 0.007, 871.0, 0.021),
        (0.297, 0.347, 0.015, 866.0, 0.034),
        (0.681, 0.455, 0.009, 883.0, 0.012),
        (0.584, 0.582, 0.007, 895.0, 0.007),
        (0.366, 0.547, 0.005, 894.0, 0.023),
        (0.727, 0.483, 0.0039, 902.0, 0.011),
        (0.546, 0.311, 0.0032, 877.0, 0.006),
    ]
    for u, v, r, s, dist in groups:
        t = sm(s, s + 18.0, f)
        slide = sm(s + 12, s + 69, f)
        x, y = proj(M, ((u - 0.5) * A - 0.51 * dist * slide, v - 0.5 + dist * slide, 0.007))
        z = r * t * np.linalg.norm(M[:3, 1])
        drops.append((x, y, z, z * (1.0 + 0.396 * slide), 0.29, 0.96 * t, 0.21, 0.47))
    V = rand(973, 69)
    for i in range(V.shape[1]):
        u = 0.242 + 0.503 * V[0, i]
        v = 0.285 + 0.103 * V[1, i] + 0.58 * (u - 0.5) ** 2
        start = 861.0 + 42.0 * V[2, i]
        t = sm(start, start + 19.0, f)
        if t < 0.06:
            continue
        x, y = proj(M, ((u - 0.5) * A, v - 0.5 + 0.003 * t, 0.013))
        r = (0.0013 + V[5, i] ** 4 * 0.0034) * t * 1.43
        drops.append((x, y, r, r * (0.79 + 0.51 * V[7, i]), 0.2 + 0.402 * V[6, i], 0.86 * t, 0.117, 0.35))
    if 873.0 < f <= 950.0:
        x, y, r = beadFlight(f, M)
        on = sm(874.0, 911.0, f)
        launch = bell(f, 924.0, 4.3)
        drops.append(
            (
                x,
                y,
                r,
                r * (1.062 + 0.44 * launch),
                0.138,
                on,
                0.11 + 0.54 * launch,
                0.55 + 0.421 * sm(920, 948, f),
            )
        )
    wet(e, drops)
    if 903.0 < f < 934.0:
        stars(e, x - 0.27 * r, y - 0.44 * r, 0.61 * bell(f, 916, 3.48), True)


NEAR_CUT = """
uniform float radius;
void main(){
 vec3 base=texture(tex,uv).rgb;
 vec4 front=texture(tex1,uv);
 float preview=texture(tex1,uv+vec2(0.,radius*1.28)).a;
 if(preview<.03 && front.a<.03 && P.y<-.37){
    frag=vec4(base,1.);return;
 }
 if(radius<.0014){frag=vec4(base*(1.-front.a)+front.rgb,1.);return;}
 float angle=1.893*(jitter.x-jitter.y+.067);
 vec2 d=vec2(cos(angle),sin(angle));
 const mat2 swirl=mat2(-.737369,.67549,-.67549,-.737369);
 float wt=1.;
 for(int i=0;i<28;i++){
    float r=sqrt((float(i)+.5)/28.);
    d=swirl*d;
    vec4 a=texture(tex1,uv+r*radius*d/WH);
    float w=1.-.27*r*r+.18*ss(.28,.67,luma(a.rgb));
    wt+=w;
    front+=a*w;
 }
 front/=wt;
 float ao=texture(tex1,uv+vec2(.003,.009)).a;
 frag=vec4(base*(1.-front.a)*(1.-.172*ao)+front.rgb,1.);
}"""
