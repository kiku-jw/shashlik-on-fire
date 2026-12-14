import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from math import cos, exp, sin

import cv2 as cv
import moderngl as gl
import numpy as np

cv.setNumThreads(1)
A = 16 / 9
L = 2.80


def clamp(t, m=0.0, M=1.0):
    return max(m, min(M, t))


def sm(a, b, x):
    t = clamp((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


def out(t):
    return 1 - (1 - clamp(t)) ** 3


def bell(x, c, w):
    return exp(-(((x - c) / w) ** 2))


def win(a, b, c, d, x):
    return sm(a, b, x) * (1 - sm(c, d, x))


def mat(x=0, y=0, z=0, s=1, rx=0, ry=0, rz=0, sy=None, sz=None):
    X, Y, Z = cos(rx), cos(ry), cos(rz)
    a, b, c = sin(rx), sin(ry), sin(rz)
    m = np.array(
        [
            [Y * Z, a * b * Z - X * c, X * b * Z + a * c, x],
            [Y * c, a * b * c + X * Z, X * b * c - a * Z, y],
            [-b, a * Y, X * Y, z],
            [0, 0, 0, 1],
        ],
        "f4",
    )
    m[:3, :3] *= np.array([s, s if sy is None else sy, s if sz is None else sz], "f4")
    return m


def proj(m, xyz):
    q = m @ np.array([*xyz, 1])
    return np.array(q[:2] * L / (L - q[2]))


def matrix(x):
    return np.ascontiguousarray(x.T, dtype="f4").tobytes()


def progset(prog, vals):
    for k, v in vals.items():
        if k not in prog or v is None:
            continue
        if isinstance(v, np.ndarray) and v.ndim > 1:
            prog[k].write(matrix(v))
        elif isinstance(v, (list, tuple, np.ndarray)):
            prog[k].value = tuple(v)
        else:
            prog[k].value = v


GLSL = """#version 330 core
#define PI 3.14159265
#define TAU 6.2831853
const float A=1.777777778;
const float L=2.80;
const vec2 WH=vec2(A,1.);
uniform float f;
uniform vec2 res;
uniform vec2 jitter;
float sat(float x){return clamp(x,0.,1.);}
vec3 sat(vec3 v){return clamp(v,0.,1.);}
float ss(float a,float b,float x){float t=sat((x-a)/(b-a));return t*t*(3.-2.*t);}
float gaus(float x){return exp(-x*x);}
float cyc(float x){return .5+.5*sin(x);}
float luma(vec3 c){return dot(c,vec3(.27,.61,.12));}
float hash21(vec2 p) {
 vec3 p3=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
 p3+=dot(p3,p3.yzx+33.33);return fract((p3.x+p3.y)*p3.z);
}
float noise(vec2 q){
 vec2 p=floor(q); vec2 a=fract(q);a=a*a*(3.-2.*a);
 return mix(mix(hash21(p),hash21(p+vec2(1,0)),a.x),mix(hash21(p+vec2(0,1)),hash21(p+1.),a.x),a.y);
}
float fbm(vec2 p) {
 mat2 R=mat2(1.6,1.2,-1.2,1.6);
 return .525*noise(p)+.27*noise(R*p+23.)+.135*noise(R*R*p-4.)+.07*noise(R*R*R*p+11.);
}
mat2 rot(float r){float a=cos(r),b=sin(r);return mat2(a,b,-b,a);}
vec4 project(vec3 p){
 float w=L-p.z;
 return vec4(p.xy*2.*L/WH+jitter*2.*w/res,(-.3*p.z)*w,w);
}
"""
FSV = (
    GLSL
    + """
out vec2 uv;
void main(){
 uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 gl_Position=vec4(2.*uv-1.,.98,1.);
}
"""
)
FSH = (
    GLSL
    + """
in vec2 uv;
out vec4 frag;
uniform sampler2D tex, tex1,tex2,tex3,tex4,tex5,tex6;
#define P ((uv-.5)*WH)
"""
)


def grid_indices(n, m):
    y, x = np.mgrid[0 : m - 1, 0 : n - 1]
    a = y * n + x
    return np.asarray(a[..., None] + np.array([0, 1, n, n, 1, n + 1]), "i4")


def silhouette(im):
    v = np.max(im, axis=2)
    mask = cv.morphologyEx((v > 12).astype("uint8") * 255, cv.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    ctr, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    mask *= 0
    for c in ctr:
        if cv.contourArea(c) > 180:
            cv.drawContours(mask, [c], 0, 255, -1)
    return cv.GaussianBlur(mask, (3, 3), 0.49)


class Engine:
    def __init__(self, w=1280, h=720):
        self.clean = False
        self.w = w
        self.h = h
        self.ctx = g = gl.create_standalone_context(require=330)
        print("Renderer", g.info["GL_RENDERER"], w, h, flush=True)
        self.p = {}
        self.meshes = {}
        self.raw = {}
        self.movies = {}
        self.frame = 0
        self.jitter = (0.0, 0.0)
        self.fs = {}
        self.vbos = {}
        self.fbos = {}
        self.cur = ""
        for name in ["a", "b", "c", "acc", "low", "out"]:
            sz = (w // 3, h // 3) if name == "low" else (w, h)
            tex = g.texture(sz, 4, dtype="f1" if name == "out" else "f2")
            tex.repeat_x = tex.repeat_y = False
            db = g.depth_renderbuffer(sz) if name in ["a", "b", "c", "d"] else None
            self.fbos[name] = g.framebuffer([tex], db)
        self.target("a")
        self.ctx.depth_func = "<="

    def image(self, a, wrap=False, mips=True):
        if a.ndim == 2:
            a = a[..., None]
        if a.dtype == np.uint16:
            a = (a.astype("f4") / 65535).astype("f2")
        t = self.ctx.texture(
            (a.shape[1], a.shape[0]),
            a.shape[2],
            np.ascontiguousarray(a).tobytes(),
            alignment=1,
            dtype={np.dtype("uint8"): "f1", np.dtype("float16"): "f2", np.dtype("float32"): "f4"}[a.dtype],
        )
        t.repeat_x = t.repeat_y = wrap
        if mips:
            t.build_mipmaps()
            t.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
        return t

    def tex(self, key):
        if type(key) != str:
            return key
        if key in self.fbos:
            return self.fbos[key].color_attachments[0]
        if key not in self.raw:
            if key.endswith("_depth"):
                a = cv.imread("assets/" + key + ".png", cv.IMREAD_UNCHANGED)
                stem = key[:-6]
                if stem in ("crust", "spit", "cubes", "pinch"):
                    pic = cv.imread("assets/" + stem + ".png")
                    mask = silhouette(pic)
                    d = cv.dilate(
                        np.where(mask > 196, a, 0).astype("uint16"),
                        cv.getStructuringElement(cv.MORPH_ELLIPSE, (25, 25)),
                    )
                    a = np.maximum(a, cv.GaussianBlur(d, (9, 9), 2))
                if stem == "hero":
                    a = cv.GaussianBlur(a, (7, 7), 1.65)
            else:
                a = cv.imread("assets/" + key + ".png", cv.IMREAD_COLOR)
                if a is None:
                    raise ValueError(key)
                a = cv.cvtColor(a, cv.COLOR_BGR2RGB)
                if key in ("spit", "cubes", "crust", "garnish", "pinch"):
                    a = np.dstack(
                        [
                            a,
                            cv.GaussianBlur((np.max(a, axis=2) > 18).astype("uint8") * 255, (3, 3), 0.55)
                            if key == "garnish"
                            else silhouette(a),
                        ]
                    )
            self.raw[key] = self.image(a)
        return self.raw[key]

    def film(self, id, index):
        index = max(0, int(index))
        if id not in self.movies:
            self.movies[id] = {}
        cache = self.movies[id]
        # Move a repeated index to the back. Interpolating n and n+1 relies
        # on n remaining alive even across a shot boundary or an index wrap.
        if index in cache:
            cache[index] = cache.pop(index)
        else:
            path = f"tmp/{id}/{index}.jpg"
            if not os.path.exists(path):
                raise IOError(path)
            if len(cache) >= 5:
                cache.pop(next(iter(cache))).release()
            img = cv.imread(path)
            cache[index] = self.image(
                cv.cvtColor(img, cv.COLOR_BGR2RGB),
                False,
                id not in ("smoke", "flare", "flame", "lick", "ash"),
            )
        return cache[index]

    def target(self, key, clear=True):
        self.cur = key
        self.fbos[key].use()
        if clear:
            self.fbos[key].clear(0, 0, 0, 0, depth=1.0)

    def state(self, blend="", depth=False):
        flags = (gl.DEPTH_TEST if depth else 0) | (gl.BLEND if blend else 0)
        self.ctx.enable_only(flags)
        if blend:
            self.ctx.blend_func = {
                "add": (gl.ONE, gl.ONE),
                "alpha": (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA),
                "pre": (gl.ONE, gl.ONE_MINUS_SRC_ALPHA),
                "mult": (gl.ZERO, gl.SRC_COLOR),
            }[blend]

    def bind(self, p, tex=(), **params):
        for i, tx in enumerate(tex):
            key = "tex" + (str(i) if i else "")
            if key not in p:
                continue
            self.tex(tx).use(location=i)
            p[key].value = i
        progset(p, dict(f=float(self.frame), res=(self.w, self.h), jitter=self.jitter, **params))

    def screen(self, sh, tex=(), blend="", **params):
        if sh not in self.fs:
            p = self.ctx.program(vertex_shader=FSV, fragment_shader=FSH + sh)
            self.fs[sh] = p, self.ctx.vertex_array(p, [])
        p, v = self.fs[sh]
        self.state(blend)
        self.bind(p, tex, **params)
        v.render(gl.TRIANGLES, vertices=3)

    def fx(self, sh, tex=(), **params):
        prev = self.cur
        self.target("b" if prev == "a" else "a")
        self.screen(sh, [prev, *tex], **params)

    def live(
        self,
        key,
        vsh,
        fsh,
        data,
        fmt,
        attributes,
        tex=(),
        blend="",
        depth=False,
        mode=gl.TRIANGLES,
        **params,
    ):
        if len(data) == 0:
            return
        if key not in self.vbos:
            p = self.ctx.program(vertex_shader=GLSL + vsh, fragment_shader=GLSL + fsh)
            b = self.ctx.buffer(reserve=max(128 * 1024, data.nbytes), dynamic=True)
            va = self.ctx.vertex_array(p, [(b, fmt, *attributes)])
            self.vbos[key] = (p, b, va)
        p, b, v = self.vbos[key]
        b.orphan(max(b.size, data.nbytes))
        b.write(np.ascontiguousarray(data, "f4").tobytes())
        self.state(blend, depth)
        self.bind(p, tex, **params)
        v.render(mode, vertices=len(data))

    def surface(
        self,
        key,
        M,
        scale,
        relief=0.25,
        center=0.5,
        mode=0,
        detail=1,
        rect=(0.0, 0.0, 1.0, 1.0),
        tint=(1.0, 1.0, 1.0),
        light=0.0,
        focus=0.0,
        blur=0.0,
        edge=0.0,
        depth=True,
        custom=None,
    ):
        shape = (round(300 * detail), round(176 * detail))
        if shape not in self.meshes:
            n, m = shape
            y, x = np.mgrid[0:m, 0:n]
            V = np.dstack((x / (n - 1), y / (m - 1))).astype("f4")
            if "surf" not in self.p:
                self.p["surf"] = self.ctx.program(vertex_shader=GLSL + SURFV, fragment_shader=GLSL + SURFF)
            p = self.p["surf"]
            va = self.ctx.vertex_array(
                p,
                [(self.ctx.buffer(V.tobytes()), "2f", "xy")],
                index_buffer=self.ctx.buffer(grid_indices(n, m).tobytes()),
            )
            self.meshes[shape] = va
        p = self.p["surf"]
        va = self.meshes[shape]
        self.state("alpha" if mode in (4, 10) else "", depth)
        tex = [key, key + "_depth"] if not custom else custom
        self.bind(
            p,
            tex,
            M=M,
            size=scale,
            relief=relief,
            center=center,
            mode=mode,
            rect=rect,
            tint=tint,
            light=light,
            focus=focus,
            blur=blur,
            edge=edge,
        )
        va.render(gl.TRIANGLES)

    def read(self):
        return np.frombuffer(self.fbos[self.cur].read(components=3, alignment=1), np.uint8).reshape(
            self.h, self.w, 3
        )


SURFV = """
in vec2 xy;
uniform sampler2D tex1;
uniform vec2 size;
uniform vec4 rect;
uniform float relief,center;
uniform mat4 M;
uniform int mode;
out vec2 st,base;
out vec3 world;
out float dep;
void main(){
 st=mix(rect.xy,rect.zw,xy);base=xy;
 dep=textureLod(tex1,st,1.).r;
 float z=(dep-center)*relief;
 if(mode==2)z=relief*(max(.52,dep)-center);
 if(mode==3)z=relief*(max(.48,dep)-center);
 // Keep the back rim and its negative space on a common far plane.
 // Use the original depth for shading and the smoke matte.
 if(mode==4)z=relief*(max(.416,dep)-center);
 if(mode==7)z=relief*(max(.5,dep)-center);
 vec3 p=vec3((xy-.5)*size*(1.-z/L),z);
 if(mode==2) p.x+=sign(xy.x-.5)*ss(.482,.5,abs(xy.x-.5))*.505;
 if(mode==11){
  // Restrict the metal's depth to one rigid contact plane.
  float r=ss(.567,.65,xy.x);
  float k=ss(.58,.71,xy.x);
  float handHeight=.77*relief*(max(.798,dep)-center);
  p=vec3((xy-.5)*size,handHeight*mix(r,1.,ss(.037,.082,abs(xy.y-.51))));
  float cap=ss(.070,.030,abs(xy.y-.513));
  float contactY=.484+ss(.584,.646,xy.x)*.035-.006*ss(.68,.71,xy.x);
  float finger=1.-ss(contactY-.009,contactY+.008,xy.y);
  float cover=max(max(finger,ss(.538,.544,xy.y)),ss(.606,.644,xy.x));
  p.z=mix(p.z,mix(-.009,.017,cover),cap);
  p.z+=.021*ss(.095,.028,abs(xy.y-.51))*k*ss(.63,.78,xy.x);
 }
 if(mode==8) p.z=.011*cos(6.28*xy.x)+.006*sin(8.*xy.y)+.014*pow(length(xy-.5),2.);
 world=(M*vec4(p,1.)).xyz;
 gl_Position=project(world);
}
"""
SURFF = """
in vec2 st,base;
in vec3 world;
in float dep;
out vec4 frag;
uniform sampler2D tex,tex1;
uniform float light,focus,blur,edge;
uniform int mode;
uniform vec3 tint;
void main(){
 vec2 q=st;
 if(mode==1) {
    float air=ss(.84,.27,q.y);
    vec2 wind=q*vec2(29,10)+vec2(f*.006,f*.047);
    vec2 mirage=vec2(fbm(wind),fbm(wind+72.8))-.5;
    q+=mirage*vec2(.0074,.0086)*air;
 }
 float b=clamp(abs(dep-focus)*blur+edge,0.,5.5);
 vec4 sample1=textureLod(tex,q,b);
 vec3 c=sample1.rgb;
 if(mode==1){
    float rad=ss(.01,.48,c.r-c.b);
    float hot=fbm(q*vec2(7.,5.)+vec2(f*.018,f*.046));
    c*=vec3(.90,.92,.98)+vec3(.45,.54,.19)*rad*(hot*2.-.68+light);
    c+=vec3(1.0,.19,.015)*rad*pow(sat(hot),3.0)*.56;
 }else if(mode!=0){
    if(mode==2||mode==3||mode==7||mode==8||mode==11){
        if(textureLod(tex,st,0.).a<.48)discard;
        c/=max(.56,sample1.a);
    }
    if(mode==11){
      if(q.x<.565)discard;
      if(q.x<.585 && q.y>.484 && q.y<.541)discard;
      float farD=ss(.73,.964,q.x);
      c*=vec3(.91,.831,.801)*(.84+.24*ss(.98,.61,q.x));
      c+=vec3(.071,.023,.004)*ss(.33,.13,q.x-.47)*ss(.43,.76,q.y);
      c+=vec3(.094,.082,.061)*ss(.41,.83,c.g)*gaus((q.x-.58+.041*sin(f*.033))*11.);
      c*=1.-.48*farD;
    }
    if(mode==10){
        float a=textureLod(tex,st,edge).a;
        frag=vec4(.032,.012,.007,tint.x*a);
        return;
    }
    if(mode==9){
        float rd=length((st-.5)*vec2(1.,1.));
        if(rd>.516)discard;
        float fade=ss(.466,.514,rd);
        c=mix(c,vec3(.065,.061,.065)*(.4+noise(st*200.)),fade);
    }
    float y=luma(c);
    vec3 n=normalize(cross(dFdx(world),dFdy(world)));
    float r=dot(n,normalize(vec3(-.44+light*.32,-.42,.9)));
    float edgeLight=pow(abs(r),14.);
    float sheen=gaus((world.x-light-world.y*.32)*3.6);
    float spec=ss(.33,1.,y);
    c*=.965+.069*edgeLight+(.021+.085*spec)*sheen;
    c+=spec*spec*sheen*vec3(.18,.15,.12)+spec*edgeLight*.05;
    c=mix(vec3(luma(c)),c,.93);
    if(mode==7)c*=.79+.21*ss(.97,.37,base.y);
    if(mode==2) c*=1.+(.25*max(0.,-world.y)+.12)*max(light,0.);
 }
 float alpha=1.;
 if(mode==4){
   vec2 dp=(st-vec2(.499,.592))/vec2(.496,.354);
   float rad=length(dp);
   float rim=ss(1.027,.993,rad);
   float face=ss(.11,.185,dep);
   float ext=ss(.04,.13,luma(c)) * ss(.48,.29,st.y);
   alpha=max(rim,max(ext,face*ss(.477,.362,st.y)));
   float gap=ss(.019,.201,abs(st.y-.589));
   alpha*=ss(.0003,.0065+.080*gap*gap,min(st.x,1.-st.x));
   alpha*=ss(.971,.936,st.y);
   if(alpha<.022)discard;
 }
 frag=vec4(max(c*tint,vec3(0.)),alpha);
}
"""
COPY = """uniform float gain;void main(){frag=texture(tex,uv)*gain;}"""
BACK = """uniform vec3 col;
void main(){frag=vec4(col,1.);}"""
MOVIE = """
uniform vec4 region;
uniform float alpha,angle,change,plume;
uniform vec3 tint;
uniform int kind;
void main(){
 vec2 u=(rot(-angle)*(P-region.xy)/region.zw)+.5;
 if(max(abs(u.x-.5),abs(u.y-.5))>.5)discard;
 vec3 rgb=mix(texture(tex,u).rgb,texture(tex1,u).rgb,change);
 float g=luma(rgb);
 float fade=ss(0.,.12,min(min(u.x,u.y),min(1.-u.x,1.-u.y)));
 if(kind==1){ // light scattered by smoke
    float v=max(0.,g-.013);
    rgb=tint*pow(v,.93);
    fade*=mix(1.,ss(.86,.5,uv.y),plume);
 }else if(kind==2){
    rgb=max(vec3(0.),rgb-.025)*tint;
    rgb=rgb*vec3(1.14,.94,.80);
    fade=ss(.0,.14,min(min(u.x,1.-u.x),u.y));
 }else if(kind==3){rgb=max(rgb-vec3(.40,.30,.22),vec3(0.))*tint;}
 frag=vec4(rgb*fade*alpha,0.);
}
"""


def film_layer(e, k, i, pos=(0, 0, A, 1), gain=1.0, tint=(1.0, 1.0, 1.0), ang=0.0, plume=0.0, kind=1):
    if gain < 0.0001:
        return
    n = int(i)
    frac = i - n
    e.screen(
        MOVIE,
        [e.film(k, n), e.film(k, n + 1)],
        "add",
        region=pos,
        alpha=gain,
        angle=ang,
        tint=tint,
        kind=kind,
        change=frac,
        plume=plume,
    )
