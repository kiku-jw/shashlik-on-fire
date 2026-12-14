from functools import lru_cache

import moderngl as gl
import numpy as np

from glcore import GLSL, L, bell, win


@lru_cache(maxsize=32)
def rand(seed, count):
    return np.random.default_rng(seed).random((16, count)).astype("f4")


DOT_V = """
in vec3 pos;
in vec2 vel;
in vec3 col;
in vec3 shape;
out vec2 q;
out vec3 c;
flat out vec3 v;
void main(){
 int i=gl_VertexID%6;
 vec2 a=vec2(i==1||i==4||i==5?1.:-1.,i>=2&&i<=4?1.:-1.);
 float d=length(vel);
 vec2 dir=d==0.?vec2(1,0):vel/d;
 float r=shape.x;
 float g=max(r+shape.y, .68/res.y);
 q=a*vec2(g*2.8+d,g*2.8);
 c=col;
 v=vec3(r/g,d/g,shape.z);
 vec3 p=pos+vec3(mat2(dir,vec2(-dir.y,dir.x))*q,0.);
 q/=g; gl_Position=project(p);
}"""
DOT_F = """
in vec2 q;
in vec3 c;
flat in vec3 v;
out vec4 frag;
void main(){
 float t=length(vec2(max(abs(q.x)-v.y,0.),q.y));
 float soft=ss(.05,.95,v.x);
 float intensity=mix(ss(1.05,.62,t)*(.66+.62*ss(.4,.85,t)),exp(-2.6*t*t),soft);
 if(v.z>.5) { t=max(abs(q.y),max(abs(q.x)-v.y,0.)*.9+.16*abs(q.y));
 intensity=mix(intensity,ss(1.,.6,t),.8); }
 float energy=mix(.072,1.,pow(min(v.x,1.),1.35));
 frag=vec4((intensity+.13*exp(-t*t*.51))*c*energy,0.);
}
"""


def dots(e, x, y, z, dx, dy, r, b, rgb, gain=1.0, depth=False, mode=0):
    if np.isscalar(gain) and gain <= 0.0005:
        return
    k = np.broadcast_arrays(x, y, z, dx, dy, r, b, np.asarray(gain), np.asarray(mode))
    x, y, z, dx, dy, r, b, a, mode = k
    ok = (a > 0.0001) & (z < L - 0.02) & (np.abs(x) < (1.12 - z * 0.28)) & (np.abs(y) < (0.74 - z * 0.18))
    if not np.any(ok):
        return
    cols = np.broadcast_to(np.asarray(rgb), (*x.shape, 3)) * a[..., None]
    data = np.column_stack((x[ok], y[ok], z[ok], dx[ok], dy[ok], cols[ok], r[ok], b[ok], mode[ok])).astype(
        "f4"
    )
    key = "dots"
    if key not in e.vbos:
        p = e.ctx.program(vertex_shader=GLSL + DOT_V, fragment_shader=GLSL + DOT_F)
        b = e.ctx.buffer(reserve=131072, dynamic=True)
        va = e.ctx.vertex_array(p, [(b, "3f 2f 3f 3f /i", "pos", "vel", "col", "shape")])
        e.vbos[key] = (p, b, va)
    p, b, va = e.vbos[key]
    b.orphan(max(b.size, data.nbytes))
    b.write(data.tobytes())
    e.state("add", depth)
    e.bind(p)
    va.render(gl.TRIANGLES, vertices=6, instances=len(data))


def sparks(
    e, t, count=178, gain=1.0, seed=7, x0=0.0, y0=0.36, span=1.9, spd=1.0, depth=False, z0=0.0, ash=False
):
    v = rand(seed, count)
    a = (t * spd * (0.005 + 0.010 * v[2]) + v[0]) % 1.0
    x = (
        x0
        + (v[1] - 0.5) * span
        + a * (0.25 * (v[4] - 0.35))
        + 0.045 * np.sin(a * (4 + v[6] * 6) + v[3] * 13)
        + 0.016 * np.cos(13 * a + v[2] * 14)
    )
    y = y0 + 0.27 * (v[8] - 0.5) - a * (0.68 + 0.51 * v[6])
    z = z0 + (v[5] - 0.65) * 1.52 + a * (v[4] - 0.65) * 0.42
    xvel = (0.22 * (v[4] - 0.26) + 0.31 * np.cos(a * (4 + v[6] * 6) + v[3] * 13)) * (0.005 + 0.009 * v[2])
    r = (0.00065 + 0.0027 * v[7] ** 3) * (1.26 if ash else 1.0)
    amp = (
        gain
        * np.minimum(1, a * 20)
        * np.clip((1 - a) * 3.6, 0, 1)
        * (0.58 + 0.36 * np.sin(v[8] * 32 + a * 12) ** 2)
        * (0.38 + v[11])
    )
    c = (
        np.column_stack((1.44 + 0.43 * v[10], 0.19 + 0.7 * v[3], 0.028 + 0.25 * v[3] ** 4))
        if not ash
        else (0.56, 0.5, 0.46)
    )
    d = 0.0001 + 0.012 * (np.maximum(0, np.abs(z - z0) - 0.14)) ** 1.7
    if ash:
        amp *= 0.8
        xvel = 0.007 * np.cos(v[10] * 9 + a * 17)
    dots(
        e,
        x,
        y,
        z,
        xvel * 0.21 * spd,
        -(0.0003 + v[2] * 0.003) * spd if not ash else 0.001 * np.sin(a * 17 + v[11] * 9),
        r,
        d,
        c,
        amp,
        depth,
        1 if ash else 0,
    )


def burst(e, t, at, pos, span=1.0, strength=1.0, seed=21, count=250, depth=False):
    v = rand(seed, count)
    a = (t - at - v[0] * 3.6) / 25
    if a.max() < 0 or a.min() > 1.3:
        return
    rate = np.clip(a, 0, 1.28)
    h = rate * (1.0 - rate * 0.24)
    xvel = (v[1] - 0.5) * 2 * (0.28 + 0.95 * v[4]) * span
    yvel = -(0.18 + 0.93 * v[3]) * span
    x = pos[0] + h * xvel
    y = pos[1] + h * yvel + rate * rate * 0.61 * span
    z = pos[2] + h * (v[5] - 0.14) * 1.37 * span
    amp = strength * np.clip(a * 14, 0, 1) * np.clip(1.12 - a * (1.2 + v[7] * 1.8), 0, 1) * (1.2 + v[10])
    r = 0.0005 + 0.0022 * v[12] ** 2
    c = np.column_stack((1.65 + v[4], 0.27 + 0.81 * v[3], 0.062 + 0.3 * v[3] ** 3))
    dots(
        e,
        x,
        y,
        z,
        xvel * 0.010 * (1 - rate * 0.5),
        0.010 * (yvel + 1.0 * rate * span),
        r,
        rate * rate * 0.014 * v[8],
        c,
        amp,
        depth,
    )


def bokeh(e, t, n=46, gain=0.4, seed=115, y0=-0.28):
    v = rand(seed, n)
    a = (t * 0.002 * (0.5 + v[2]) + v[1]) % 1.0
    x = (v[0] - 0.5) * 2.18 + 0.03 * np.sin(7 * v[3] + a * 5.4)
    y = y0 + 0.4 - a * 0.96 + 0.055 * np.sin(9 * v[9] + a * 16.0)
    r = 0.0014 + 0.023 * v[8] ** 3
    g = (
        gain
        * np.minimum(1, a * 14)
        * np.clip((1 - a) * 7, 0, 1)
        * (0.65 + 0.35 * np.sin(a * 7 + v[11] * 12))
        * (0.4 + v[7])
    )
    dots(e, x, y, 0.0, 0.0, 0.0, r * 0.32, r * 0.72, (1.36, 0.52, 0.17), g)


EMBERS = """
uniform float when;
void main(){
 vec2 p=P;
 float u=(f-when)/7.;
 vec2 d=rot(.28)*p-vec2(u*1.7,.015*sin(u*2.));
 float win=gaus(u*.94);
 float gr=fbm(vec2(d.x*.8,d.y*6.)-vec2(18.,u*1.7));
 float hot=fbm(d*vec2(3.,15.)+gr*1.8);
 float r=win*(.5+1.25*gr)*(.82+.28*hot);
 float q=length(d*vec2(.69,1.35));
 float m=ss(r*1.4+.006,r*.25,q);
 float tail=.15*gaus((d.y+.12)/.23)*gaus((d.x+.9)*.78);
 vec3 c=texture(tex,uv).rgb;
 vec3 coal=vec3(1.65,.27,.035)*(.43+hot);
 coal+=vec3(1.14,.8,.32)*ss(.28,.8,hot+.34*m);
 float tracer=gaus(length(d*vec2(.53,2.5))/.061);
 c=mix(c,coal,ss(.1,.89,m)*.97);
 c+=vec3(1.4,.24,.028)*(tail+ss(1.6,0.,q)*win*.4)+vec3(2.1,1.4,.61)*tracer;
 frag=vec4(c,1.);
}
"""
THRESH = """
void main(){
 vec2 s=1./res;
 vec3 v=.25*(texture(tex,uv+s).rgb+texture(tex,uv-s).rgb+texture(tex,uv+s*vec2(1,-1)).rgb+texture(tex,uv+s*vec2(-1,1)).rgb);
 float maxv=max(v.r,max(v.g,v.b));v*=ss(.45,1.08,maxv);
 frag=vec4(min(vec3(2.2),v),1.);
}
"""
FINISH = """
uniform float bloomGain,flash,fringe;
void main(){
 vec2 p=P;
 vec2 dif=(uv-.5)*dot(p,p)*(.0011+fringe);
 vec3 c=texture(tex,uv).rgb;
 c.r=texture(tex,uv+dif).r;c.b=texture(tex,uv-dif).b;
 vec3 b=textureLod(tex1,uv,.8).rgb*.13+textureLod(tex1,uv,2.3).rgb*.22+
 textureLod(tex1,uv,3.7).rgb*.28+textureLod(tex1,uv,5.).rgb*.26+textureLod(tex1,uv,6.).rgb*.11;
 c+=b*bloomGain*vec3(1.08,.78,.59);
 c=vec3(.006,.008,.012)+max(vec3(0.),c-.015)*1.062;
 float v=sat(1.-.225*dot(p*vec2(.96,1.28),p*vec2(.96,1.28)));
 c*=v;
 c=mix(vec3(luma(c)),c,.976);
 c+=vec3(.002,.009,.018)*gaus((luma(c)-.095)/.148);
 c+=vec3(1.34,1.14,.91)*flash;
 c=min(c,vec3(.799))+.201*(1.-exp(-max(vec3(0.),c-.799)*4.95));
 float d=hash21(gl_FragCoord.xy+mod(f,103.)*11.)-.5;
 c+=d*.009*(.45+ss(.01,.13,luma(c)));
 frag=vec4(c,1.);
}
"""


def finalize(e, src, f):
    e.target("low")
    e.screen(THRESH, [src])
    e.tex("low").build_mipmaps()
    e.target("out")
    hot = win(2, 26, 332, 346, f)
    flash = (
        0.057 * bell(f, 60, 2.3)
        + 0.071 * bell(f, 144, 2.6)
        + 0.796 * bell(f, 335.84, 1.926)
        + 0.03 * bell(f, 624, 3.0)
        + 0.04 * bell(f, 1152, 1.5)
        + 0.116 * bell(f, 1296, 1.8)
    )
    ca = 0.00275 * sum(
        bell(f, z, w)
        for z, w in [
            (60, 4.0),
            (144, 7),
            (336, 4),
            (480, 7),
            (624, 7),
            (768, 4),
            (960, 6),
            (1152, 7),
            (1296, 6),
        ]
    )
    e.screen(
        FINISH,
        [src, "low"],
        bloomGain=0.154
        + 0.105 * hot
        + 0.168 * win(476, 504, 610, 633, f)
        + 0.059 * win(1152, 1157, 1297, 1308, f),
        flash=flash,
        fringe=ca,
    )


WHIP = """
uniform vec2 direction;
uniform float spin,zoom;
void main(){
 vec3 c=vec3(0.);
 float w=0.;
 for (int j=0;j<59;j++){
    float t=(float(j)-29.+.21*(hash21(gl_FragCoord.xy)-.5))*.03448276;
    vec2 q=rot(t*spin)*P*(1.+zoom*t)+t*direction;
    float g=1.-.83*abs(t);
    vec2 a=q/WH+.5;
    a=1.-abs(1.-abs(a));
    c+=g*texture(tex,a).rgb;w+=g;
 }
 frag=vec4(c/w,1.);
}
"""


def whip(e, x=0.0, y=0.0, spin=0.0, zoom=0.0):
    if abs(x) + abs(y) + abs(spin) + abs(zoom) > 0.001:
        e.fx(WHIP, direction=(x, y), spin=spin, zoom=zoom)
