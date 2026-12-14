from functools import lru_cache
from math import cos, pi, sin

import numpy as np

from fx import bokeh, burst, dots, rand, sparks, whip
from glcore import A, L, bell, clamp, grid_indices, mat, mix, out, sm
from season import stars

# Swept elliptical chrome profiles, lit with moving strip boxes and the image of the dish.
CHROMEV = """
in vec3 pos;
in vec3 nor;
in vec2 uv0;
out vec3 world,normal;
out vec2 st;
void main(){
 world=pos;normal=nor;st=uv0;
 gl_Position=project(world);
}"""
CHROMEF = """
in vec3 world,normal;
in vec2 st;
uniform sampler2D tex,tex1,tex2;
uniform float sheen,nearLens,cut;
out vec4 frag;
vec3 studio(vec3 v,vec3 w){
 float k=sheen;
 float h=v.y;
 vec3 c=vec3(.016,.024,.039);
 c+=vec3(.26,.32,.38)*ss(.17,-1.,h);
 vec3 spot=v;
 spot.xz=rot(.19*k)*spot.xz;
 float body=gaus((spot.y+.45+.33*spot.x)/.22);
 float strip=ss(.228,.133,abs(spot.y+.36+.36*spot.x+.11*w.x));
 float lip=gaus((spot.y+.69+.36*spot.x+.08*w.x)/.038);
 c+=vec3(.68,.74,.82)*body*.72+vec3(.99,1.0,1.01)*strip*.81+lip*vec3(.87,.92,.98);
 float band=ss(.097,.037,abs(spot.x+.37*spot.z-.23*k));
 float band2=gaus((spot.x-.51+.24*spot.z)*7.);
 c+=vec3(1.,.94,.85)*band*.65;
 c+=vec3(.44,.51,.62)*band2;
 c+=vec3(.71,.35,.147)*gaus((spot.y-.54-.18*spot.x)*16.)*.57;
 c+=vec3(1.1,.82,.58)*gaus((spot.y-.83-.08*spot.z)*20.);
 c+=vec3(.42,.48,.57)*gaus((spot.y-.05-.04*w.y)*21.);
 c+=vec3(.88,.95,1.07)*gaus((spot.z+.7-.17*spot.y)*6.);
 vec2 coord=.5+(w.xy+.65*v.xy)*vec2(.47,.828);
 vec3 meal=textureLod(tex,clamp(coord,0.,1.),2.1+nearLens*2.47).rgb;
 c=mix(c,meal*.923+vec3(.044,.029,.019),(.43+.46*ss(.1,.76,spot.y))*ss(.32,-.35,v.z));
 vec2 envuv=vec2(.5)+vec2(.52,.53)*vec2(.64*spot.x+.49*w.x,-.64*spot.y+.39*spot.z-.03*w.y);
 vec3 blaze=mix(texture(tex1,envuv).rgb,texture(tex2,envuv).rgb,cut);
 float zone=ss(.08,.83,spot.y+.32*spot.x);
 c+=.63*blaze*vec3(1.21,.671,.43)*zone;
 c+=vec3(.63,.298,.116)*gaus((spot.y-.648+.223*spot.x-.082*w.y)*24.);
 c=mix(c,c*vec3(.985,.859,.773),.32*zone);
 c+=.108*ss(.738,.916,spot.y)*abs(spot.z);
 return c;
}
void main(){
 vec3 n=normalize(normal);
 vec3 eye=normalize(vec3(0.,0.,L)-world);
 vec3 ray=reflect(-eye,n);
 float fr=pow(1.-abs(dot(eye,n)),3.);
 vec3 c=studio(ray,world);
 c+=fr*.242*vec3(.97,.91,.82);
 float glint=gaus((st.x-fract(.893*sheen+.32))*37.);
 c+=glint*vec3(.97,.91,.81)*ss(.24,.84,luma(c));
 c*=.93+.07*cos(st.x*8.+sheen*3.4);
 frag=vec4(c*.94,1.);
}"""


def unit(v):
    return v / np.maximum(1.0e-8, np.linalg.norm(v, axis=-1, keepdims=True))


@lru_cache(maxsize=4)
def sampled_path(n, m):
    ix = grid_indices(m, n).ravel()
    return (np.linspace(0, 1, n, dtype="f4")[:, None], np.linspace(0, 2 * pi, m, dtype="f4")[None, :], ix)


def tube(e, t, center, guide, width, thick, sheen, lens=0.0, flatness=0.78):
    n = len(center)
    m = 44 if not lens else 64
    u, c, ix = sampled_path(n, m)
    tang = unit(np.gradient(center, axis=0))
    B = unit(np.cross(tang, guide))
    N = unit(np.cross(B, tang))

    def sp(x, p):
        return np.sign(x) * (np.abs(x) ** p)

    C = np.cos(c)
    S = np.sin(c)
    p = (
        center[:, None, :]
        + N[:, None, :] * (width * sp(C, flatness))[:, :, None]
        + B[:, None, :] * (thick * sp(S, flatness))[:, :, None]
    )
    norm = unit(
        N[:, None, :] * (sp(C, 2.0 - flatness) * thick)[:, :, None]
        + B[:, None, :] * (sp(S, 2.0 - flatness) * width)[:, :, None]
    )
    st = np.stack(np.broadcast_arrays(u, c), axis=2)
    data = np.concatenate([p, norm, st], axis=2).reshape((-1, 8))[ix]
    q = 7.0 + clamp((e.frame - 1152) * 0.516, 0.0, 88.0)
    e.live(
        "steel",
        CHROMEV,
        CHROMEF,
        data.astype("f4"),
        "3f 3f 2f",
        ["pos", "nor", "uv0"],
        ["hero", e.film("flame", int(q)), e.film("flame", int(q) + 1)],
        depth=True,
        sheen=sheen,
        nearLens=lens,
        cut=q - int(q),
    )


def arc(e, f, idx):
    # Each arc changes both its section and angle as it slides into the hero frame.
    begin = [540, 545, 549, 552][idx]
    arrival = out((f - begin) / 25.0)
    leave = sm([599, 597, 594, 601][idx], [620, 617, 614, 618][idx], f)
    if f <= begin or leave >= 1:
        return
    t = (f - 540) / 80
    u = sampled_path(190, 44)[0]
    ease = 1.0 - arrival
    a0, a1, rx, ry, depth, zc, ox, oy, phase, width, twist = [
        (2.89, 4.74, 0.784, 0.526, 0.49, 0.046, 0.003, 0.071, -0.074, 0.0173, 0.213),
        (4.92, 6.62, 0.773, 0.525, 0.491, 0.037, 0.004, 0.071, -0.074, 0.0146, 0.152),
        (3.29, 5.54, 0.838, 0.566, 0.52, 0.015, 0.013, 0.042, -0.044, 0.00475, -0.294),
        (0.51, 2.55, 0.708, 0.283, 0.323, 0.166, 0.004, 0.072, -0.057, 0.0092, 0.343),
    ][idx]
    sign = [1, -1, 1, -1][idx]
    a = mix(a0, a1, u) + sign * (ease * 2.36 + leave * 2.46) + 0.115 * (t - 0.52)
    rad = 1.0 + ease * 0.65 + leave * 0.81
    x = rx * np.cos(a) * rad
    y = ry * np.sin(a) * rad
    z = zc + depth * np.sin(a) + 0.082 * np.cos(a * 2.0 + t * 2.0) + leave * 0.97 + 0.17 * ease
    # A cant in depth keeps the separate arcs clear of the food.
    rot = phase + sign * 0.38 * ease + 0.038 * sin(t * 4.0) - sign * 0.23 * leave
    c = np.column_stack(
        (
            ox + x * cos(rot) - y * sin(rot) - sign * ease * 0.34 + sign * leave * 0.38,
            oy + y * cos(rot) + x * sin(rot) + 0.22 * ease,
            z,
        )
    )
    d = twist * np.sin(u * 6.0 + 2.4 * t) + 0.14 * np.cos(a + t)
    guide = np.column_stack((np.cos(a) * np.cos(d), np.sin(a) * np.cos(d), np.sin(d)))
    taper = np.maximum(0.001, np.sin(u * pi)) ** 0.29
    w = (
        width
        * taper
        * (0.98 + 0.31 * np.cos(a * 2.1 + 1.3 * t + idx))
        * (0.49 + 0.51 * arrival)
        * (1.0 + leave * 0.35)
    )
    tube(e, f, c, guide, w, w * 0.717, t * 1.38 + 0.219 * idx)
    if idx in (0, 1, 3):
        at = [563, 575, 562, 586][idx]
        a0 = bell(f, at, 1.21)
        if a0 > 0.016:
            l = int(clamp(0.376 + 0.017 * (f - at) + 0.052 * idx, 0.04, 0.96) * (len(c) - 1))
            pt = c[l]
            stars(e, pt[0] * L / (L - pt[2]), pt[1] * L / (L - pt[2]), 0.781 * a0, idx == 3)


def lens_arc(e, f):
    if f <= 601 or f > 633:
        return
    v = sm(601, 621, f)
    t = clamp((f - 603) / 17.0)
    u = sampled_path(210, 64)[0]
    a = pi + (u - 0.5) * 1.86
    x0 = -0.974 * (1.0 - v) + 0.063 * (f - 620) * v
    zz = 1.86 + 0.697 * sm(606, 620, f)
    x = 0.85 * (1.0 + np.cos(a)) + x0
    y = 0.89 * np.sin(a)
    z = zz + 0.072 * np.sin(a)
    ang = 0.36 - 0.12 * t
    p = np.column_stack((x * cos(ang) - y * sin(ang), y * cos(ang) + x * sin(ang), z))
    guide = np.column_stack((np.cos(a + ang), np.sin(a + ang), 0.12 * np.cos(a)))
    width = (0.0074 + 0.0921 * v) * np.maximum(np.sin(u * pi), 0.005) ** 0.38
    tube(e, f, p, guide, width, width * 0.7, 0.33 + (f - 601) * 0.039, lens=1.0, flatness=0.73)


GROUND = """
uniform float oy,angle;
void main(){
 vec2 p=rot(-angle)*P;
 vec2 q=p-vec2(0.,oy);
 float dist=length(q*vec2(1.,2.92));
 float top=ss(-.31,.30,q.y);
 vec3 c=vec3(.007,.008,.012);
 float v=fbm(vec2(p.x*39.,p.y*118.));
 vec3 slate=vec3(.127,.124,.127)*(.16+1.14*v)*(.62+.38*noise(p*810.));
 slate+=vec3(.082,.036,.012)*ss(.3,.94,p.x);
 float outside=ss(.603,.91,dist);
 c+=slate*top*outside*(.764+.196*ss(.7,1.15,dist));
 c+=vec3(.43,.114,.016)*gaus(length((P-vec2(.841,-.118))*vec2(2.8,4.3)))*.16;
 c+=vec3(.062,.075,.081)*gaus(length((P-vec2(-.86,-.08))*vec2(2.6,3.8)))*.65;
 frag=vec4(c,1.);
}
"""
STEAM = """
uniform vec4 rect;
uniform float strength,lerpIdx,heat;
uniform vec3 hue;
void main(){
 vec2 p=P;
 vec2 d=(p-rect.xy)/rect.zw+.5;
 if(any(lessThan(d,vec2(0)))||any(greaterThan(d,vec2(1))))discard;
 float alpha=max(0.,luma(mix(texture(tex,d).rgb,texture(tex1,d).rgb,lerpIdx))-.012);
 alpha*=ss(1.,.66,d.y)*ss(.0,.12,min(d.x,1.-d.x))*ss(0.,.12,d.y);
 alpha*=ss(.24,-.21,p.y)*strength;
 frag=vec4(alpha*hue,.0);
}
"""


def steam(e, i, r, s, hue):
    n = int(i)
    e.screen(
        STEAM,
        [e.film("smoke", n), e.film("smoke", n + 1)],
        blend="add",
        rect=r,
        strength=s,
        hue=hue,
        lerpIdx=i - n,
    )


def finale(e, f):
    end = f >= 1296.0
    u = clamp((f - 1152.0) / 144.0)
    t = clamp((f - 1296.0) / 144.0)
    dt = f - 1152
    settle = 1.0 - sm(1152.0, 1174.0, f)
    # The steel eases into its product frame, then accelerates past the lens.
    local = 540.0 + 0.61 * min(dt, 60.0) + 0.375 * clamp(dt - 60, 0.0, 60.0) + 0.871 * max(0.0, dt - 120.0)
    if end:
        local = 620.0 + (f - 1296.0) * 1.144
        drift = 0.81 * t + 0.19 * out(t * 1.318)
        s = 0.943 + 0.144 * drift
        ry = 0.053 - 0.105 * drift
        rx = 0.009 - 0.031 * drift
        rz = 0.013 - 0.021 * drift
        x = -0.009 + 0.019 * drift
        y = 0.008 - 0.019 * drift
        z = 0.004 + 0.091 * drift
        light = 0.582 - 1.038 * sm(1297, 1439, f)
        focus = 0.561 + 0.298 * sm(1307.0, 1423.0, f)
    else:
        s = 0.789 + 0.175 * settle + 0.034 * u
        ry = -0.086 + 0.163 * u - 0.073 * settle
        rx = 0.012 + 0.022 * settle - 0.012 * u
        rz = -0.031 + 0.051 * u - 0.39 * settle
        x = 0.026 - 0.052 * u + 0.123 * settle
        y = 0.061 - 0.022 * u - 0.067 * settle
        z = 0.0
        light = -0.716 + 1.448 * u
        focus = 0.714
    e.screen(GROUND, oy=y + 0.097, angle=rz)
    bokeh(e, f, 86 if end else 59, 0.68 if end else 0.451, seed=253, y0=-0.309)
    sparks(e, f, count=163 if end else 137, gain=0.89, seed=122, y0=0.178, spd=0.614, z0=-0.46)
    if end:
        burst(e, f, 1294.0, (0.176, 0.086, -0.14), 1.19, 0.733, 839, 83)
        burst(e, f, 1358.0, (-0.513, 0.051, -0.23), 0.804, 0.657, 419, 44)
        sparks(e, f, 39, 0.823, 395, x0=0.24, y0=0.24, spd=0.639, z0=0.01)
    smokeTime = 11.0 + (f - 1152) * 0.617
    steam(e, smokeTime, (-0.264 - 0.073 * u, -0.234, 1.816, 0.961), 0.66, (0.979, 0.904, 0.823))
    steam(e, smokeTime + 47, (0.305 - 0.075 * t, -0.192, 1.698, 1.056), 0.518, (0.757, 0.856, 0.97))
    M = mat(x, y, z, s, rx, ry, rz)
    e.surface(
        "hero",
        M,
        (A, 1.0),
        0.786,
        0.567,
        mode=4,
        depth=False,
        detail=1.74,
        light=light,
        focus=focus,
        blur=3.75 if end else 3.04,
        edge=0.024,
        tint=(0.995, 0.971, 0.934),
    )
    steam(
        e,
        smokeTime + 76,
        (0.086 - 0.096 * t, -0.279, 1.324, 1.103),
        (0.387 + 0.06 * sin(2.7 * t)) if end else 0.252,
        (0.977, 0.939, 0.837),
    )
    steam(e, smokeTime + 23, (-0.372 + 0.092 * t, -0.264, 1.147, 0.884), 0.208, (0.928, 0.943, 1.0))
    if not end and not e.clean:
        for k in (2, 0, 1, 3):
            arc(e, local, k)
    if end:
        # Warm soft sparks close to the lens, outside the product silhouette.
        a = clamp((f - 1322.0) / 85.0)
        v = rand(337, 8)
        x = (-0.77 - 0.11 * v[0] + 0.041 * np.sin(v[1] * 6.39 + a * 4.1)) * np.sign(v[4] - 0.39)
        y = 0.45 + v[3] * 0.439 - 1.43 * a
        dots(
            e,
            x,
            y,
            0.0,
            -0.002,
            -0.007,
            0.0028 + 0.004 * v[6],
            0.008 + 0.014 * v[2],
            (1.48, 0.57, 0.149),
            np.sin(a * pi) * 0.476,
        )
    if not e.clean:
        lens_arc(e, local)
    sweep = bell(f, 1296, 4.71)
    whip(
        e,
        x=0.139 * sweep + 0.064 * settle,
        y=0.021 * sweep,
        spin=0.207 * settle,
        zoom=0.111 * settle + 0.036 * sweep,
    )
