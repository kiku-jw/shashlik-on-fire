from math import pi, sin

import numpy as np

from fx import EMBERS, bokeh, burst, dots, sparks, whip
from glcore import A, bell, clamp, film_layer, mat, proj, sm
from grill import drop
from kitchen import OBJECTS, SKEW_X, local_pose, pork_mesh, rack
from ribbons import hotmat, particle_wipe, ribbons, shed
from season import stars

FIRSTLIGHT = """
uniform float t,movieT;
void main(){
 vec2 p=rot(.097-.29*t)*P;
 p=(-.121+.034*t)*vec2(1,0)+vec2(0.,.102-.042*t)+p/(1.16+.49*t+.20*t*t);
 p+=vec2(.009,.021)*(fbm(p*vec2(14,9)+vec2(.0,t*4.))-.51)*ss(.45,-.29,p.y);
 vec3 hot=mix(texture(tex,.5+p/WH).rgb,texture(tex1,.5+p/WH).rgb,movieT);
 vec3 coal=textureLod(tex2,.43+p/WH,.48).rgb;
 float ember=ss(.0,.42,hot.r);
 float glow=ss(.29,.75,t);
 vec3 c=pow(max(hot,vec3(0.)),vec3(.817,.74,.83))*vec3(1.2,1.19,1.08)*(.7+.54*ss(0.,.55,t));
 c+=coal*(.118+.235*ss(.04,.63,t))*(1.-.64*ember);
 c+=vec3(.057,.079,.103)*ss(.041,.21,hot.b);
 c+=glow*.14*ember*vec3(.99,.27,.07);
 frag=vec4(c,1.);
}
"""


def sparkopen(e, f):
    t = clamp(f / 60)
    k = 8.0 + t * 35.5
    e.screen(
        FIRSTLIGHT, [e.film("ember", int(k)), e.film("ember", int(k) + 1), "char"], t=t, movieT=k - int(k)
    )
    film_layer(e, "smoke", 12 + 0.53 * f, (0.012, -0.208, 2.25, 1.35), 0.21 + 0.16 * t, (0.82, 0.835, 0.94))
    sparks(e, f, 99, 0.59, 99, x0=-0.16, y0=0.14, span=1.3, spd=0.71)
    burst(e, f, 22, (-0.105, 0.132, 0.15), 0.49, 0.71, 76, count=66)
    burst(e, f, 46, (-0.135, 0.111, 0.19), 0.75, 0.82, 35, count=124)
    film_layer(e, "ash", 56 + 0.76 * f, (0.0, 0.006, 1.87, 1.09), 0.63 * t, kind=3)
    # A hot fissure pulses before the cut to a wider bed of coals.
    u = sm(51, 61, f)
    whip(e, y=0.057 * u, zoom=0.171 * u, spin=0.083 * u)


def bed(e, f):
    u = (f - 60) / 84
    t = 3.0 + 56 * u
    e.frame = t
    e.surface(
        "char",
        mat(
            0.115 - 0.193 * u,
            -0.004 - 0.086 * u,
            0.37 * u,
            1.186 + 0.15 * u + 0.095 * (1 - sm(60, 71, f)),
            rx=0.037 - 0.062 * u,
            ry=0.081 - 0.156 * u,
            rz=-0.056 + 0.068 * u,
        ),
        (A, 1),
        relief=0.886,
        center=0.29,
        mode=1,
        light=0.41 * bell(f, 105, 18) + 0.05 * u,
        focus=0.338 + 0.124 * u,
        blur=2.93,
    )
    e.frame = f
    film_layer(e, "smoke", 43 + 0.58 * (f - 60), (-0.34, -0.23, 2.3, 1.51), 0.476, (1.0, 0.892, 0.79))
    film_layer(e, "smoke", 144 + 0.56 * (f - 60), (0.38, -0.20, 1.9, 1.03), 0.252, (0.72, 0.84, 0.995))
    film_layer(e, "ash", 69 + 0.8 * (f - 60), (0.0, 0.0, 1.91, 1.08), 0.39, kind=3)
    sparks(e, f, 204, 0.86, 34, y0=0.226)
    sparks(e, f, 81, 0.92, 7, y0=0.207, ash=True, spd=0.95)
    burst(e, f, 62, (-0.23, 0.111, 0.00), 0.65, 0.61, 77, 113)
    burst(e, f, 97, (0.308, 0.234, 0.09), 0.812, 0.92, 172, 184)
    burst(e, f, 128, (-0.324, 0.159, 0.13), 0.85, 0.77, 38, 219)
    bokeh(e, f, 29, 0.511, 27, y0=-0.08)
    if f > 110:
        t = clamp((f - 111) / 33)
        x = -0.346 + 0.45 * t * t - 0.861 * t**4
        y = 0.07 - 0.51 * t + 0.55 * t * t - 0.19 * t**3
        z = 0.106 + 2.46 * t**3
        dots(
            e,
            x,
            y,
            z,
            -0.007 - 0.025 * t**4,
            -0.001,
            0.004 + 0.021 * t**4,
            0.00072,
            (1.86, 0.76, 0.128),
            1.2,
        )
    k = 1 - sm(60, 68, f)
    whip(e, 0.029 * sm(134, 144, f), 0.034 * k, zoom=0.161 * k + 0.021 * sm(136, 144, f), spin=0.063 * k)


CONTACT = """
uniform float alpha;
void main(){
 vec3 o=texture(tex,uv).rgb;
 vec2 r=(P-vec2(0.,.232))/vec2(.72,.21);
 vec2 q=P-vec2(.0,.05);
 float m=1.-ss(.10,.20,abs(q.x)-.625);
 float sh=gaus(q.y/.019)*(gaus((q.x-.745)/.053)+gaus((q.x+.745)/.053));
 float u=exp(-dot(r,r));
 o*=1.-alpha*(.29*u+.21*m*gaus(q.y/.18)+.44*sh);
 frag=vec4(o,1.);
}
"""


def arrival(e, f):
    t = clamp((f - 144.0) / 72)
    arc = sm(147, 183, f)
    up = 1.0 - sm(147.0, 180, f)
    release = sm(199, 216, f)
    impact = bell(f, 180, 4.0)
    bounce = 0.016 * bell(f, 182.2, 1.18) + 0.004 * bell(f, 186, 1.5)
    # Both shoulders of the flat skewer settle into real opposed notches.
    camera = mat(
        -0.021 + 0.038 * t,
        0.003 + 0.031 * t - 0.024 * release + 0.008 * impact,
        0,
        1.024 + 0.086 * t + 0.34 * release,
        rz=-0.036 + 0.053 * t - 0.035 * release,
    )
    e.surface(
        "brazier",
        camera,
        (A, 1),
        relief=0.402,
        center=0.5,
        mode=1,
        light=0.065 + 0.37 * arc + 0.55 * release,
        focus=0.58 - 0.19 * up,
        blur=2.42,
        edge=0.76 * arc,
    )
    film_layer(e, "smoke", 65 + (f - 144) * 0.63, (-0.32, -0.175, 2.38, 1.57), 0.53, (0.87, 0.835, 0.795))
    bokeh(e, f, 76, 0.48, 78, y0=-0.176)
    sparks(e, f, 164, 0.62, 51, y0=0.344, spd=0.89)
    a = clamp((f - 147) / 33.0)
    end = 0.053 - 0.706 * (1.0 - a**1.94) - bounce
    spin = -0.6 + 0.82 * arc + 0.038 * sin((f - 180) * 0.97) * impact
    m = camera @ mat(
        x=-0.015 + 0.018 * arc,
        y=end,
        z=-0.012 + 0.012 * arc,
        s=0.805,
        rx=spin,
        ry=-0.19 + 0.186 * arc,
        rz=0.006 - 0.163 * up,
    )
    # Contact shadows move from the hot core onto the rails.
    e.fx(CONTACT, alpha=sm(156, 181, f))
    flare = sm(177, 206, f)
    if f > 181:
        film_layer(
            e,
            "flame",
            6.0 + (f - 181) * 0.81,
            (0.023, 0.68 - 0.433 * flare, 1.83, 1.04),
            0.825 * flare,
            (1.1, 1.01, 0.91),
            kind=2,
        )
    rack(
        e,
        m,
        2.0 * t - 1.0,
        heat=0.42 + 0.36 * arc + 0.235 * flare,
        grade=0.938 + 0.107 * flare,
        shine=0.85 + 0.11 * flare,
        focus=0.092,
        amount=1.5,
    )
    if f > 177:
        burst(e, f, 179.0, (0.652, 0.123, 0.011), 0.42, 0.90, 452, 97)
        burst(e, f, 179.6, (-0.635, 0.129, 0.013), 0.4, 0.83, 517, 74)
        burst(e, f, 182, (-0.01, 0.207, 0.22), 0.83, 0.91, 238, 124)
        film_layer(
            e,
            "lick",
            22 + (f - 180) * 0.76,
            (-0.341, 0.582 - 0.238 * flare, 1.27, 0.47 + 0.37 * flare),
            0.664 * flare,
            (1.23, 0.78, 0.512),
            kind=2,
        )
        film_layer(
            e,
            "flare",
            8 + (f - 181) * 0.84,
            (0.27, 0.69 - 0.254 * flare, 1.44, 0.925),
            0.592 * flare,
            (0.99, 0.78, 0.57),
            kind=2,
        )
        film_layer(
            e,
            "smoke",
            168 + (f - 180) * 0.96,
            (-0.17, 0.09, 2.03, 1.24),
            0.467 * flare,
            (0.967, 0.855, 0.766),
        )
    stars(e, 0.773, 0.091, impact * 0.71, True)
    whip(e, 0.024 * up, y=-0.037 * bell(f, 175, 3.1) + 0.016 * release, zoom=0.115 * sm(209, 216, f))


def dripping(e, f):
    # First follow the bead out of the rendered fat, then rack focus to the coal.
    t = clamp((f - 216) / 120.0)
    j = sm(216, 279, f)
    h = sm(250, 277, f)
    l = sm(276, 303, f)
    p = sm(286, 323, f)
    peak = sm(318, 336, f)
    e.surface(
        "char",
        mat(x=-0.12 + 0.12 * t, y=0.396 - 0.085 * h, s=1.27 + 0.085 * t),
        (A, 1),
        relief=0.25,
        center=0.37,
        mode=1,
        light=0.37 + l * 0.92,
        focus=0.19 + h * 0.07,
        blur=2.95,
        edge=2.9 - 1.38 * h,
    )
    film_layer(e, "smoke", 15 + (f - 216) * 0.64, (0.0, 0.0, 2.1, 1.31), 0.38, (0.89, 0.88, 0.94))
    bokeh(e, f, 63, 0.71, 71, y0=0.083)
    sparks(e, f, 118, 0.68, 81, y0=0.48, spd=0.77)
    if l > 0:
        film_layer(
            e,
            "flame",
            4 + 1.18 * (f - 276),
            (0.12, 0.681 - 0.57 * l, 2.35, 1.48),
            0.807 * l,
            tint=(1.33, 1.17, 0.69),
            kind=2,
        )
    # Match the origin to a fixed vertex on the actual middle piece.
    scale = 2.54 - 0.755 * j - 0.15 * l + 0.14 * peak
    m = mat(
        0.053 - 0.151 * t,
        -0.183 * scale - 0.069 - 0.057 * h + 0.137 * l,
        0.0,
        s=scale,
        rx=0.192 + 0.11 * t,
        ry=-0.098 + 0.16 * t,
        rz=-0.057 + 0.075 * t,
    )
    rack(
        e,
        m,
        t * 1.65 - 0.74,
        0.57 + 0.39 * l,
        grade=0.966 + 0.086 * l,
        shine=0.974,
        focus=0.234,
        amount=2.36 + 3.5 * h,
    )

    def pin(i, off):
        k = OBJECTS[i]
        obj = local_pose(i, SKEW_X[i], k)
        pts = pork_mesh(k, 47)[0][:, :3]
        loc = pts @ obj[:3, :3].T + obj[:3, 3]
        pt = loc[
            np.argmax(
                loc[:, 1]
                - 0.29 * loc[:, 2]
                - 2.85 * np.abs(loc[:, 0] - SKEW_X[i] - off)
                - 0.69 * np.abs(loc[:, 2] - 0.026)
            )
        ]
        return proj(m, pt)

    hit = (0.004, 0.308)

    def bead(i, off, st, wait, life, r, slant):
        v = clamp((f - st - wait) / life)
        w = sm(st, st + wait, f)
        a = pin(i, off)
        s = f - st - wait
        y0 = a[1] + r * (-0.3 + 1.02 * w)
        y = y0 + (hit[1] - y0) * v * v
        x = a[0] + slant * v
        rv = r * (0.33 + 0.689 * w - 0.053 * v)
        if -1.0 < s < 10.0:
            rr = 0.51 * r * (1.0 - sm(-1.0, 6.0, s))
            drop(e, (a[0], a[1] + 0.004), rr, 1.28, 0.49, 0.91)
        drop(
            e,
            (x, y),
            rv,
            1.0 + 0.79 * bell(s, 0, 3.01) + 0.188 * w,
            0.15 + 0.75 * bell(s, 0, 3.84),
            sm(st, st + 6.0, f) * (1.0 - sm(life - 1.0, life + 0.5, s)),
            tilt=0.012 + slant * v,
        )
        return x

    x = bead(2, 0.028, 216.0, 35.0, 25.0, 0.0355, 0.009)
    bead(1, 0.091, 226.0, 34.0, 23.0, 0.016, -0.014)
    bead(3, -0.083, 236.0, 27.0, 21.0, 0.014, 0.016)
    if f > 252:
        bead(2, 0.029, 252.0, 15.0, 17.0, 0.0092, 0.022)
    if f > 274:
        burst(e, f, 275.7, (x, hit[1], 0), 0.941, 1.37, 18, 224)
        burst(e, f, 282.0, (-0.369, 0.289, 0.12), 0.66, 1.04, 107, 96)
        burst(e, f, 286.0, (0.421, 0.27, 0.01), 0.78, 1.15, 174, 112)
        film_layer(
            e,
            "lick",
            0.844 * (f - 274) + 17,
            (0.01, 0.583 - 0.351 * l - 0.31 * p, 1.41 + 1.4 * p, 0.372 + 0.753 * l + 0.568 * p),
            1.157 * sm(274, 296, f),
            (1.25, 0.895, 0.54),
            kind=2,
        )
        film_layer(
            e,
            "flare",
            0.85 * (f - 274) + 14,
            (-0.01, 0.65 - 0.49 * p - 0.19 * peak, 2.09 + 0.64 * peak, 0.984 + 0.51 * p + 0.855 * peak),
            (0.51 + 1.25 * peak) * p,
            (1.1, 1.02, 0.889),
            kind=2,
        )
        if f > 315:
            film_layer(
                e,
                "flame",
                30 + (f - 315) * 1.25,
                (0.0, 0.265 - 0.47 * peak, 2.53, 1.73),
                peak * 1.47,
                kind=2,
            )
    film_layer(
        e, "smoke", 112 + 0.65 * (f - 216), (0.095, 0.13, 2.03, 1.07), 0.165 + 0.15 * p, (1.0, 0.89, 0.812)
    )
    whip(e, 0.005 * p, -0.043 * peak, zoom=0.095 * peak + 0.106 * (1.0 - sm(216, 224, f)))


def handoff(e, f):
    t = clamp((f - 336) / 144)
    twist = sm(350, 422, f)
    rush = sm(464, 481, f)
    track = sm(361, 475, f)
    reveal = sm(336, 347, f)
    # The camera follows one bar. The grip contacts that same bar throughout the roll.
    origin = 1.148 - 0.071 * twist - 1.482 * track
    theta = 0.042 + 0.295 * twist + 0.711 * sm(379, 427, f) + 0.57 * sm(395, 465, f)
    zrot = 0.114 - 0.152 * sm(336, 433, f) - 0.115 * sm(449, 479, f)
    yrot = -0.132 + 0.203 * sm(336, 406, f) + 0.111 * track
    s = 1.882 + 0.267 * sm(336, 381, f) - 0.118 * track - 0.339 * rush
    M = mat(-0.036 + 0.075 * t, -0.006 + 0.037 * sin(t * 4.37), 0.0, s, rx=0.0, ry=yrot, rz=zrot) @ mat(
        -origin, 0.0, 0.0, 1.0, rx=theta
    )
    e.surface(
        "char",
        mat(0.18 - 0.32 * t, 0.411 - 0.032 * t, -0.68, 1.71, rz=-0.063 + 0.09 * t),
        (A, 1),
        0.36,
        0.51,
        mode=1,
        light=0.11 + 0.54 * twist,
        edge=4.8,
        tint=(0.91, 0.714, 0.604),
    )
    bokeh(e, f, 123, 0.78, 39, y0=-0.055)
    sparks(e, f, 167, 0.79, 68, y0=0.45, spd=0.73, z0=-0.31)
    film_layer(e, "smoke", 12 + 0.636 * (f - 336), (-0.16, -0.114, 2.31, 1.43), 0.67, (0.731, 0.768, 0.84))
    if f < 405:
        G = M @ mat(1.423, 0, 0.0, 0.758) @ mat(-0.295, -0.014, 0.0)
        e.surface(
            "pinch",
            G,
            (A, 1),
            0.51,
            0.864,
            mode=11,
            detail=1.74,
            light=0.278 + twist * 0.44,
            focus=0.909,
            blur=5.65,
            edge=0.01 + 1.44 * sm(376, 398, f),
        )
    rack(
        e,
        M,
        -0.43 + t * 1.4,
        0.51 + 0.251 * twist,
        grade=0.961 + 0.097 * twist,
        shine=0.951,
        focus=0.02 + 0.322 * sm(374, 413, f),
        amount=3.17,
        handle=1.397,
    )
    if f < 350:
        film_layer(e, "flare", 44 + (f - 336), (0.05, 0.33, 2.45, 1.68), 1.19 * (1 - reveal), kind=2)
    film_layer(
        e,
        "smoke",
        116 + 0.59 * (f - 336),
        (0.13, 0.096, 2.09, 1.15),
        0.38 + 0.319 * bell(f, 403, 19),
        (0.871, 0.841, 0.799),
    )
    film_layer(e, "smoke", 8 + 0.42 * (f - 336), (-0.435, -0.041, 2.20, 1.69), 0.195, (0.78, 0.834, 0.831))
    sparks(e, f, 65, 0.55, 369, y0=0.57, spd=1.12, z0=0.391)
    stars(e, -0.255 + 0.027 * (f - 358), -0.01, 0.79 * bell(f, 361, 3.8), True)
    whip(e, 0.012 * bell(f, 405, 17) + 0.284 * rush, -0.064 * rush, 0.117 * rush, 0.064 * rush)


def flame_lines(e, f):
    # Parameterise the original 3D helices on this longer physical move.
    v = 220.0 + (f - 480) * 0.625
    e.frame = v
    t = clamp((v - 220) / 90.0)
    jump = 1 - sm(220, 232, v)
    pop = sm(281, 302, v)
    swish = sm(299, 311, v)
    e.surface(
        "char",
        mat(-0.105 + 0.22 * t, 0.448 - 0.108 * t, -0.83, 1.62, rz=0.194 - 0.293 * t),
        (A, 1),
        mode=1,
        center=0.5,
        relief=0.3,
        edge=4.84,
        light=0.23,
        tint=(0.83, 0.732, 0.593),
    )
    film_layer(e, "smoke", 41 + (f - 480) * 0.55, (-0.14, -0.18, 2.43, 1.22), 0.55, (0.916, 0.932, 1.0))
    film_layer(
        e, "lick", 27 + (f - 480) * 0.401, (0.37, 0.54, 2.11, 0.842), 0.38, (1.0, 0.63, 0.33), kind=2
    )
    bokeh(e, f, 89, 0.67, y0=-0.02)
    sparks(e, f, 158, 0.788, 253, y0=0.46, spd=1.01)
    M = hotmat(v)
    # The meat continues its rotation inside the helix.
    rack(
        e,
        M @ mat(rx=1.44 + 0.57 * sm(220, 285, v) + 0.28 * pop),
        1.25 * t - 0.42,
        0.64 + 0.21 * sin(t * pi),
        grade=0.971,
        shine=1.018,
        focus=0.093,
        amount=1.567,
    )
    if not e.clean:
        ribbons(e, v, M)
        shed(e, v, M)
    film_layer(e, "smoke", 116 + (f - 480) * 0.76, (0.57, -0.04, 2.34, 1.35), 0.244, (1.0, 0.883, 0.731))
    sparks(e, f, 52, 0.795, 119, y0=0.57, spd=1.1, z0=0.716)
    whip(
        e,
        0.252 * jump + 0.075 * swish,
        -0.055 * jump - 0.012 * swish,
        0.103 * jump + 0.047 * swish,
        0.061 * swish,
    )
    e.frame = f


def shared_wipes(e, f):
    if 132 < f < 158:
        e.fx(EMBERS, when=144.0)
    if 600 < f < 646:
        v = 310.0 + (f - 624) * 0.788
        e.frame = v
        particle_wipe(e, v)
        e.frame = f
