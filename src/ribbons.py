from math import pi

import moderngl as gl
import numpy as np

from fx import dots, rand
from glcore import bell, clamp, mat, out, sm


def hotmat(f):
    t = clamp((f - 220) / 90.0)
    u = out((f - 220) / 35)
    s = sm(255, 296, f)
    j = sm(283, 312, f)
    return mat(
        0.32 * (1 - u) + 0.064 - 0.122 * t,
        0.047 * (1 - u) + 0.017 - 0.028 * t,
        0.028 - 0.069 * u + 0.099 * s + 0.27 * j,
        1.30 - 0.348 * u + 0.075 * s + 0.18 * j,
        rx=0.13 - 0.29 * t,
        ry=-0.31 + 0.48 * t,
        rz=0.19 - 0.338 * u + 0.197 * s + 0.17 * j,
    )


def strand(q, t, k, delta=0.0):
    # A helical sweep through the grill, with a loose filament and a following tail.
    p = q * 2.0 - 1.0
    w = (t - 219) * 0.069
    curve = 0.15 * np.sin(q * 8.0 - w) * np.sin(q * pi) + 0.17 * np.cos(q * 14 + w)
    theta = 2.0 * pi * (q * 2.42 + 0.13) + curve - w + 0.3 * np.sin(w * 0.76)
    r = 0.296 + 0.016 * np.sin(13.0 * q + w) + 0.033 * np.sin(q * pi) ** 2
    if k == 1:
        theta = theta - 0.24 + 0.18 * np.sin(8 * q + w)
        r = r + 0.028 * np.cos(11 * q - 1.17 * w) + 0.024
    if k == 2:
        theta = theta + 0.54 + 0.29 * np.sin(9 * q - w + 0.4)
        r = r - 0.028 + 0.019 * np.cos(12 * q + 0.66 * w)
    rad = np.clip((t - 277 - p * 3.5) / 12, 0.0, 1.0)
    r += rad * rad * 0.043
    r += 0.017 * delta * np.sin(7 * q + w)
    x = 1.083 * p + 0.043 * delta
    y = (r + 0.006) * np.sin(theta) + 0.009 * np.cos(theta * 2.0 + w)
    z = 1.05 * r * np.cos(theta) + 0.018
    return np.stack(np.broadcast_arrays(x, y, z), -1)


RIBV = """
uniform mat4 M;
in vec3 pos;
in vec2 uv0;
out vec2 co;
out float dep;
void main(){
 vec3 p=(M*vec4(pos,1.)).xyz;
 dep=p.z;co=uv0;gl_Position=project(p);
}"""
RIBF = """
in vec2 co;
in float dep;
uniform float j;
uniform float head,tear;
out vec4 frag;
void main(){
 float u=co.x,b=co.y;
 float w=abs(b);
 float rip=fbm(vec2(u*112.-f*.02,b*1.8+f*.016));
 float k=ss(0.,.10,u)*ss(1.,.91,u)*ss(head,head-.061,u);
 k*=ss(tear-.026,tear+.014,u+.078*(rip-.45));
 float texture1=.64+.36*noise(vec2(u*49.+f*.097,b*28.));
 float width=max(.064,fwidth(b)*.53);
 float core=gaus((b+.12+.023*sin(47.*u+f*.22))/width)*min(1.,.073/width);
 float rw=max(.035,fwidth(b)*.63);
 float rim=(gaus((b-.23)/rw)*.56+gaus((b+.26)/rw)*.43)*min(1.,.036/rw);
 float flow=.45*gaus(b*3.3)*texture1+.13*gaus(b*1.9);
 float flare=gaus((u-head+.048)*33.);
 float flick=.83+.21*sin(f*.18-u*23.+b*1.6);
 vec3 col=vec3(1.14,.095,.013)*flow+vec3(1.45,.38,.042)*core+vec3(1.21,.135,.019)*rim;
 col+=vec3(1.,.54,.16)*flare*gaus(b*4.)*1.15+vec3(.18,.023,.003)*gaus(1.9*w);
 col*=mix(1.,.64,j)*flick*(.66+.34*ss(-.2,.34,dep));
 frag=vec4(col*k*ss(1.,.85,w),0.);
}
"""


def ribbons(e, f, M):
    for k in [2, 1, 0]:
        q = np.repeat(np.linspace(0.0, 1.0, 516, dtype="f4"), 2)
        r = np.tile(np.array([-1.0, 1.0], "f4"), 516)
        a = sm(220 + k * 4, 252 + k * 6, f) * 1.14 - 0.018
        b = (f - 281.0 - k * 0.52) / 11.8
        if a < 0.01 or b > 1.1:
            continue
        mul = [1.0, 0.52, 0.38][k]
        delta = mul * r * (0.85 + 0.38 * np.sin(q * 19 + f * 0.093))
        xyz = strand(q, f, k, delta)
        data = np.column_stack((xyz, q, r)).astype("f4")
        e.live(
            "ribbon",
            RIBV,
            RIBF,
            data,
            "3f 2f",
            ["pos", "uv0"],
            [],
            blend="add",
            depth=True,
            mode=gl.TRIANGLE_STRIP,
            M=M,
            j=[0.0, 0.78, 1.0][k],
            head=a,
            tear=b,
        )
        if 0.025 < a < 1.015:
            loc = strand(np.array([a - 0.028]), f, k)[0]
            val = (M @ np.array([*loc, 1.0]))[:3]
            dots(
                e,
                val[0],
                val[1],
                val[2] + 0.006,
                0.004,
                0.0,
                0.014,
                0.004,
                (2.2, 0.9, 0.22),
                1.05 * mul,
                True,
            )


def shed(e, f, M):
    if f < 277 or f > 321:
        return
    for k, num in enumerate([894, 416, 318]):
        v = rand(175 + k, num)
        q = v[1]
        birth = 281.0 + q * 11.8 + k * 0.52 + v[0] * 3.5 - 1.75
        age = np.clip((f - birth) / 24, 0.0, 1.42)
        loc = strand(q, birth, k, (v[5] - 0.5) * 0.9)
        local = (loc @ M[:3, :3].T) + M[:3, 3]
        speed = np.stack(
            (0.93 * (v[3] - 0.31) + 0.16, 1.05 * (v[4] - 0.52) - 0.1, 0.42 + 2.14 * v[6]), axis=-1
        )
        speed[:, :2] += local[:, :2] * 0.41
        pos = local + age[:, None] * speed
        pos[:, 1] += 0.136 * age**2
        energy = (
            np.clip(age * 10, 0, 1)
            * np.clip((1.0 - age * (0.82 + v[11] * 0.76)) * 2.9, 0, 1)
            * (0.55 + v[7] * 1.27)
        )
        r = 0.00077 + 0.003 * v[8] ** 2 + 0.0019 * age**3
        blur = 0.00029 + 0.0056 * age * v[9] ** 1.5
        length = (0.0025 + 0.014 * age) * (0.35 + v[14]) / (np.maximum(0.42, 1.0 - pos[:, 2] * 0.22))
        colors = np.column_stack((1.48 + v[10] * 0.7, 0.19 + v[5] * 0.57, 0.023 + 0.18 * v[7] ** 3))
        dots(e, *pos.T, speed[:, 0] * length, speed[:, 1] * length, r, blur, colors, energy, True)


def scatter(e, f):
    if not 294 < f < 328:
        return
    v = rand(801, 1480)
    u = (f - 309.5) / 9.0
    a = u + (v[2] - 0.5) * 1.74
    x = a + (0.5 - v[3]) * 0.22
    y = (v[4] - 0.5) * 1.46 - 0.22 * a
    z = (v[6] - 0.34) * 1.15
    r = 0.0007 + 0.004 * v[5] ** 3 + 0.017 * (v[7] ** 18.0)
    dx = r * (1.7 + v[1] * 3.0) + 0.016 * v[9] ** 2
    blur = 0.00055 + 0.012 * v[10] ** 2
    en = bell(f, 309.8, 6.55) * np.clip(1.15 - np.abs(a) * 0.78, 0.0, 1.0) * (1.45 + 0.63 * v[8])
    rgb = np.column_stack((2.16 + v[13], 0.41 + 0.61 * v[1], 0.045 + v[15] ** 3 * 0.36))
    dots(e, x, y, z, dx, -dx * 0.22, r, blur, rgb, en)


GLOW = """
void main(){
 vec2 d=P;float u=(f-309.5)*.131;
 float a=gaus((d.x-d.y*.4-u)*2.65);
 float n=fbm(d*vec2(9.,18.)-vec2(u*2.5,0.));
 vec3 c=texture(tex,uv).rgb;
 float k=gaus((f-310.)/5.);
 frag=vec4(c*(1.-k*.47)+vec3(1.48,.28,.026)*k*(a*.87+.54)*(.42+n),1.);
}
"""


def particle_wipe(e, f):
    if 294 < f < 328:
        e.fx(GLOW)
        scatter(e, f)
