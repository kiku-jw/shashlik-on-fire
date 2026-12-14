"""Fresh and grilled concentric onion layers with thin translucent rims."""

from functools import lru_cache
from math import cos, pi, sin

import cv2 as cv
import numpy as np

from glcore import grid_indices, mat
from kitchen import meshrender, signpow, unit6

ONIONV = """
in vec3 pos;
in vec3 norm;
in vec2 uv0;
in vec2 local,atlas;
uniform mat4 M;
out vec3 normal,point;
out vec2 st,edge,albedo;
void main(){
 point=(M*vec4(pos,1.)).xyz;
 normal=mat3(M)*norm;
 st=uv0; edge=local;albedo=atlas;
 gl_Position=project(point);
}"""
ONIONF = """
in vec3 normal,point;
in vec2 st,edge,albedo;
uniform float v,brightness,cooked,focus,soft;
uniform sampler2D tex;
out vec4 frag;
void main(){
 vec3 N=normalize(normal),V=normalize(vec3(0,0,L)-point);
 vec3 K=normalize(vec3(-.45,-.72,.63));
 vec3 fill=normalize(vec3(.78,.33,-.33));
 N=faceforward(N,-V,N);
 float fres=pow(1.-abs(dot(N,V)),2.6);
 vec2 uv=vec2(.240,.505)+vec2(.214,.425)*vec2(cos(st.x),sin(st.x))*(1.+.041*edge.x);
 vec3 use1=textureLod(tex,albedo,.12+min(soft,3.81)).rgb;
 float value=dot(use1,vec3(.47,.36,.17));
 float rib=fbm(vec2(st.x*73.,st.y*1.3)+vec2(v,.73));
 float skin=ss(-.6,.8,edge.x);
 vec3 c=mix(vec3(.984,.853,.699),vec3(.473,.045,.172),skin);
 c=mix(c,vec3(.784,.14,.413),.61*gaus((edge.x-.73)/.24));
 c+=.062*(rib-.45)+.21*gaus((edge.x+.67)*9.);
 float pulse=fbm(vec2(st.x*138.3,st.y*3.6));
 float cells=fbm(vec2(st.x*61.37,.74*st.y+sin(st.x*4.)));
 vec3 tint=use1*vec3(1.025,.934,.872)+vec3(.05,.021,.023);
 float streak=gaus((cells-.56)*17.);
 float chalk=gaus((edge.x+.41)*5.3)*.13;
 c=mix(c,tint,.771*ss(.07,.203,value));
 c+=.08*(cells-.5)+.068*(pulse-.4)+chalk-.022*streak;
 c*=.91+.21*fbm(vec2(st.x*7.6,1.24*edge.x));
 c+=vec3(.4,.202,.23)*ss(.63,.84,pulse)*max(0.,.8-edge.y);
 float wet=.17;
 if(cooked>.1){
   float toast=ss(.33,.69,rib+.14*edge.x);
   c=mix(vec3(.899,.677,.376),vec3(.235,.078,.029),toast);
   c*=.86+.17*noise(vec2(st.x*31.,st.y*2.2));
   wet=.17;
 }
 c*=.64+.39*max(0.,dot(N,K))+.22*max(0.,dot(N,fill));
 c+=vec3(.91,.58,.34)*(.34*fres+wet*ss(.32,.87,dot(N,fill)));
 c+=vec3(1.08,1.,.95)*(.36*pow(max(dot(N,normalize(V+K)),0.),39.)+.05*gaus((edge.y-.6)*6.));
 c+=.08*ss(.72,.86,rib);
 if(cooked<.1){
   c+=vec3(.23,.21,.18)*gaus((dot(N,vec3(-.46,.34,.71))-.21+.07*(pulse-.4))/.036);
   c*=.923+.115*ss(.20,.59,abs(edge.y));
   c+=.15*ss(.68,.83,value)*pow(max(0.,N.z),.61);
   c*=.87+.14*ss(.48,-.15,point.y);
 }
 frag=vec4((c+.043*vec3(.77,.19,.11))*brightness,1.);
}
"""


@lru_cache(maxsize=52)
def scanbulb(n):
    # Find the inner and outer radii of the photographed ring along each vertex ray.
    u = np.linspace(0, 2 * pi, n)[:, None]
    r = np.arange(257.0, 435.0)[None, :]
    img = cv.imread("assets/garnish.png")
    h, w = img.shape[:2]
    x, y = 0.242 * w, 0.505 * h
    a = (x + r * np.cos(u)).astype(int)
    b = np.clip((y + r * np.sin(u)).astype(int), 0, h - 1)
    hit = img[b, a].max(axis=-1) > 38
    r0 = np.argmax(hit, axis=1) + 257.0
    r1 = 434.0 - np.argmax(hit[:, ::-1], axis=1)
    return r0[:, None], r1[:, None], x, y, w, h


@lru_cache(maxsize=52)
def onion_curve(k, grilled, quality):
    n, m = (479, 42) if quality else (109, 17)
    t = np.linspace(0, 2 * pi, n)[:, None]
    a = np.linspace(0, 2 * pi, m)[None, :]
    j = 1.33 * k
    r = 1.0 + 0.057 * np.sin(t * 2 + j) + 0.031 * np.cos(t * 3 - j) + 0.015 * np.cos(t * 5 - 0.52 * j)
    x, y = np.cos(t), np.sin(t)
    thick = (0.078 + 0.014 * np.sin(t * 4.0 + j)) * (1.22 if grilled else 1.084)
    zoff = 0.054 * np.sin(2 * t + 1.6 * j) + 0.027 * np.sin(t * 4.0 - 0.5 * j)
    if grilled:
        zoff += 0.064 * np.cos(t * 3 + 1.0)
    curve = 0.46 if grilled else 0.48
    h1 = signpow(np.cos(a), curve)
    h2 = signpow(np.sin(a), curve)
    p = np.stack(
        np.broadcast_arrays(
            x * (r + thick * h1),
            (0.937 + 0.055 * cos(k)) * y * (r + thick * h1),
            (0.104 if grilled else 0.115) * h2 + zoff,
        ),
        axis=-1,
    )
    norm = unit6(
        np.stack(
            np.broadcast_arrays(
                x * signpow(np.cos(a), 2.0 - curve),
                y * signpow(np.cos(a), 2.0 - curve),
                0.663 * signpow(np.sin(a), 2.0 - curve),
            ),
            axis=-1,
        )
    )
    r0, r1, xx, yy, w, h = scanbulb(n)
    if not grilled:
        grain = (r1 - r0) / 65.0 - 1.0
        p[..., 2] *= 0.91 + 0.24 * grain
        p[..., 0] *= 0.943 + 0.057 * r1 / 395.0
        p[..., 1] *= 0.943 + 0.057 * r1 / 395.0
    blend = 0.088 + 0.818 * (h1 * 0.5 + 0.5) - 0.061 * h2 + 0.03 * np.sin(t * 5)
    rr = r0 + (r1 - r0) * np.clip(blend, 0.055, 0.978)
    coords = np.stack(np.broadcast_arrays(t, a, h1, h2, (xx + rr * x) / w, (yy + rr * y) / h), axis=-1)
    return np.concatenate([p, norm, coords], axis=-1), grid_indices(m, n)


def ring(e, M, k=0, grilled=False, gain=1.0, sharp=False, soft=0.0):
    key = (k, grilled, sharp)
    meshrender(
        e,
        ("onion", key),
        ONIONV,
        ONIONF,
        onion_curve(*key),
        ["3f 3f 2f 2f 2f", "pos", "norm", "uv0", "local", "atlas"],
        ["garnish"],
        depth=True,
        M=M,
        v=float(k),
        brightness=gain,
        cooked=float(grilled),
        soft=soft,
    )


def spacer(e, M, x, k, bright=1.0):
    tilt = 0.155 * sin(3.0 * k + 0.51)
    for i, r in enumerate([0.135, 0.114, 0.096]):
        q = mat(
            x=x + 0.003 * i,
            y=0.013 + 0.004 * i,
            z=0.006 * i,
            rx=k * 1.88,
            ry=pi * 0.5 + 0.13,
            rz=tilt,
            s=r,
            sz=0.149,
        )
        ring(e, M @ q, k + i, True, bright * (1.0 - i * 0.092))
