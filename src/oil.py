"""Pinpricks of juice thrown from the contact patch, then absorbed by the bread."""

import moderngl as gl
import numpy as np

from fx import rand
from glcore import GLSL

DROP_V = """
in vec3 center,albedo;
in vec2 radius;
in float brightness;
out vec2 uv0;
out vec3 rgb;
out float z;
out float power;
void main(){
 int i=gl_VertexID%6;
 vec2 v=vec2(i==1||i==4||i==5?1.:-1.,i>=2&&i<=4?1.:-1.);
 vec3 p=center+vec3(v*radius,0.);
 gl_Position=project(p);
 uv0=v;
 z=center.z;
 rgb=albedo;
 power=brightness;
}
"""
DROP_F = """
in vec2 uv0;
in vec3 rgb;
in float z,power;
out vec4 frag;
void main(){
 float d=length(uv0);
 if(d>1.)discard;
 float g=gaus(length(uv0+vec2(.257,.347))/.347);
 float a=gaus((d-.717)/.17);
 float fres=.5+.32*uv0.x+.152*uv0.y;
 vec3 c=rgb*(.68+.516*a*fres)+vec3(1.,.821,.573)*(g*1.27+a*.42*ss(.25,.94,uv0.x))*power;
 frag=vec4(c,z);
}
"""


def oil(e, f, cam, mag):
    if not 1035.0 < f < 1079.0:
        return
    n = 32
    v = rand(333149, n)
    t = f - 1035.25 - v[6] * 3.0
    slide = np.where(v[0] < 0.428, -1.0, 1.0)
    splash = slide * (0.007 + 0.0092 * v[1])
    vy = 0.004 + 0.016 * v[3]
    life = vy / 0.00089
    d = np.maximum(0.0, np.minimum(t, life))
    x = -0.033 + slide * (0.104 + 0.081 * v[5]) + d * splash
    z = 0.181 + 0.029 * v[8] + 0.004 * d * v[2]
    y = 0.283 - 0.08 * x - 0.043 * (abs(x) - 0.12) + 0.46 * (z - 0.225) - vy * d + 0.00089 * d * d
    k = np.clip(t - life, 0.0, 15.0)
    x += splash * 0.23 * k / (1.0 + 0.23 * k)
    z += 0.0013 * k
    y += 0.0006 * k
    c = (cam @ np.vstack((x, y, z, np.ones(n))))[:3].T
    valid = (t > 0) & (t < life + 12.0)
    if not np.any(valid):
        return
    r = mag * (0.00061 + 0.00282 * v[4] ** 2) * (1.0 - k * 0.072)
    radius = np.c_[r * (1.0 + 0.041 * k), r * (1.0 - 0.032 * k)]
    brown = np.array([0.84, 0.45, 0.185]) * (0.43 + 0.49 * v[7, None].T)
    glint = (0.76 + 0.61 * v[9]) * (0.58 + 0.42 * np.sin(6.1 * v[0] + d * 0.383)) * (1.0 - k * 0.074)
    data = np.ascontiguousarray(np.c_[c, brown, radius, glint][valid], "f4")
    key = "microdots"
    if key not in e.vbos:
        p = e.ctx.program(vertex_shader=GLSL + DROP_V, fragment_shader=GLSL + DROP_F)
        b = e.ctx.buffer(reserve=131072, dynamic=True)
        va = e.ctx.vertex_array(p, [(b, "3f 3f 2f 1f /i", "center", "albedo", "radius", "brightness")])
        e.vbos[key] = p, b, va
    p, b, va = e.vbos[key]
    b.orphan()
    b.write(data.tobytes())
    e.state("", True)
    e.bind(p)
    va.render(gl.TRIANGLES, vertices=6, instances=len(data))
