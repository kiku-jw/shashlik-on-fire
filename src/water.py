"""Thin droplets with per-pixel refraction, softbox reflection and foreground caustics."""

from math import cos, sin

import numpy as np

from glcore import COPY, A

DV = """
in vec2 center;
in vec2 radius;
in vec2 turn;
in vec3 props;
out vec2 ray;
out vec2 local;
flat out vec3 matl;
flat out vec2 base,r,cs;
void main(){
 int i=gl_VertexID%6;
 vec2 xy=vec2(i==1||i==4||i==5?1.:-1.,i>=2&&i<=4?1.:-1.);
 local=xy*1.36;
 vec2 pt=center+mat2(turn,vec2(-turn.y,turn.x))*(local*radius);
 gl_Position=project(vec3(pt,0.));
 base=center;matl=props;r=radius;cs=turn;ray=pt;
}
"""
DF = """
in vec2 local;
in vec2 ray;
flat in vec2 base,r,cs;
flat in vec3 matl;
uniform sampler2D tex;
uniform sampler2D tex1;
out vec4 frag;
void main(){
 vec2 p=local;
 float squeeze=matl.y;
 p.x*=1.-squeeze*(p.y-.041)*.583;
 p.x+=.037*p.y*p.y*sin(base.y*31.+p.y);
 float rr=length(p);
 if(rr>1.34)discard;
 float cap=sqrt(max(.0001,1.-rr*rr));
 mat2 R=mat2(cs,vec2(-cs.y,cs.x));
 vec2 dir=R*vec2(p.x,p.y*r.x/r.y);
 vec3 N=normalize(vec3(dir,cap));
 vec3 normal=normalize(mix(vec3(0.,0.,1.),N,mix(.71,1.,matl.z)));
 float fres=.043+.92*pow(1.-abs(normal.z),3.1);
 vec3 view=normalize(vec3(-ray*.15,1.));
 vec3 inside=refract(-view,normal,.734);
 vec3 V=reflect(-view,normal);
 vec2 xy=ray+inside.xy*(r.y*.53+r.x*.7)*(.43+matl.z*.8)*(.88+.62*cap);
 vec3 original=texture(tex,.5+ray/WH).rgb;
 vec3 bent=texture(tex,.5+xy/WH).rgb;
 bent.r=texture(tex,.5+(xy+.017*r.x*inside.xy)/WH).r;
 bent.b=texture(tex,.5+(xy-.019*r.x*inside.xy)/WH).b;
 float perimeter=gaus((rr-.899)/.088);
 vec3 env=textureLod(tex1,.5-.41*V.xy,3.+.52*matl.z).rgb;
 vec3 response=vec3(.026,.02,.023)+env*.541;
 response+=vec3(.85,.943,1.02)*gaus((V.y+.46+.293*V.x)/.109)*ss(.86,-.69,V.x);
 response+=vec3(.816,.39,.166)*ss(.01,.926,V.y)*.27;
 vec3 col=mix(bent*vec3(1.002,.974,.936),response,.068+fres*.98);
 float gl=gaus((V.y+.706-.15*V.x)/.135)*gaus((V.x+.274)/.239);
 float pin=gaus((V.y+.717)/.133)*gaus((V.x+.52)/.083);
 float strip=gaus((V.y+.329+.132*V.x)/.088)*gaus((V.x+.66)/.3);
 float source=ss(.215,.067,abs(V.x-.803+.21*V.y))*ss(.44,.02,abs(V.y+.31))*ss(-.33,.4,V.z);
 float caustic=gaus((length((p-vec2(.16,.045))*vec2(1.04,1.03))-.741)/.091)*ss(.263,.78,p.y);
 col*=1.-.31*perimeter;
 col+=vec3(1.19,1.137,.976)*(.68*gl+.87*pin+.56*strip+.39*source);
 col+=vec3(.9,.568,.29)*caustic*.58+vec3(.62,.612,.58)*gaus((rr-.954)/.039)*ss(-.28,.55,-dir.x);
 col+=vec3(.934,.861,.78)*.46*gaus((length((p+vec2(.15,.042))*vec2(.95,1.03))-.83)/.034)*ss(.21,.84,-p.y);
 float shade=gaus((length(p-vec2(.119,.182))-.753)/.225)*.32;
 float coverage=ss(1.012,.967,rr);
 float intensity=matl.x;
 vec3 result=mix(original*(1.-shade),col,coverage);
 frag=vec4(result,intensity);
}
"""


def wet(e, drops):
    if len(drops) < 1:
        return
    rows = []
    for x, y, rx, ry, a, b, t, s in drops:
        if rx < 0.00042 or b < 0.002 or abs(x) > A * 0.51 + rx * 1.5 or abs(y) > 0.52 + ry * 1.5:
            continue
        rows.append([x, y, rx, ry, cos(a), sin(a), b, t, s])
    if not rows:
        return
    prev = e.cur
    e.target("b" if prev == "a" else "a")
    e.screen(COPY, [prev], gain=1.0)
    verts = np.repeat(np.asarray(rows, "f4"), 6, axis=0)
    e.live(
        "wet",
        DV,
        DF,
        verts,
        "2f 2f 2f 3f",
        ["center", "radius", "turn", "props"],
        [prev, "hero"],
        blend="alpha",
    )
