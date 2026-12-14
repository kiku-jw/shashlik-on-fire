"""Macro fluid wipe. Inside the refractive film we see the approaching plate."""

from math import cos, pi, sin

from butcher import beadFlight
from fx import rand
from glcore import COPY, clamp, out, sm, win
from steel import steel as serving
from water import wet

DRENCH = """
uniform vec2 dropCenter;
uniform float amount,radius,retreat;
vec3 splitray(sampler2D img,vec2 p,vec2 perp,float soft){
 vec2 s=p/WH;
 vec3 c=texture(img,.5+s).rgb;
 if(soft>.00024){
   vec2 q=vec2(.97,.245);
   const mat2 a=mat2(-.737369,.67549,-.67549,-.737369);
   for(int i=0;i<15;i++){
     q=a*q;
     c+=texture(img,.5+s+soft*sqrt((float(i)+.5)/15.)*q/WH).rgb;
   }
   c*=.0625;
 }
 c.r=mix(c.r,texture(img,.5+s+perp*.0029/WH).r,.32);
 c.b=mix(c.b,texture(img,.5+s-perp*.0029/WH).b,.36);
 return c;
}
void main(){
 vec2 p=P;
 float tick=f-947.;
 vec2 q=p-dropCenter;
 float a=atan(q.y,q.x);
 float dist=length(q*vec2(1.05,.957));
 vec2 v=vec2(cos(a),sin(a));
 vec2 unitDir=normalize(q+vec2(.00002));
 float motion=sat(tick/12.);
 float ruffle=fbm(v*4.31+vec2(.047*tick,.13));
 float ring=ss(.01,.17,dist)*motion;
 float lobes=.07*sin(4.*a+.108*tick)+.039*sin(9.*a+.836)+.36*(ruffle-.5);
 float radial=dist*(1.+ring*lobes+.074*ring*sin(2.*a-.19*tick)+.038*motion*sin(16.*a+.71*tick));
 float seam=radial-radius;
 vec2 z=p-vec2(.004*tick,.012*tick);
 float sheet=fbm(vec2(z.x*2.87,z.y*1.61));
 float filament=fbm(vec2(z.x*7.4,z.y*2.1));
 float current=length((p-vec2(.162,-1.16))*vec2(.58,.82));
 float edge2=.209+1.894*retreat-current+(sheet-.5)*.302+(filament-.5)*.111;
 float clear=ss(.01,-.016,edge2);
 float d=min(abs(seam),abs(edge2));
 float glass=amount*ss(.005,-.01,seam);
 float weight=glass*clear;
 float edge=gaus(d/.032);
 float core=gaus(d/.0081);
 float broad=gaus(d/.061);
 float squeeze=exp(-abs(seam)*10.3);
 vec2 fluid=vec2(fbm(z*5.2+vec2(.261,.15)),fbm(z*5.6+vec2(.022,-.076)))-.5;
 vec2 normal=normalize(mix(unitDir,vec2(.63*(p.x-.15),.87),ss(.035,.277,retreat))+.32*fluid);
 vec2 wave=(.016+.056*motion)*fluid;
 float drop=ss(.56,.161,radius);
 vec2 deflection=-.057*q+.024*unitDir*sin(31.*dist-.72*tick)*squeeze+wave;
 deflection+=normal*(.111*edge-.061*broad);
 deflection+=-.17*unitDir*gaus((radial/radius-.711)*3.13)*drop;
 deflection+=.064*fluid*ss(.024,.57,retreat);
 float cloud=(.011+.017*motion)*(1.-.96*ss(.07,.31,retreat));
 vec2 oldray=p+(normal*(.02*edge+.038*core)+.018*fluid*broad)*amount;
 vec3 old=splitray(tex1,oldray,normal,.007*broad*amount);
 vec3 incoming=splitray(tex,p+deflection*clear,normal,cloud*clear);
 vec3 past=splitray(tex1,p+1.13*deflection*clear,normal,.012*(1.-motion));
 incoming=mix(past*.953+vec3(.021,.024,.026),incoming,ss(2.,8.,tick+1.7*(sheet-.5)));
 vec3 natural=texture(tex,uv).rgb;
 vec3 c=mix(old,natural,glass);
 c=mix(c,incoming,weight);
 // Grazing reflection of a white strip, two low embers and dark space.
 float peak=gaus((normal.y+.62+.24*normal.x)/.137);
 float lip=gaus((normal.y-.438-.07*normal.x)/.22);
 vec3 glint=vec3(.87,.88,.896)*(.51+.46*peak+.18*lip);
 vec3 bounce=textureLod(tex2,.503+normal.xy*.416,3.47).rgb;
 vec3 tint=.024*vec3(1.,.713,.443);
 c=c*(1.-amount*broad*.123)+amount*broad*(bounce*.054+tint);
 c+=amount*gaus((d-.0034)/.0047)*glint*(.224+.694*peak+.367*lip)*(.75+.29*filament);
 c+=amount*gaus((d-.032)/.013)*glint*(.092+.235*peak);
 c+=weight*(.068*(filament-.5)+.103*gaus((sheet-.485)/.129)*ss(.72,.063,retreat))*vec3(.648,.675,.712);
 c*=mix(vec3(1.),vec3(.986,.974,.966),weight);
 frag=vec4(c,1.);
}
"""


def liquidfilm(e, f):
    if f < 960.0:
        prev = e.cur
        e.target("c")
        e.screen(COPY, [prev], gain=1.0)
        e.target("a")
        serving(e, f)
        old = "c"
    else:
        old = e.cur
    t = clamp((f - 946.1) / 13.88)
    retreat = sm(951.0, 982.0, f)
    x, y, r = beadFlight(min(f, 948.0))
    h = clamp((f - 948) / 26.0)
    radius = 0.037 + 0.077 * sm(945.0, 950.0, f) + 1.476 * t**2.24
    alpha = sm(945.1, 949.9, f) * (1.0 - sm(980, 988.0, f))
    e.fx(
        DRENCH,
        [old, "char"],
        dropCenter=(x + h * 0.08, y + 0.266 * h * h),
        amount=alpha,
        radius=radius,
        retreat=retreat,
    )
    if f > 949.0:
        # Satellite beads appear just beyond the receding wet edge.
        V = rand(29, 36)
        drops = []
        for i in range(36):
            a = V[0, i] * pi * 2
            t0 = 949.0 + 7.22 * V[2, i]
            distance = 0.129 + V[1, i] * 0.981
            u = out((f - t0) / 8.5)
            size = (0.0036 + 0.0282 * V[7, i] ** 4) * (0.3 + 0.7 * u)
            qx = x + cos(a) * distance * u
            qy = y + sin(a) * distance * u + 0.026 * u + 0.093 * retreat * (0.36 + V[5, i])
            g = win(t0, t0 + 3.48, 966.0 + V[9, i] * 9.1, 982.0 + V[6, i] * 6.0, f)
            s = 1.0 + 0.84 * (1.0 - u) + 0.47 * retreat * V[3, i]
            drops.append(
                (
                    qx,
                    qy,
                    size,
                    size * s,
                    a - 1.57 if u < 0.999 else 0.086,
                    g * 0.763,
                    0.14 + 0.21 * retreat,
                    0.957,
                )
            )
        wet(e, drops)
