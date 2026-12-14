import numpy as np

from coriander import garnish, mattes
from finish import GROUND, steam
from fx import bokeh, sparks, whip
from geometry import batch, drop, grid, loft, unitcam
from glcore import COPY, A, bell, mat, sm, win
from oil import oil

BASE_V = """
uniform mat4 cam;
uniform float focus;
uniform vec2 aperture;
uniform sampler2D tex1;
uniform float impact;
in vec2 coord;
out vec2 st;
out vec3 viewP;
out float dep;
void main(){
 st=coord;
 dep=textureLod(tex1,st,1.24).r;
 float z=.786*(max(.416,dep)-.567);
 vec3 p=vec3((st-.5)*WH*(1.-z/L),z);
 vec2 delta=(st*vec2(1672.,941.)-vec2(798.,717.))/vec2(306.,105.);
 float r=length(delta);
 float wrap=exp(-r*r);
 p.y+=wrap*.0083*impact;
 p.z-=wrap*.0102*impact;
 viewP=(cam*vec4(p,1.)).xyz;
 gl_Position=project(viewP);
 gl_Position.xy+=aperture*(viewP.z-focus)*gl_Position.w/WH;
}
"""
BASE_F = """
uniform sampler2D tex,tex1,tex2,tex3,tex4;
uniform float lift,beam;
uniform vec4 spices;
in vec2 st;
in vec3 viewP;
in float dep;
out vec4 frag;
void main(){
 vec2 xy=st*vec2(1672.,941.);
 vec3 c=texture(tex,st).rgb;
 float br=luma(c);
 float light=gaus((viewP.x-beam-viewP.y*.37)*3.6);
 float glint=ss(.36,.994,br);
 c=mix(vec3(br),c,.875);
 c*=vec3(.915,.899,.865)*(.98+.072*light+.034*glint);
 c+=glint*glint*light*vec3(.246,.19,.147);
 // broad penumbra and tight contact shadow cast on the flatbread
 vec2 r=xy-vec2(806.-lift*175.,696.-lift*49.);
 float fence=ss(527.,661.,xy.y);
 float rad=length(vec2(r.x/263.,(r.y+.111*r.x)/72.));
 float broad=exp(-.73*rad*rad)*(.255+.5*exp(-lift*4.2));
 // Trace the actual outline of the base and expand the shadow outward at an angle.
 vec2 q=(xy-vec2(584.,405.))/vec2(461.,369.);
 vec2 down=vec2(.012,.027)+lift*vec2(-.13,-.197);
 vec2 trace=(q-down-.5)/vec2(1.013,.993)+.5;
 float occ=textureLod(tex2,trace,5.95+lift*8.).a;
 float narrow=textureLod(tex2,trace+.018,4.52+lift*10.).a;
 float soft=ss(.12,.60,xy.y/941.)*occ*exp(-lift*3.8);
 float under=narrow*exp(-lift*32.)*ss(595.,716.,xy.y);
 float deep=gaus((r.x-15.)/265.)*gaus((r.y+65.+.107*r.x)/82.)*exp(-lift*5.);
 float footprint=ss(.98,.76,rad)*ss(578.,681.,xy.y)*exp(-lift*21.);
 float shade=max(.042,(1.-footprint*.569)*(1.-broad*.81)*(1.-soft*.54)*(1.-under*.914)*(1.-deep*.54));
 c*=mix(vec3(shade),vec3(pow(shade,.85),shade,pow(shade,1.034)),.82);
 // A trace of cooking juice soaks into the hot bread. It catches the
 // key in thin broken lines next to the contact, never on the rear meat.
 if(xy.y>635. && xy.y<789. && abs(xy.x-806.)<288.){
   float wet=ss(1035.,1047.,f);
   float grain=noise(xy*.145)+.25*noise(xy*.722);
   float pool=ss(.257,.577,textureLod(tex2,trace+vec2(.009,-.006),5.39).a+.16*grain);
   float dry=ss(.22,.79,textureLod(tex2,trace+vec2(.013,.031),4.04).a);
   float damp=wet*max(0.,pool-dry);
   float tick=ss(.609,.968,grain)*ss(.01,.469,c.r)*damp;
   c*=1.-vec3(.017,.133,.216)*damp;
   c+=vec3(.32,.182,.069)*tick*(.43+.63*light);
 }
 // A resting onion edge tucked under the left skewer and occlusion from
 // the overhead leaves. Each component is registered to the final hero.
 vec4 garnish=textureLod(tex3,st,0.);
 if(garnish.b>.008){
    vec3 sliver=texture(tex4,st).rgb;
    c=mix(c,sliver*vec3(.86,.85,.829),garnish.b*shade);
 }
 float leek=0.;
 vec2 span=vec2(1672.,941.);
 vec2 offset=vec2(-5.,-8.)/span;
 float g=textureLod(tex3,st+offset,3.5).g;
 float l=textureLod(tex3,st+vec2(-2.,-20.)/span,4.21).r+.72*textureLod(tex3,st+vec2(-2.,-9.)/span,3.91).a;
 float herb=mix(spices.z,mix(spices.y,spices.w,ss(872.,1000.,xy.x)),ss(452.,641.,xy.y));
 c*=1.-.475*g*herb-.674*l*spices.x;
 // Cut away the studio wall so steam and the original practical bokeh
 // can remain behind the lip of the plate.
 vec2 edge=(st-vec2(.499,.592))/vec2(.496,.354);
 float rim=ss(1.027,.993,length(edge));
 float ext=ss(.034,.12,br)*ss(.48,.29,st.y);
 float a=max(rim,max(ext,ss(.117,.218,dep)*ss(.477,.362,st.y)));
 if(st.y<.348&&br<.038&&dep<.289)discard;
 a*=ss(.0005,.059,min(st.x,1.-st.x))*ss(.975,.936,st.y);
 if(a<.25)discard;
 frag=vec4(c*(1.+.073*ss(1083.,1149.,f)),viewP.z);
}
"""
ROAST_V = """
uniform mat4 cam,placement;
uniform float focus;
uniform vec2 aperture;
in vec3 pos;
in vec2 coord;
in float wrap;
out float overlap;
out vec2 st;
out vec3 viewP;
out vec3 worldP;
void main(){
 st=coord;
 overlap=wrap;
 worldP=(placement*vec4(pos,1.)).xyz;
 viewP=(cam*vec4(worldP,1.)).xyz;
 gl_Position=project(viewP);
 gl_Position.xy+=aperture*(viewP.z-focus)*gl_Position.w/WH;
}
"""
ROAST_F = """
uniform sampler2D tex;
uniform float lift,beam;
in vec2 st;
in vec3 viewP;
in vec3 worldP;
in float overlap;
out vec4 frag;
void main(){
 vec4 t=texture(tex,st);
 vec3 c=t.rgb;
 if(t.a<.44 && overlap<.025)discard;
 if(t.a<.71){
    c=textureLod(tex,mix(st,vec2(.493,.63),.031),1.12).rgb;
 }
 vec3 mid=textureLod(tex,st,2.07).rgb;
 vec3 loft=textureLod(tex,st,4.).rgb;
 float top=ss(.34,.96,luma(c));
 float sheen=gaus((viewP.x-beam-viewP.y*.356)*3.22);
 float edge=gaus((viewP.x-beam*.67-.388+viewP.y*.32)*7.11);
 float sparkle=max(0.,luma(c)-luma(mid));
 float micro=ss(-.032,.26,luma(c)-luma(loft));
 // Warm side source, narrow travelling reflection only in the pools of fat.
 vec3 rgb=mix(vec3(luma(c)),c,.86)*vec3(.927,.894,.871);
 rgb*=.963+.079*sheen+.042*edge;
 rgb+=vec3(.217,.176,.152)*(top*top*sheen+micro*edge*top*.68);
 rgb+=vec3(.46,.397,.321)*sparkle*(sheen+.74*edge);
 rgb*=1.-.31*ss(.63,.994,st.y)*(1.-ss(.0,.145,lift));
 float occlusion=ss(.187,.301,worldP.y-.065*lift);
 rgb*=1.-.334*occlusion;
 rgb*=1.-.76*ss(.0,.45,overlap);
 frag=vec4(rgb,viewP.z);
}
"""
# A thin lens gather. The disparity is stored together with the shaded
# surfaces. Samples behind the subject cannot bleed over its in-focus edge.
FOCUS = """
uniform float focus,iris;
void main(){
 vec4 center=textureLod(tex,uv,0.);
 float z=center.a;
 float rad=abs(z-focus)*iris;
 float px=rad*res.y;
 float R=max(rad,.82/res.y);
 float lod=clamp(log2(max(1.,px*.413)),0.,4.04);
 vec2 v=vec2(.997,0.);
 vec3 col=center.rgb;
 float w=1.;
 float focal=ss(.21,.058,abs(z-focus));
 for(int i=0;i<25;i++){
    float k=(float(i)+.5)/25.;
    vec2 loc=uv+R*sqrt(k)*v/WH;
    vec4 p=textureLod(tex,loc,lod);
    float weight=1.-ss(.017,.078,z-p.a)*focal;
    weight*=1.+.769*ss(.435,.974,luma(p.rgb));
    w+=weight;
    col+=p.rgb*weight;
    v=mat2(-.737369,.67549,-.67549,-.737369)*v;
 }
 col/=w;
 frag=vec4(mix(center.rgb,col,ss(.29,1.33,px)),1.);
}
"""


def dinner(e, f):
    cam, roll, mag, focus = unitcam(f)
    if f > 1135.0:
        cam = cam + (mat(0.149, -0.006, 0.0, 0.964, 0.034, -0.159, -0.421) - unitcam(1152.0)[0]) * sm(
            1135.0, 1152.0, f
        )
    obj, height, compress = drop(f)
    beam = -0.699 + 1.23 * sm(1012.0, 1063.0, f) - 1.16 * sm(1063.0, 1152.0, f)
    impact = bell(f, 1037.52, 3.13) - 0.171 * bell(f, 1042.98, 3.28)
    pulse = sm(1034.0, 1044.0, f)
    t = f - 1015.0
    e.screen(GROUND.replace("vec4(c,1.)", "vec4(c,-.148)"), oy=0.09, angle=roll)
    bokeh(e, f, 59, 0.451, seed=253, y0=-0.309)
    sparks(e, f, count=137, gain=0.89, seed=122, y0=0.178, spd=0.614, z0=-0.46)
    steam(e, 10.0 + t * 0.431, (-0.23, -0.24, 1.823, 1.06), 0.519, (0.969, 0.88, 0.822))
    if "morsel" not in e.raw:
        e.fillet = loft(e)
    if "accents" not in e.raw:
        mattes(e)
    iris = (0.052 + 0.010 * win(1013.0, 1033.0, 1049.0, 1093.0, f)) * (1.0 - 0.733 * sm(1092.0, 1149.0, f))
    pupil = np.asarray(getattr(e, "pupil", (0.0, 0.0))) * iris * 1.42
    ap = tuple(pupil.tolist())
    spices = (sm(1073.0, 1083.0, f), sm(1063.0, 1069.0, f), sm(1080.0, 1093.0, f), sm(1054.0, 1062.0, f))
    batch(
        e,
        "baking",
        BASE_V,
        BASE_F,
        lambda: grid(568, 326),
        "2f",
        ["coord"],
        ["bare", "bare_depth", "morsel", "accents", "hero"],
        cam=cam,
        impact=impact,
        lift=height,
        beam=beam,
        spices=spices,
        focus=focus,
        aperture=ap,
    )
    batch(
        e,
        "fillet",
        ROAST_V,
        ROAST_F,
        lambda: e.fillet,
        "3f 2f 1f",
        ["pos", "coord", "wrap"],
        ["morsel"],
        cam=cam,
        placement=obj,
        lift=height,
        beam=beam,
        focus=focus,
        aperture=ap,
    )
    oil(e, f, cam, mag)
    garnish(e, f, cam, beam, focus, ap)
    if getattr(e, "shutter", 1) > 1:
        iris *= 0.74
    e.tex(e.cur).build_mipmaps()
    e.fx(FOCUS, focus=focus, iris=iris)
    steam(
        e,
        81.0 + t * 0.471,
        (-0.198 - 0.219 * pulse, -0.156, 1.58, 1.16),
        0.197 + 0.281 * bell(f, 1045.0, 18.0),
        (0.927, 0.91, 0.948),
    )
    steam(
        e,
        29.0 + t * 0.595,
        (0.344, -0.213, 1.26, 1.12),
        0.127 + 0.15 * bell(f, 1066.0, 31.0),
        (0.976, 0.93, 0.841),
    )
    a = 1.0 - sm(1014.0, 1022.0, f)
    b = sm(1133.0, 1152.0, f)
    whip(e, x=0.029 * a + 0.064 * b, y=0.104 * a, spin=0.021 * a + 0.207 * b, zoom=0.111 * b)

    if f > 1138.0:
        register(e, f, cam, roll, b)


BLEND_FINISH = """
uniform float settle;
void main(){
 vec4 first=texture(tex1,uv);
 vec4 second=texture(tex,uv);
 frag=mix(first,second,settle);
}
"""


def register(e, f, cam, roll, b):
    # Preserve pose and velocity on both sides of the cut. The two meshes
    # share their projection through the shutter, so the plate edge stays
    # continuous while the smoke from the next camera becomes visible.
    src = e.cur
    e.target("c")
    e.screen(COPY, [src], gain=1.0)
    e.target("a")
    y = float(cam[1, 3])
    e.screen(GROUND, oy=y + 0.097, angle=roll)
    bokeh(e, f, 59, 0.451, seed=253, y0=-0.309)
    sparks(e, f, count=137, gain=0.89, seed=122, y0=0.178, spd=0.614, z0=-0.46)
    t = 11.0 + (f - 1152.0) * 0.617
    steam(e, t, (-0.264, -0.234, 1.816, 0.961), 0.66, (0.979, 0.904, 0.823))
    steam(e, t + 47.0, (0.305, -0.192, 1.698, 1.056), 0.518, (0.757, 0.856, 0.97))
    e.surface(
        "hero",
        cam,
        (A, 1.0),
        0.786,
        0.567,
        mode=4,
        depth=False,
        detail=1.74,
        light=-0.716,
        focus=0.714,
        blur=3.04,
        edge=0.024,
        tint=(0.995, 0.971, 0.934),
    )
    steam(e, t + 76.0, (0.086, -0.279, 1.324, 1.103), 0.252, (0.977, 0.939, 0.837))
    steam(e, t + 23.0, (-0.372, -0.264, 1.147, 0.884), 0.208, (0.928, 0.943, 1.0))
    whip(e, x=0.064 * b, spin=0.207 * b, zoom=0.111 * b)
    e.fx(BLEND_FINISH, ["c"], settle=sm(1138.0, 1152.0, f))
