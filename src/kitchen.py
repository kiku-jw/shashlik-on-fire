"""Volumetric charcoal pork, steel, onion and contact lighting for a 48 fps spot."""

from functools import lru_cache
from math import cos, pi, sin

import moderngl as gl
import numpy as np

from glcore import GLSL, grid_indices, mat

unit6 = lambda a: a / np.maximum(1e-8, np.linalg.norm(a, axis=-1, keepdims=True))


def meshrender(e, key, vsh, fsh, geom, fields, tex=(), blend="", depth=True, **uniforms):
    tag = "model", key
    if tag not in e.meshes:
        if vsh not in e.p:
            e.p[vsh] = e.ctx.program(vertex_shader=GLSL + vsh, fragment_shader=GLSL + fsh)
        p = e.p[vsh]
        vertices, idx = geom
        form, attrs = fields[0], fields[1:]
        b = e.ctx.buffer(np.ascontiguousarray(vertices, "f4").tobytes())
        ii = e.ctx.buffer(np.ascontiguousarray(idx, "i4").tobytes())
        vao = e.ctx.vertex_array(p, [(b, form, *attrs)], index_buffer=ii)
        e.meshes[tag] = vao, b, ii
    e.state(blend, depth)
    e.bind(e.p[vsh], tex, **uniforms)
    e.meshes[tag][0].render(gl.TRIANGLES)


def field3(x, freq, ph):
    X, Y, Z = [x[..., i] * freq for i in range(3)]
    return (
        np.sin(X + 0.47 * Y + 1.33 * Z + ph)
        + np.sin(-0.68 * X + 1.6 * Y - 0.22 * Z + ph * 2.53)
        + np.cos(0.74 * X - 0.66 * Y + 0.52 * Z + ph * 1.56)
        + np.sin(-1.3 * X - Y - 0.46 * Z - ph * 3.1)
    ) * 0.5


# Half sizes are measured in units of the set. +y goes down, +z points at the camera.
WIDTHS = np.array([0.155, 0.16, 0.173, 0.151, 0.152, 0.164, 0.152, 0.143, 0.16, 0.164, 0.139, 0.156, 0.147])
HEI = np.array([0.163, 0.175, 0.157, 0.172, 0.16, 0.143, 0.158, 0.154, 0.167, 0.154, 0.172, 0.161, 0.145])
DEP = np.array([0.141, 0.148, 0.166, 0.145, 0.153, 0.155, 0.146, 0.139, 0.167, 0.147, 0.173, 0.164, 0.144])


@lru_cache(maxsize=40)
def pork_mesh(seed, N=57):
    k = seed % len(WIDTHS)
    rng = np.random.default_rng(seed * 417 + 231)
    # Generate an irregular, rounded hexahedron. Shared direction samples at
    # the twelve edges keep all faces closed as the skewer rotates.
    i, j = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N))
    dirs = []
    for axis in range(3):
        for side in (1, -1):
            coords = [side * np.ones_like(i), i, j * side]
            dirs.append(np.stack(coords[axis:] + coords[:axis], axis=-1))
    dirs = np.stack(dirs)
    s = rng.uniform(3.77, 6.45)
    p = dirs / (np.abs(dirs) ** s).sum(-1, keepdims=True) ** (1.0 / s)
    natural = p.copy()
    face = unit6(np.sign(p) * np.abs(p) ** (s - 1))
    offset = rng.uniform(-5.0, 5.0, 3)
    w = p + offset
    form = (
        0.065 * field3(w, 1.7, k * 1.3)
        + 0.039 * field3(w, 3.35, k * 0.4 + 0.1)
        + 0.019 * field3(w, 6.4, 1.6 * k)
    )
    veil = 0.010 * field3(w, 11.9, 1.75) + 0.0063 * field3(w, 24, 1.26)
    # Narrow indentations where two connected fibres have separated.
    line = p[..., 1] + p[..., 0] * 0.56 + 0.13 * field3(w, 2.26, k * 0.3)
    fissure = 0.064 * np.exp(-(((line - 0.32) / 0.071) ** 2)) + 0.022 * np.exp(
        -(((line + 0.58) / 0.042) ** 2)
    )
    amp = form + veil - fissure * 0.64
    amp = amp * 1.18 - 0.054 * np.exp(-(((line + 0.28 + 0.19 * np.sin(p[..., 2] * 5.6 + k)) / 0.084) ** 2))
    p = p + amp[..., None] * (face * 0.51 + p * 0.45)
    p[..., 1] += 0.045 * np.sin(2.3 * natural[..., 0] + k * 1.9) + 0.08 * natural[..., 2] * natural[..., 0]
    p[..., 2] += 0.125 * np.sin(1.89 * natural[..., 1] + k * 1.5) * natural[..., 0] + 0.065 * np.cos(
        3.1 * natural[..., 1] - k * 0.48
    )
    d = p.copy()
    p[..., 0] = d[..., 0] + rng.uniform(-0.111, 0.123) * d[..., 1] + rng.uniform(-0.086, 0.09) * d[..., 2]
    p[..., 1] = d[..., 1] + rng.uniform(-0.17, 0.17) * d[..., 2] + rng.uniform(-0.11, 0.11) * d[..., 0]
    p[..., 2] = d[..., 2] + rng.uniform(-0.12, 0.09) * d[..., 0]
    p *= np.array([WIDTHS[k], HEI[k], DEP[k]])
    # The penetration points on the ends respond to compression from the rod.
    pierce = np.exp(-np.sum((natural[..., 1:] / np.array([0.32, 0.258])) ** 2, -1))
    p[..., 0] *= 1.0 - pierce * 0.078
    u = np.gradient(p, axis=2)
    v = np.gradient(p, axis=1)
    norm = unit6(np.cross(u, v))
    norm = np.where((norm * face).sum(axis=-1, keepdims=True) > 0, norm, -norm)
    norm = unit6(0.84 * norm + 0.16 * face)
    # Match boundary normals for beveled corners.
    seam = np.minimum(1.0, np.minimum(1.0 - np.abs(i), 1.0 - np.abs(j)) * N * 0.45)[None, :, :, None]
    norm = unit6(face + (norm - face) * seam)
    v = np.concatenate((p, norm, natural, face, np.stack((form, veil, fissure), axis=-1)), axis=-1)
    ix = grid_indices(N, N).ravel()
    return (v.astype("f4").reshape(-1, 15), (ix[None, :] + (np.arange(6) * N * N)[:, None]).astype("i4"))


MEAT_V = """
in vec3 pt;
in vec3 n;
in vec3 source;
in vec3 basis;
in vec3 metric;
uniform mat4 M;
uniform float squash,tip;
uniform vec4 floorPlane;
out float clearance;
out vec3 w,nor,U,B,q;
void main(){
 vec3 x=pt;
 x.z*=1.-squash;
 x.xy*=1.+.35*squash;
 w=(M*vec4(x,1.)).xyz;
 clearance=dot(floorPlane.xyz,w)+floorPlane.w;
 if(dot(floorPlane.xyz,floorPlane.xyz)>.11){
   float h=max(-.001,clearance-.014);
   w+=floorPlane.xyz*(h-clearance)*ss(.134,.017,clearance);
 }
 nor=mat3(M)*n;
 U=source; B=basis; q=metric;
 gl_Position=project(w);
}
"""
MEAT_F = """
in vec3 w,nor,U,B,q;
in float clearance;
uniform vec4 trims[9];
uniform vec4 normals[9];
out vec4 frag;
uniform sampler2D tex,tex1,tex2,tex3,tex4;
uniform mat4 M;
uniform float id,turn,hot,ao,shine,ev,focus,amount,edge,cutY,skewered;
uniform vec3 stain;
uniform vec4 masses[13];
uniform int selfId;
float fit(float t){return clamp(t,0.,1.);}
float n3(vec3 p) {
    p=mat3(.59,.73,-.31,-.82,.39,-.52,-.22,.61,.77)*p;
    float k=p.z; float a=floor(k);
    float b=k-a;
    vec2 q=p.xy+vec2(13.7,47.3)*a;
    float x=textureLod(tex2,vec2(.517,.223)+q/128.,0.).r;
    float y=textureLod(tex2,vec2(.517,.223)+(q+vec2(13.7,47.3))/128.,0.).r;
    return mix(x,y,b*b*(3.-2.*b));
}
vec3 look(vec2 st, float i, float lod){
 float k=id*5.23+i;
 mat2 r=rot(.33*sin(k*2.53)+.61*i+id*1.337);
 vec2 coord=vec2(.5)+r*st*(.314+.039*sin(2.3*k))+vec2(.081*sin(k),.091*cos(1.823*k));
 coord=1.-abs(1.-abs(coord));
 vec3 gold=textureLod(tex,coord,lod).rgb;
 vec2 b=vec2(.5)+rot(.66*sin(id*8.+i)+i*.39+mod(id,2.)*1.517)*st*.323+vec2(.065*sin(5.*k+1.),.046*cos(k*2.));
 b+=.015*vec2(sin(5.*st.y+id),sin(5.*st.x+id));
 if(selfId>=0){
   b=rot(id*2.059+.83*i+sin(.797*id))*st*(.23+.084*sin(k*71.95))+.5;
   b+=.027*vec2(sin(4.62*st.y+1.96*id),sin(4.7*st.x+id));
 }
 vec3 bark=textureLod(tex1,b,lod).rgb;
 float zone=clamp(.47+.32*sin(id*7.87+2.4*i)+.31*noise(st*1.61+.5)+.27*(noise(st*4.24+.3)-.5),.06,.98);
 zone+=.54*ss(.48,.13,bark.r)*zone;
 if(selfId>=0){
   float j=mod(id+floor(abs(i)*.55),8.);
   float side=sin(id*2.14+.219+i*.56);
   vec2 factor=vec2(mod(j,4.),floor(j/4.));
   vec2 sides=rot(.49*sin(k*.732))*st;
   vec4 crossgrain=textureLod(tex3,(factor+vec2(.493,.561)+sides*vec2(.223,.242))*vec2(.25,.5),lod*.72);
   vec2 grainUV=vec2(.49,.617)+sides*vec2(.189,.213);
   vec4 crackle=textureLod(tex4,grainUV,lod+.277);
   zone=ss(.02,.83,.37*zone+.337*side+.123*sin(8.11*k)+.316);
   vec3 roast=mix(gold*vec3(.881,.903,.941),bark*vec3(.948,.924,.88),sat(zone));
   vec3 basting=mix(crackle.rgb,crossgrain.rgb,ss(-.42,.151,sin(id+i*8.32)));
   float cut=ss(.021,.81,crossgrain.a)*ss(.253,.674,crackle.a);
   float marbling=ss(.28,.65,.51+.17*sin(sides.x*3.8+k)+.29*noise(st*1.311+vec2(k,k*4.11)));
   return mix(roast,basting,cut*(.26+.284*marbling));
 }
 return mix(gold*vec3(.86,.95,1.05),bark*vec3(1.027,1.01,1.0),sat(zone));
}
void main(){
 vec3 N=normalize(nor);
 vec3 V=normalize(vec3(0.,0.,L)-w);
 if(dot(N,V)<0.)N=-N;
 vec3 H=abs(normalize(B));
 float d=abs(w.z-focus)*amount+edge;
 float lod=clamp(log2(1.+d)+.03,0.,5.9);
 vec3 W=pow(H,vec3(2.7)); W/=dot(W,vec3(1.));
 vec3 T=look(U.xy,.0,lod)*W.z+look(U.zy,2.1,lod)*W.x+look(U.xz,-.58,lod)*W.y;
 vec3 P=U*(1.03+sin(id)*.12)+vec3(id*.137);
 float growth=n3(P*2.71)*.6+n3(P*8.)*.29+n3(P*24.)*.11;
 float rough=n3(P*37.);
 float grain=n3(P*vec3(59.,38.,49.));
 float corner=pow(1.-max(H.x,max(H.y,H.z)),.55);
 float ridge=sin(8.14*U.x+U.z*5.65+U.y*4.8+id*4.+growth*3.4);
 float grilled=ss(.46,.95,ridge)*(H.y+.13)*(growth*.91+.22);
 float spots=ss(.59,.89,growth+.18*(rough-.55)+.24*q.x+.29*q.z+.21*ss(.58,.14,T.r));
 float charred=sat(.58*spots+.35*grilled+corner*(.97*growth+.21)+.28*ss(.34,.06,T.r)+.22*q.z*9.);
 if(selfId>=0){
   charred=charred*(.625+.263*ss(.184,.616,noise(q.xy*3.23+vec2(id,U.z*.42))))+.172*ss(.81,.96,abs(U.z))+.074*ss(.836,.93,abs(U.y));
 }
 float char1=ss(.21,.83,charred-.07*(grain-.5));
 float spec0=ss(.47,.97,T.b+.07)*ss(.5,1.,T.r);
 float seam=ss(.00,.158,q.z);
 float fatty=ss(.47,.76,T.g+.077*rough)*ss(.83,.30,charred);
 // Multiple scattering in warm pork, char with low residual gloss and perspiration.
 vec3 base=mix(vec3(luma(T)),T,.916);
 base*=vec3(.94,1.02,1.04)*(.72+.51*growth+.075*(rough-.5));
 base=mix(base,base*vec3(.73,.48,.44),.46*charred);
 base=mix(base,base*vec3(.205,.165,.185)+vec3(.025,.014,.008)*rough,char1*.91);
 base*=1.-.15*seam;
 base*=.95+.134*ss(.26,.62,rough);
 float lightness=luma(base);
 float height=.47*lightness+.3*growth+.12*rough+.041*grain;
 vec3 d1=dFdx(w),d2=dFdy(w);
 vec3 r1=cross(d2,N),r2=cross(N,d1);float det=dot(d1,r1);
 vec3 bump=(dFdx(height)*r1+dFdy(height)*r2)*sign(det)/max(abs(det),.000000002);
 float dim=1./(1.+.51*d);
 vec3 NB=normalize(N-(selfId>=0?.00142:.00214)*bump*dim);
 N=normalize(mix(N,NB,.65));
 vec3 key=normalize(vec3(-.62+.36*turn,-.84,.68));
 vec3 rim=normalize(vec3(.77,-.62,-.49));
 vec3 hdr=normalize(vec3(-.18,.9,1.));
 float front=dot(N,V);
 float fr=pow(1.-max(0.,front),3.);
 float l1=fit(.26+.79*dot(N,key));
 float l2=fit(.18+.82*dot(N,rim));
 float ground=fit(.23+.77*dot(N,hdr));
 vec3 lcolor=vec3(.335,.327,.316)+vec3(.771,.782,.781)*l1+vec3(.64,.495,.402)*l2;
 lcolor+=vec3(.66,.207,.042)*ground*hot;
 vec3 c=base*lcolor;
 float film=clamp(.17+spec0*.58+.19*fatty+.38*ss(.47,.71,grain)+.11*sin(13.*T.g),0.,1.);
 float glint=pow(fit(dot(N,normalize(V+key))),30.)*.57+
            pow(fit(dot(N,normalize(V+rim))),24.)*.92;
 vec3 kref=reflect(-V,NB);
 float soft=gaus((kref.y+.68+.19*kref.x)/.12)*ss(-.62,.2,kref.z);
 float edgeGloss=pow(fit(dot(N,normalize(V+hdr))),43.);
 float juice=pow(fit(dot(NB,normalize(V+key))),81.)+pow(fit(dot(NB,normalize(V+rim))),60.);
 float occl=1.-.59*skewered*ss(.61,1.0,abs(U.x))*(.69+.31*H.x);
 occl*=1.-.43*skewered*ss(.62,.12,length(U.yz));
 vec3 glow=vec3(.99,.96,.88)*((.71*juice+.47*soft+.35*glint)*film+
    (.08+.39*film)*fr+.14*spec0)*(.34+.66*dim)*(1.-char1*.48);
 c+=glow*shine+hot*(.56*edgeGloss+.33*fr)*vec3(.97,.35,.057);
 c+=vec3(.94,.42,.12)*pow(l2,3.)*fr*.76;
 if(selfId>=0){
   c*=vec3(1.068,.979,.935);
   c+=.068*base*ss(.64,.21,H.z);
   float ao1=0.;
   float sun=1.;
   for(int j=0;j<13;j++){
     if(j==selfId)continue;
     vec4 ball=masses[j];
     vec3 d=ball.xyz-w;
     float dist=max(.001,length(d));
     vec3 along=d/dist;
     float z=max(0.,dist-ball.w);
     float solid=sat(ball.w/dist);
     float ov=ss(-.61,.94,dot(N,along));
     ao1+=ss(ball.w*1.39,-.014,z)*(.204+.46*ov)*solid;
     float dk=dot(d,key);
     float lateral=length(d-dk*key);
     sun*=1.-.57*ss(.0,ball.w,dk)*ss(1.22,.55,lateral/ball.w)*ss(1.37,.19,dk);
   }
   occl*=mix(.26,1.,sun)*exp(-.96*ao1);
   occl*=1.-.68*ss(.097,.008,clearance);
   for(int j=0;j<9;j++){
     vec4 q=trims[j];
     vec3 v=q.xyz-w;
     vec4 n=normals[j];
     float above=dot(v,n.xyz);
     float lateral=length(v-above*n.xyz);
     float fall=ss(.113,-.001,above)*ss(-.026,.003,above);
     float penumbra=.01+.32*abs(above);
     float span=n.w<.5?abs(lateral-q.w):lateral;
     float size=n.w<.5?(.083*q.w+penumbra):(.412*q.w+penumbra);
     occl*=1.-.57*fall*gaus(span/size);
   }
   c+=vec3(.078,.036,.018)*juice*ss(.392,.83,T.r);
   c*=vec3(.962,.952,.947);
 }
 c*=stain*ev*occl;
 c*=1.-ao*ss(.11,-.76,U.z);
 frag=vec4(max(vec3(0.),c),1.);
}
"""


def meat(
    e,
    k,
    M,
    heat=0.13,
    small=False,
    grade=1.0,
    spin=0.0,
    shine=1.0,
    touch=0.0,
    squash=0.0,
    focus=0.0,
    amount=0.0,
    edge=0.0,
    rod=0.0,
    tint=(1.0, 1.0, 1.0),
    masses=None,
    own=-1,
    floor=(0.0, 0.0, 0.0, 0.0),
    trims=None,
    normals=None,
):
    n = 47 if small else 86
    if "noisetile" not in e.raw:
        e.raw["noisetile"] = e.image(
            np.random.default_rng(123).integers(0, 256, (128, 128), dtype=np.uint8), True
        )
    meshrender(
        e,
        ("pork", k, n),
        MEAT_V,
        MEAT_F,
        pork_mesh(k, n),
        ["3f 3f 3f 3f 3f", "pt", "n", "source", "basis", "metric"],
        ["sear", "bark", "noisetile", "cubes", "crust"],
        depth=True,
        M=M,
        id=float(k),
        turn=spin,
        hot=heat,
        ev=grade,
        shine=shine,
        ao=touch,
        squash=squash,
        focus=focus,
        amount=amount,
        edge=edge,
        skewered=rod,
        stain=tint,
        masses=masses,
        selfId=own,
        floorPlane=floor,
        trims=trims,
        normals=normals,
    )


RODVERT = """
in vec3 xyz;
in vec3 normal;
uniform mat4 M;
out vec3 n, world, p;
void main(){
 world=(M*vec4(xyz,1.)).xyz;
 p=xyz;n=mat3(M)*normal;
 gl_Position=project(world);
}
"""
RODFRAG = """
in vec3 n,world,p;
uniform float dark,warm,sweep,grip;
uniform sampler2D tex;
out vec4 frag;
void main(){
 vec3 V=normalize(vec3(0.,0.,L)-world);
 vec3 N=normalize(n);
 vec3 R=reflect(-V,N);
 float rough=.69+.32*noise(p.xy*vec2(131.,2357.))+.13*noise(p.xz*vec2(38.,989.));
 vec3 steel=vec3(.113,.119,.134)+vec3(.35,.377,.411)*ss(-1.,.5,R.z);
 steel+=.48*gaus((R.y-.12+.31*R.x-.21*sweep)/.216)+.34*gaus((R.z-.32)/.21);
 steel+=vec3(.82,.49,.19)*gaus((R.y-.31)/.073);
 steel+=vec3(.44,.47,.51)*gaus((world.x-.49*sweep+.24*world.y)/.19);
 steel+=textureLod(tex,vec2(.5)+R.xy*.4,3.).rgb*ss(.06,.73,R.y)*warm;
 steel+=vec3(.97,.19,.036)*ss(.1,.83,R.y)*warm*.76;
 steel+=.52*pow(1.-abs(dot(V,N)),3.);
 float touch=grip*ss(1.205,1.377,p.x);
 steel=mix(steel,steel*vec3(.237,.137,.089)+vec3(.153,.067,.041),touch);
 steel*=1.-.31*ss(.896,.754,abs(p.x));
 frag=vec4(steel*dark*rough,1.);
}
"""


def signpow(x, n):
    return np.sign(x) * np.abs(x) ** n


@lru_cache(maxsize=16)
def steelbar(x0, x1, h, w, taper):
    n = 49
    m = 41
    ang = np.linspace(0.0, 2 * pi, m, dtype="f4")[None, :]
    X = np.array(
        [x0 - 0.0003, x0]
        + list(np.linspace(x0 + 0.0008, x0 + taper + 0.001, 8))
        + list(np.linspace(x0 + taper + 0.0013, x1, n - 10)),
        dtype="f4",
    )[:, None]
    width = np.clip((X - x0) / (taper + 0.0002), 0.017, 1.0)
    c = np.cos(ang)
    s = np.sin(ang)
    k = 0.31
    p = np.stack(
        np.broadcast_arrays(X, h * width * signpow(c, k), w * (0.8 + 0.2 * width) * signpow(s, k)), axis=-1
    )
    norm = unit6(
        np.stack(
            np.broadcast_arrays(
                -0.09 * ssnp(x0 + taper, x0, X), w * signpow(c, 2 - k), h * signpow(s, 2 - k)
            ),
            axis=-1,
        )
    )
    return np.concatenate([p, norm], axis=-1), grid_indices(m, n)


def ssnp(a, b, x):
    q = np.clip((x - a) / (b - a), 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def skewer(e, M, gl=0.81, red=0.9, sweep=0.0, xl=-1.23, xr=1.82, h=0.021, w=0.0063, tip=0.083):
    args = xl, xr, h, w, tip
    meshrender(
        e,
        ("iron", args),
        RODVERT,
        RODFRAG,
        steelbar(*args),
        ["3f 3f", "xyz", "normal"],
        ["char"],
        depth=True,
        M=M,
        dark=gl,
        warm=red,
        sweep=sweep,
        grip=1.0 if xr == 1.397 else 0.0,
    )


OBJECTS = [1, 4, 2, 6, 0]


def row_of_grill(ids=OBJECTS, space=-0.003):
    r = WIDTHS[ids]
    x = np.cumsum(2 * r + space) - r
    return x - 0.5 * (x[0] - r[0] + x[-1] + r[-1])


SKEW_X = row_of_grill()


def local_pose(i, x, k, noise=0):
    return mat(
        x=x,
        y=0.023 * sin(i * 2.45 + 7),
        z=0.019 * cos(i * 1.88),
        rx=0.51 * sin(i * 7.27 + 1.9) + noise,
        ry=0.18 * sin(i * 4.1 + 0.1),
        rz=0.131 * sin(i * 2.2 + 0.81),
    )


def rack(e, M, spin=0, heat=0.59, grade=1, shine=1, focus=0, amount=0.61, small=False, handle=1.82):
    from produce import spacer

    skewer(e, M, gl=0.88, red=heat, sweep=spin, xr=handle)
    spacer(e, M, 0.5 * (SKEW_X[1] + SKEW_X[2]) - 0.002, 2, grade * 0.95)
    spacer(e, M, 0.5 * (SKEW_X[3] + SKEW_X[4]) + 0.001, 5, grade * 0.83)
    for i, (k, x) in enumerate(zip(OBJECTS, SKEW_X)):
        m = M @ local_pose(i, x, k)
        meat(e, k, m, heat, small, grade, spin, shine, focus=focus, amount=amount, rod=0.93)
