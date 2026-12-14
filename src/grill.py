LIQUID = """
uniform vec2 pos;
uniform vec2 radius;
uniform float neck,vis;
uniform vec3 tint;
uniform float tilt;
void main(){
 vec2 d=rot(tilt)*(P-pos);
 vec2 q=d/radius;
 float m=1.+neck*ss(.58,-1.,q.y)*.7;
 q.x*=m;
 float r=length(q);
 vec3 c=texture(tex,uv).rgb;
 float e=1.-ss(.95,1.025,r);
 if(e>.0){
   vec3 n=normalize(vec3(q,sqrt(max(0.,1.-r*r))));
   vec3 I=normalize(vec3(P,-L));
   vec3 v=reflect(I,n);
   vec3 R=refract(I,n,.69);
   vec3 ref=texture(tex,clamp(uv+R.xy*.14+vec2(.0,.019),.001,.999)).rgb;
   vec3 src=texture(tex,clamp(uv+v.xy*.38,.001,.999)).rgb;
   float edge=pow(1.-n.z,2.);
   float a=gaus((v.y+.68)*9.)*ss(-.9,-.3,-v.x);
   float b=gaus((v.x-.61)*14.)*gaus((v.y+.25)*2.);
   float fil=gaus((r-.907)*25.)*(.08+.91*ss(.21,.97,q.y));
   float deep=gaus((q.y-.48)*4.3)*gaus((q.x+.17)*2.);
   float key=pow(max(0.,dot(n,normalize(vec3(-.36,-.61,.68)))),85.);
   vec3 l=(ref*1.23+vec3(.14,.05,.003))*(.92-.39*n.z);
   l=l*mix(tint,vec3(1.),.24)+src*(.18+.42*edge);
   l+=vec3(1.2,.65,.18)*(deep*.79+fil*.64);
   l+=vec3(1.,.96,.87)*(.63*a+.39*b+1.4*key);
   c=mix(c,l,e*vis);
 }
 frag=vec4(c,1.);
}
"""


def drop(e, pos, r, aspect=1.0, neck=0.0, vis=1.0, tilt=0.0, tint=(1.0, 0.72, 0.29)):
    if vis > 0.001 and r > 0.0002:
        e.fx(LIQUID, pos=pos, radius=(r, r * aspect), neck=neck, vis=vis, tilt=tilt, tint=tint)
