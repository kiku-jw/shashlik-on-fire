"""Track the skin of the roast, holding the set below the field of view."""

import cv2 as cv
import numpy as np

from finish import steam
from fx import sparks, whip
from glcore import sm

PLATE_MOVIE = """
uniform vec2 center;
uniform float scale,roll,haze,slide,drift;
void main() {
    vec2 q=(rot(roll)*(P+jitter/res.y))*scale+center;
    vec2 z=q/vec2(1920.,1080.);
    z=1.-abs(1.-abs(z));
    vec3 c=texture(tex,z).rgb;
    vec3 m=textureLod(tex,z,1.6).rgb;
    vec3 b=textureLod(tex,z,3.4).rgb;
    vec3 o=textureLod(tex,z,5.3).rgb;
    float br=luma(c);
    float cold=ss(.003,.198,.54*(b.b-b.r)+.46*(o.b-o.r));
    float heat=ss(-.055,.176,.67*(b.r-b.g)+.33*(o.r-o.g)+.044*haze);
    float bare=ss(.182,.53,luma(b));
    vec3 crisp=.32*(c-m)+.162*(c-b)+.134*(c-o);
    // Gauge chroma at a coarser scale than luminance. Preserve blue-grey steam in the shadows.
    vec3 den=mix(c,mix(m,b,.4),.27*(1.-bare));
    vec3 chroma=mix(b-den,vec3(0.),.68);
    den+=chroma-vec3(luma(chroma));
    vec3 shade=den+crisp*(.153+.631*bare);
    shade-=vec3(.072,.121,.16)*haze*ss(.03,.51,br);
    float yw=ss(.06,.52,br);
    shade=max(shade-.048-.039*cold,vec3(.004));
    shade=clamp(shade,vec3(0.),vec3(1.5));
    shade*=1.013+.108*heat;
    shade=pow(shade,vec3(1.04,1.222,1.376));
    shade*=mix(vec3(.87,.902,.947),vec3(1.068,1.032,.93),heat);
    shade=mix(vec3(luma(shade)),shade,.68+.38*bare);
    vec3 outc=shade*(1.-cold*.729*(1.-ss(.382,.667,br)));
    outc+=vec3(.014,.021,.031)*haze;
    outc=mix(outc,c*vec3(.977,.942,.907),ss(.746,1.,br)*.56);
    outc*=1.-.124*ss(.18,.51,P.y);
    outc*=.966+.069*gaus((P.x-slide+P.y*.32)*3.);
    frag=vec4(outc,1.);
}
"""


def steel(e, f):
    t = sm(949.0, 1017.0, f)
    s = sm(974.0, 1014.0, f)
    swish = sm(1008.0, 1018.0, f)
    # Discrete, consecutive film negatives. The camera may move between shutter samples.
    frame = int(np.clip(round(f) - 702, 233, 356))
    cache = e.movies.setdefault("tongs", {})
    if frame not in cache:
        if len(cache) >= 3:
            cache.pop(next(iter(cache))).release()
        a = cv.imread(f"tmp/steel/f{frame:04}.jpg")
        if a is None:
            raise OSError(frame)
        cache[frame] = e.image(cv.cvtColor(a, cv.COLOR_BGR2RGB))
    # Keep the rim out of the gate. Roll the horizon gradually with the skewer.
    x = 1250.0 - 553.0 * sm(948.0, 1011.0, f) - 54.0 * swish
    angle = 0.071 + 0.011 * t + 0.015 * swish
    sc = 588.0 - 45.0 * t - 18.0 * s + 13.0 * swish
    y = 354.0 - 31.0 * t - 5.0 * s + 8.0 * swish
    e.screen(
        PLATE_MOVIE,
        [cache[frame]],
        center=(x, y),
        scale=sc,
        roll=angle,
        haze=0.89 * sm(991.0, 1015.0, f),
        slide=0.263 - 0.66 * t,
        drift=t,
    )
    # Physical smoke plates; nothing is attached to the metal tool.
    j = f - 948.0
    steam(
        e,
        44.0 + 0.55 * j,
        (-0.467, -0.146, 1.96, 1.207),
        0.169 + 0.236 * sm(990.0, 1010.0, f),
        (0.96, 0.92, 0.89),
    )
    sparks(e, f, 35, 0.41, 626, x0=0.02, y0=-0.262, span=1.74, spd=0.463, z0=-0.53)
    if swish > 0.01:
        whip(e, x=0.030 * swish, y=0.105 * swish, spin=0.019 * swish)
