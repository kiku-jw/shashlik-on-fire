"""Local coordinates are in units of frame height, toward the viewer is positive z."""

from math import cos, exp, pi, sin

import cv2 as cv
import moderngl as gl
import numpy as np

from glcore import GLSL, L, bell, grid_indices, mat, sm


def grid(w, h):
    y, x = np.mgrid[0:h, 0:w]
    return np.dstack((x / (w - 1), y / (h - 1))).astype("f4"), grid_indices(w, h)


def batch(e, key, vs, fs, make, fmt, names, tex, **kwargs):
    if key not in e.vbos:
        verts, idx = make()
        p = e.ctx.program(vertex_shader=GLSL + vs, fragment_shader=GLSL + fs)
        ifmt = (e.ctx.buffer(np.ascontiguousarray(verts, "f4").tobytes()), fmt, *names)
        a = e.ctx.vertex_array(
            p, [ifmt], index_buffer=e.ctx.buffer(np.ascontiguousarray(idx, "i4").tobytes())
        )
        e.vbos[key] = p, a
    p, a = e.vbos[key]
    e.state("", True)
    e.bind(p, tex, **kwargs)
    a.render(gl.TRIANGLES)


def loft(e):
    # Work from the outline of the crust. Find the free edges of the
    # triangulation and return them around the back in a rounded fillet.
    rgb = cv.imread("assets/last.png", -1)
    rgba = cv.cvtColor(rgb, cv.COLOR_BGRA2RGBA)
    e.raw["morsel"] = e.image(rgba)
    from pathlib import Path

    cache = Path("tmp/surface.npz")
    if cache.exists() and cache.stat().st_mtime > max(
        map(lambda i: Path(i).stat().st_mtime, ["assets/last_depth.png", "assets/last.png", __file__])
    ):
        with np.load(cache) as arr:
            return arr["vert"], arr["tri"]
    dep = cv.imread("assets/last_depth.png", -1)
    w = h = 402
    st, idx = grid(w, h)
    idx = idx.reshape(-1, 3)
    st = st.reshape(-1, 2)

    def sample(img, p=st):
        col = cv.remap(
            img,
            (p[:, 0] * img.shape[1] - 0.5).reshape(-1, w).astype("f4"),
            (p[:, 1] * img.shape[0] - 0.5).reshape(-1, w).astype("f4"),
            cv.INTER_LINEAR,
        )
        return col.ravel().astype("f4")

    a = sample(rgba[:, :, 3])
    depthfield = cv.GaussianBlur(
        cv.dilate(dep, cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))), (17, 17), 3.7
    )
    dep = sample(depthfield) / 65535.0
    inside = idx[(a[idx].mean(axis=1) > 0.508 * 255.0) & (a[idx].min(axis=1) > 8.0)]
    edges = np.sort(np.concatenate((inside[:, [0, 1]], inside[:, [1, 2]], inside[:, [2, 0]])), axis=1)
    ed, c = np.unique(edges, return_counts=True, axis=0)
    ids, ring = np.unique(ed[c == 1].ravel(), return_inverse=True)
    ring = ring.reshape(-1, 2)
    xy = ((st * np.array((461.0, 369.0)) + np.array((584.0, 405.0))) - np.array((836.0, 470.5))) / 941.0
    z = 0.046 + 0.209 * dep
    # A faint crinkling of the genuine rind and the last few millimetres of fat.
    g = cv.cvtColor(rgb[:, :, :3], cv.COLOR_BGR2GRAY)
    l = sample(cv.GaussianBlur(g, (7, 7), 1.8)) - sample(cv.GaussianBlur(g, (27, 27), 6.0))
    z += 0.000039 * l
    z = np.maximum(z, 0.135 + 0.039 * np.clip((st[:, 1] - 0.25) * 1.6, 0, 1))
    points = np.c_[xy * (1 - z[:, None] / L), z]
    center = np.array([-0.021, 0.156, 0.126])
    b = points[ids] - center
    uv = st[ids]
    v = [np.c_[points, st, np.zeros_like(z)]]
    tris = [inside]
    prev = ids[ring]
    for j in range(1, 17):
        t = j / 16.0
        fac = (1.0 + 0.108 * t) * (1.0 - t * t) ** 0.66
        pt = center + b * np.array([fac, fac, 1.0 - t])
        pt[:, 2] -= 0.159 * np.sin(t * pi * 0.5)
        # Round the bottom toward the bread, never extend through it.
        pt[:, 1] = np.minimum(pt[:, 1], 0.269 + 0.009 * t - 0.012 * pt[:, 0])
        p = uv + (np.array([0.475, 0.619]) - uv) * (0.014 + 0.45 * t)
        curr = ring + len(points) + (j - 1) * len(b)
        tris.extend([np.c_[prev, curr[:, 1]], np.c_[curr, prev[:, 0]]])
        v.append(np.c_[pt, p, np.full(len(b), t)])
        prev = curr
    vert, tri = np.vstack(v).astype("f4"), np.vstack(tris).astype("i4")
    np.savez(cache, vert=vert, tri=tri)
    return vert, tri


def about(point, m):
    return mat(*point) @ m @ mat(*(-np.asarray(point)))


def drop(f):
    d = f - 1035.06
    early = min(0.0, d)
    ride = max(0.0, -d)
    high = ride * 0.0257 - 0.000343 * ride * ride
    # Impact is on the low left edge. The right shoulder continues to
    # turn for another five frames, with minor compression of the fibres.
    pitch = 0.066 + 0.0053 * ride
    turn = 0.043 + 0.0106 * ride
    tilt = 0.045 + 0.010 * ride
    a = max(d, 0.0)
    pitch *= exp(-a * 0.182) * cos(0.373 * a)
    turn *= exp(-a * 0.213) * cos(0.31 * a)
    tilt *= exp(-a * 0.158) * cos(0.37 * a)
    press = 0 if d < 0 else 0.043 * sin(0.436 * a) * exp(-a * 0.222)
    tip = np.array([-0.096, 0.284, 0.231])
    M = mat(
        0.0032 * early + 0.0064 * sm(-1.0, 5.0, d) * (1.0 - sm(5.0, 17.0, d)),
        -high + 0.0064 * bell(d, 2.15, 2.2),
        0.0036 * ride + 0.0008 * press,
    )
    M = M @ about(
        tip, mat(rx=pitch, ry=turn, rz=tilt, s=1.0 + 0.59 * press, sy=1.0 - press, sz=1.0 + 0.67 * press)
    )
    return M, float(high), float(press)


def unitcam(f):
    # Ease off the descending macro track, carry along the rim,
    # then let the original camera catch the spin on the beat.
    k = sm(1011.0, 1048.0, f)
    u = sm(1039.0, 1091.0, f)
    v = sm(1080.0, 1139.0, f)
    l = sm(1129.0, 1154.0, f)
    h = sm(1142.0, 1152.0, f)
    roll = -0.097 + 0.111 * k + 0.059 * u - 0.090 * v - 0.457 * l + 0.051 * h
    ry = -0.088 + 0.125 * k + 0.042 * u - 0.141 * v - 0.088 * l
    rx = -0.013 + 0.033 * k - 0.042 * u + 0.041 * v + 0.015 * l
    scale = 2.445 - 0.193 * k - 0.515 * u - 0.422 * v - 0.348 * l
    x = -0.073 + 0.053 * k + 0.181 * u - 0.157 * v
    y = 0.154 + 0.024 * k - 0.218 * u + 0.079 * v
    x = -(x + 0.18 * ry) * scale + 0.148 * l
    y = -(y - 0.16 * rx) * scale + 0.048 * l - 0.014 * h
    zoom = mat(s=scale, sz=1.0)
    # Pan/tilt in camera space before applying film gate magnification.
    camera = mat(x, y) @ zoom @ mat(rx=rx, ry=ry, rz=roll)
    focus = (
        0.151
        + 0.074 * sm(1012.0, 1039.0, f)
        - 0.214 * sm(1056.0, 1081.0, f)
        + 0.135 * sm(1090.0, 1116.0, f)
        - 0.038 * l
    )
    return camera, roll, scale, focus
