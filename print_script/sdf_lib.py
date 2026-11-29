# Dual contouring in 2-D (Ju et al. 2002) for signed distance fields on a pixel grid (no side effects).
# Used by sdf_glyphs.py (optimised glyphs) and reference_sdf.py (low-resolution SDFs of real scripts).
import math

import numpy as np


def dual_contour(phi):
    """Outline loops (lists of (x, y) in glyph-pixel units, pixel centres at integers) of {phi < 0}."""
    p = np.pad(phi, 1, constant_values=1.)
    h, w = p.shape
    gy, gx = np.gradient(p)
    verts = {}
    for y in range(h - 1):
        for x in range(w - 1):
            pts, nrm = [], []
            for (ya, xa), (yb, xb) in (((y, x), (y, x + 1)), ((y + 1, x), (y + 1, x + 1)),
                                       ((y, x), (y + 1, x)), ((y, x + 1), (y + 1, x + 1))):
                va, vb = p[ya, xa], p[yb, xb]
                if (va < 0) != (vb < 0):
                    t = va / (va - vb)
                    py, px = ya + t * (yb - ya), xa + t * (xb - xa)
                    ny = gy[ya, xa] * (1 - t) + gy[yb, xb] * t
                    nx = gx[ya, xa] * (1 - t) + gx[yb, xb] * t
                    nn = math.hypot(nx, ny) or 1.
                    pts.append((px, py))
                    nrm.append((nx / nn, ny / nn))
            if pts:
                A = np.array(nrm)
                b = np.array([n[0] * q[0] + n[1] * q[1] for n, q in zip(nrm, pts)])
                c = np.mean(pts, axis=0)
                reg = .05                                         # pulls a flat QEF to the mass point
                M = A.T @ A + reg * np.eye(2)
                v = np.linalg.solve(M, A.T @ b + reg * c)
                v = np.clip(v, [x, y], [x + 1, y + 1])
                verts[(y, x)] = (v[0] - 1, v[1] - 1)               # undo the padding
    # each sign-changing grid edge joins the two cells on either side of it
    segs = []
    for y in range(h):
        for x in range(w - 1):                                   # horizontal edges (y, x)-(y, x+1)
            if (p[y, x] < 0) != (p[y, x + 1] < 0) and (y - 1, x) in verts and (y, x) in verts:
                segs.append((verts[(y - 1, x)], verts[(y, x)]))
    for y in range(h - 1):
        for x in range(w):                                       # vertical edges (y, x)-(y+1, x)
            if (p[y, x] < 0) != (p[y + 1, x] < 0) and (y, x - 1) in verts and (y, x) in verts:
                segs.append((verts[(y, x - 1)], verts[(y, x)]))
    loops, adj = [], {}
    for a, b in segs:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen = set()
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [q for q in adj[cur] if q != prev and q not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            loop.append(cur)
        if len(loop) > 2:
            loops.append(loop)
    return loops


def dual_quads(phi):
    """Filled shape {phi < 0} reconstructed on the dual grid: for every inside sample, the quad through the
    dual-contouring vertices of its four surrounding cells (cell centre where a cell has no crossing).
    Their union is the reconstruction; no loop tracing, so saddle cells cannot join the wrong loops
    (the even-odd loop fill left wedge artifacts in C, D, O). Points in glyph-pixel units, pixel
    centres at integers."""
    p = np.pad(phi, 1, constant_values=1.)
    h, w = p.shape
    gy, gx = np.gradient(p)
    verts = {}
    for y in range(h - 1):
        for x in range(w - 1):
            pts, nrm = [], []
            for (ya, xa), (yb, xb) in (((y, x), (y, x + 1)), ((y + 1, x), (y + 1, x + 1)),
                                       ((y, x), (y + 1, x)), ((y, x + 1), (y + 1, x + 1))):
                va, vb = p[ya, xa], p[yb, xb]
                if (va < 0) != (vb < 0):
                    t = va / (va - vb)
                    py, px = ya + t * (yb - ya), xa + t * (xb - xa)
                    ny = gy[ya, xa] * (1 - t) + gy[yb, xb] * t
                    nx = gx[ya, xa] * (1 - t) + gx[yb, xb] * t
                    nn = math.hypot(nx, ny) or 1.
                    pts.append((px, py))
                    nrm.append((nx / nn, ny / nn))
            if pts:
                A = np.array(nrm)
                b = np.array([n[0] * q[0] + n[1] * q[1] for n, q in zip(nrm, pts)])
                c = np.mean(pts, axis=0)
                M = A.T @ A + .05 * np.eye(2)
                v = np.clip(np.linalg.solve(M, A.T @ b + .05 * c), [x, y], [x + 1, y + 1])
                verts[(y, x)] = (float(v[0]), float(v[1]))

    def vert(y, x):
        return verts.get((y, x), (x + .5, y + .5))
    quads = []
    for Y in range(1, h - 1):
        for X in range(1, w - 1):
            if p[Y, X] < 0:
                q = [vert(Y - 1, X - 1), vert(Y - 1, X), vert(Y, X), vert(Y, X - 1)]
                quads.append([(qx - 1, qy - 1) for qx, qy in q])
    return quads


def render_sdf(phi, scale):
    """Display an SDF the way SDF fonts are rendered (Green 2007, alpha-tested magnification): bilinear
    upsampling of the field by `scale` (sample = glyph-pixel centre), then coverage = smoothstep over one
    screen pixel around the zero level. Returns a float image in [0, 1] (1 = ink), shape (h*scale, w*scale)."""
    h, w = phi.shape
    ys = (np.arange(h * scale) + .5) / scale - .5                 # screen pixel centres in sample coordinates
    xs = (np.arange(w * scale) + .5) / scale - .5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    y1, x1 = np.clip(y0 + 1, 0, h - 1), np.clip(x0 + 1, 0, w - 1)
    ty = np.clip(ys - y0, 0, 1)[:, None]
    tx = np.clip(xs - x0, 0, 1)[None, :]
    f = (phi[np.ix_(y0, x0)] * (1 - ty) * (1 - tx) + phi[np.ix_(y0, x1)] * (1 - ty) * tx
         + phi[np.ix_(y1, x0)] * ty * (1 - tx) + phi[np.ix_(y1, x1)] * ty * tx)
    d = -f * scale                                                 # signed distance in screen pixels (+ inside)
    t = np.clip((d + .5), 0, 1)                                    # one-pixel smoothstep
    return t * t * (3 - 2 * t)
