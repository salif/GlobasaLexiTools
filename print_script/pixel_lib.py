# Grid geometry for pixel glyphs (pixel_glyphs.py, hybrid_glyphs.py); no side effects beyond imports.
# Topology exact on the grid (8-connected ink, 4-connected background); geometry from maximal digital
# straight segments of the traced skeleton (Debled-Rennesson & Reveilles 1995); writing time with the
# shorthand's Cao & Zhai stroke model (glyph_lib.SG).
import math

import numpy as np

import glyph_lib as GL

MIN_HOLE = 2
MAX_PARTS = 2                 # separate parts (calibrate_sdf.py: Latin i j, Kana ハ ニ)
MAX_GENUS = 2                 # counters (user: genus limited to what two strokes take, one closed counter each)
MAX_CORNERS = 4               # easy to write (user): at most this many corners
CORNER_DEG = 35               # a turn of at least this between digital straight segments is a corner
MIN_TURN_DEG = 20             # no near-retrace; sharp apexes like A (~40 deg) stay allowed (user)
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def pixel_graph(g):
    """Adjacency of ink pixels: orthogonal neighbours, plus diagonal ones unless an orthogonal path of
    two steps already joins them (so a thin line's corners don't form triangles)."""
    pts = list(zip(*np.nonzero(g)))
    S = set(pts)
    adj = {p: set() for p in pts}
    for (y, x) in pts:
        for dy, dx in NB8:
            q = (y + dy, x + dx)
            if q not in S:
                continue
            if dy and dx and ((y + dy, x) in S or (y, x + dx) in S):
                continue
            adj[(y, x)].add(q)
    return adj


def path_geometry(g):
    """(corners, sharpest interior angle in degrees, writing time in ms) of a glyph's skeleton path."""
    lines = skeleton_lines(g)
    corners, sharpest, t = 0, 180., 0.
    h, w = g.shape
    for line in lines:
        pts = [(x * (w - 1) / max(w, h), y * (h - 1) / max(w, h)) for x, y in line]   # true proportions
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            d = math.degrees(math.atan2(-(y1 - y0), x1 - x0)) % 360
            t += GL.SG.stroke_time((d, math.hypot(x1 - x0, y1 - y0) * 2, 0))       # box = 2 stroke units
        for a, b, c in zip(pts, pts[1:], pts[2:]):
            v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
            n1, n2 = math.hypot(*v1), math.hypot(*v2)
            if n1 and n2:
                ang = math.degrees(math.acos(max(-1, min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))))
                if 180 - ang >= CORNER_DEG:                  # a corner; smaller turns follow a curve
                    corners += 1
                sharpest = min(sharpest, ang)
    strokes = max(1, len(lines))
    t += GL.PARAMS["corner_ms"] * corners + GL.PARAMS["lift_ms"] * (strokes - 1)
    return corners, sharpest, t


def open_counters(ink, max_genus=MAX_GENUS):
    """Lower the genus to max_genus by opening counters, the smallest first, each by removing ONE ink pixel
    on its rim that opens it without splitting the glyph (human simplification: remove a feature)."""
    import scipy.ndimage
    ink = ink.astype(bool).copy()

    def counters(m):
        bg, nb = scipy.ndimage.label(~m)
        edge = set(np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]])))
        return bg, [i for i in range(1, nb + 1) if i not in edge]

    def parts(m):
        return scipy.ndimage.label(m, structure=np.ones((3, 3)))[1]
    p0 = parts(ink)
    while True:
        bg, holes = counters(ink)
        if len(holes) <= max_genus:
            return ink
        holes.sort(key=lambda i: (bg == i).sum())
        rim = scipy.ndimage.binary_dilation(bg == holes[0]) & ink
        for y, x in zip(*np.nonzero(rim)):
            trial = ink.copy()
            trial[y, x] = False
            if len(counters(trial)[1]) == len(holes) - 1 and parts(trial) <= p0:
                ink = trial
                break
        else:
            return ink                                          # (fallback: no single pixel opens it)


def valid(g, part):
    """Hard constraints for one glyph (empty grids only for the empty symbol)."""
    if g.sum() == 0:
        return False
    if (g[:-1, :-1] & g[1:, :-1] & g[:-1, 1:] & g[1:, 1:]).any():        # 1-px strokes
        return False
    adj = pixel_graph(g)
    # up to MAX_PARTS separate parts (calibrated on real scripts: Latin i j, Kana ハ ニ have two), and
    # at most 2 strokes in all: each part needs max(1, odd-degree pixels / 2) strokes
    left, strokes, parts = set(adj), 0, 0
    while left:
        start = left.pop()
        comp, todo = {start}, [start]
        while todo:
            p = todo.pop()
            for q in adj[p] - comp:
                comp.add(q)
                todo.append(q)
        left -= comp
        parts += 1
        strokes += max(1, sum(len(adj[p]) % 2 for p in comp) // 2)
    if parts > MAX_PARTS or strokes > 2:
        return False
    # counters: background components not touching the border must have >= MIN_HOLE pixels
    bg = ~g.astype(bool)
    lab = np.zeros(g.shape, dtype=int)
    n, genus = 0, 0
    for y in range(g.shape[0]):
        for x in range(g.shape[1]):
            if bg[y, x] and not lab[y, x]:
                n += 1
                stack, size, edge = [(y, x)], 0, False
                lab[y, x] = n
                while stack:
                    cy, cx = stack.pop()
                    size += 1
                    edge |= cy in (0, g.shape[0] - 1) or cx in (0, g.shape[1] - 1)
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < g.shape[0] and 0 <= nx < g.shape[1] and bg[ny, nx] and not lab[ny, nx]:
                            lab[ny, nx] = n
                            stack.append((ny, nx))
                if not edge and size < MIN_HOLE:
                    return False
                genus += not edge
    if genus > MAX_GENUS:
        return False
    corners, sharpest, _ = path_geometry(g)                              # easy to write
    if corners > MAX_CORNERS or sharpest < MIN_TURN_DEG:
        return False
    if part == "onset":                                                  # fill the zone
        ys, xs = np.nonzero(g)
        h, w = g.shape
        if ys.min() > 0 or ys.max() < h - 1 or xs.min() > 0 or xs.max() < w - 1:
            return False
        cy, cx = (h - 1) / 2, (w - 1) / 2
        quads = {(y > cy, x > cx) for y, x in zip(ys, xs) if y != cy and x != cx}
        if len(quads) < 3 or abs(ys.mean() - cy) > .25 * h or abs(xs.mean() - cx) > .25 * w:
            return False
    return True


def skeleton_lines(g):
    """Trace the thin pixel graph into polylines (unit box), simplified by Douglas-Peucker."""
    adj = pixel_graph(g)
    h, w = g.shape
    used, lines = set(), []
    nodes = [p for p in adj if len(adj[p]) != 2] or list(adj)[:1]
    for s in nodes:
        for q in adj[s]:
            if (s, q) in used:
                continue
            path, prev, cur = [s], s, q
            used |= {(s, q), (q, s)}
            while True:
                path.append(cur)
                nxt = [r for r in adj[cur] if r != prev]
                if len(adj[cur]) != 2 or not nxt or (cur, nxt[0]) in used:
                    break
                used |= {(cur, nxt[0]), (nxt[0], cur)}
                prev, cur = cur, nxt[0]
            lines.append(dss_vertices(path))
    if not lines and adj:
        lines = [[next(iter(adj))]]
    return [[(x / max(1, w - 1), y / max(1, h - 1)) for y, x in line] for line in lines]


def is_dss(pts):
    """Digital straight segment test (naive 8-connected line through the end points): every pixel's
    offset a*x - b*y from the end points' line lies within one lattice band of width max(|a|, |b|)
    (Debled-Rennesson & Reveilles 1995; recognition simplified to the end-point direction)."""
    (y0, x0), (y1, x1) = pts[0], pts[-1]
    a, b = y1 - y0, x1 - x0
    if a == 0 and b == 0:
        return True
    v = [a * (x - x0) - b * (y - y0) for y, x in pts]
    return max(v) - min(v) < max(abs(a), abs(b))


def dss_vertices(path):
    """Vertices of the path split greedily into maximal digital straight segments: no tolerance
    parameter, and staircases of a straight or diagonal run stay one segment."""
    if len(path) < 3:
        return list(path)
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = i + 1
        while j + 1 < len(path) and is_dss(path[i:j + 2]):
            j += 1
        out.append(path[j])
        i = j
    return out


def douglas_peucker(pts, eps):
    if len(pts) < 3:
        return pts
    (y0, x0), (y1, x1) = pts[0], pts[-1]
    dmax, k = 0., 0
    for i in range(1, len(pts) - 1):
        y, x = pts[i]
        num = abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0))
        d = num / max(1e-9, math.hypot(x1 - x0, y1 - y0))
        if d > dmax:
            dmax, k = d, i
    if dmax <= eps:
        return [pts[0], pts[-1]]
    return douglas_peucker(pts[:k + 1], eps)[:-1] + douglas_peucker(pts[k:], eps)


def zhang_suen(img):
    """Zhang-Suen thinning (1984) of a binary image to a one-pixel skeleton."""
    img = img.copy().astype(np.uint8)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1)
            rm = []
            for y, x in zip(*np.nonzero(img)):
                n = [p[y, x + 1], p[y, x + 2], p[y + 1, x + 2], p[y + 2, x + 2], p[y + 2, x + 1], p[y + 2, x],
                     p[y + 1, x], p[y, x]]
                b = sum(n)
                a = sum(n[i] == 0 and n[(i + 1) % 8] == 1 for i in range(8))
                if 2 <= b <= 6 and a == 1:
                    if step == 0 and n[0] * n[2] * n[4] == 0 and n[2] * n[4] * n[6] == 0:
                        rm.append((y, x))
                    if step == 1 and n[0] * n[2] * n[6] == 0 and n[0] * n[4] * n[6] == 0:
                        rm.append((y, x))
            for y, x in rm:
                img[y, x] = 0
            changed |= bool(rm)
    return img
