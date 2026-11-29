# Guillotine dynamic programme for the print-script layout search (layout_search.py), as a pure module
# so tests can check it (tests/test_layout_dp.py). No side effects on import.
#   best(rect, parts) = min over vertical and horizontal cuts and over the ways the parts divide between
#   the two sides; one part alone in a rectangle costs G[part][w, h]; an empty rectangle costs 0.
import math
from functools import lru_cache


def guillotine(G, width, height, parts, cap):
    """Optimal guillotine layout of `parts` in a width x height rectangle (grid units).
    G[part] is indexable as G[part][w, h] for 1 <= w, h <= cap (larger sizes use the cap).
    Returns (cost, ((part, x0, y0, x1, y1), ...))."""
    parts = list(parts)

    @lru_cache(maxsize=None)
    def best(x0, y0, x1, y1, mask):
        if mask == 0:
            return 0., ()
        w, h = x1 - x0, y1 - y0
        out = (math.inf, None)
        bits = [i for i in range(len(parts)) if mask >> i & 1]
        if len(bits) == 1:
            p = parts[bits[0]]
            out = (float(G[p][min(w, cap), min(h, cap)]), ((p, x0, y0, x1, y1),))
        splits = [m for m in range(mask + 1) if m & mask == m]          # includes 0 and mask (empty side)
        for cut in range(x0 + 1, x1):
            for m in splits:
                a = best(x0, y0, cut, y1, m)
                if a[0] >= out[0]:
                    continue
                b = best(cut, y0, x1, y1, mask ^ m)
                if a[0] + b[0] < out[0]:
                    out = (a[0] + b[0], a[1] + b[1])
        for cut in range(y0 + 1, y1):
            for m in splits:
                a = best(x0, y0, x1, cut, m)
                if a[0] >= out[0]:
                    continue
                b = best(x0, cut, x1, y1, mask ^ m)
                if a[0] + b[0] < out[0]:
                    out = (a[0] + b[0], a[1] + b[1])
        return out

    return best(0, 0, width, height, (1 << len(parts)) - 1)


def brute_force(G, width, height, parts, cap):
    """Every placement of one axis-aligned rectangle per part, pairwise disjoint (guillotine or not)."""
    rects = [(x0, y0, x1, y1) for x0 in range(width) for x1 in range(x0 + 1, width + 1)
             for y0 in range(height) for y1 in range(y0 + 1, height + 1)]

    def disjoint(a, b):
        return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]

    best = (math.inf, None)

    def place(i, chosen, cost):
        nonlocal best
        if cost >= best[0]:
            return
        if i == len(parts):
            best = (cost, tuple(chosen))
            return
        p = parts[i]
        for r in rects:
            if all(disjoint(r, c[1:]) for c in chosen):
                w, h = r[2] - r[0], r[3] - r[1]
                place(i + 1, chosen + [(p,) + r], cost + float(G[p][min(w, cap), min(h, cap)]))

    place(0, [], 0.)
    return best
