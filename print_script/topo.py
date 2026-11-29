# Stroke-graph topology for the Globasa print script (no side effects on import).
# A glyph's strokes form a multigraph on the grid nodes. Its topological form smooths away bends
# (degree-2 vertices) and ignores curvature, so an L, a U and a straight line are one class.
# Reduced forms of a consonant (medial, final, half) may only remove features of its full (onset)
# form, by deleting strokes or collapsing them (user, 2026-11-29): the reduced form's topological
# graph must be a MINOR of the full form's (deletions + contractions), where a stroke may also be
# cut open in its middle (an O opens to a C; topologically a subdivision then a deletion).
# A tree collapses to a dot.
import functools
import itertools


def graph(shape, prims):
    """(vertex count, edge tuple) of a shape; the dot is one vertex, the blank None."""
    if not shape:
        return None
    if shape[0] == "dot":                # a dot at any node
        return canon(1, ())
    nodes = sorted({v for e in shape for v in prims[e][:2]})
    ix = {v: i for i, v in enumerate(nodes)}
    edges, n = [], len(nodes)
    for e in shape:
        a, b, kind = prims[e][:3]
        if isinstance(kind, str) and kind[:2] == "tk":        # tick: node a to a free end
            edges.append((ix[a], n))
            n += 1
        elif isinstance(kind, str) and kind[:2] == "hk":      # hook: a to b, then on to a free end
            edges += [(ix[a], ix[b]), (ix[b], n)]
            n += 1
        else:
            edges.append((ix[a], ix[b]))
    return canon(n, tuple(edges))


def _smooth(n, edges):
    """Remove degree-2 vertices whose two edge ends are not one loop; returns (n, edges)."""
    edges = [tuple(e) for e in edges]
    while True:
        deg = [0] * n
        for a, b in edges:
            deg[a] += 1
            deg[b] += 1
        v = next((v for v in range(n) if deg[v] == 2 and (v, v) not in edges), None)
        if v is None or n == 1:
            return n, edges
        inc = [e for e in edges if v in e]
        if len(inc) != 2:
            return n, edges
        ends = [e[1] if e[0] == v else e[0] for e in inc]
        rest = [e for e in edges if v not in e] + [tuple(sorted(ends))]
        # drop vertex v, renumber
        edges = [tuple(sorted((a - (a > v), b - (b > v)))) for a, b in rest]
        n -= 1


@functools.lru_cache(maxsize=None)
def canon(n, edges):
    """Canonical (n, sorted edges) after smoothing, minimised over vertex relabellings."""
    n, edges = _smooth(n, edges)
    best = None
    for perm in itertools.permutations(range(n)):
        key = tuple(sorted(tuple(sorted((perm[a], perm[b]))) for a, b in edges))
        if best is None or key < best:
            best = key
    return n, best


def _connected(n, edges):
    if n <= 1:
        return True
    seen, todo = {0}, [0]
    while todo:
        v = todo.pop()
        for a, b in edges:
            for x, y in ((a, b), (b, a)):
                if x == v and y not in seen:
                    seen.add(y)
                    todo.append(y)
    return len(seen) == n


@functools.lru_cache(maxsize=None)
def minors(g):
    """All connected topological minors of canonical graph g, g included."""
    out, todo = {g}, [g]
    while todo:
        n, edges = todo.pop()
        for i, (a, b) in enumerate(edges):
            rest = edges[:i] + edges[i + 1:]
            # delete the stroke; drop vertices left without strokes (keep at least one vertex)
            used = sorted({v for e in rest for v in e}) or [0]
            ix = {v: k for k, v in enumerate(used)}
            cand = [(len(used), tuple(tuple(sorted((ix[x], ix[y]))) for x, y in rest))]
            if a != b:                       # collapse the stroke: merge b into a
                m = [tuple(sorted((a if x == b else x, a if y == b else y))) for x, y in rest]
                m = [tuple(sorted((x - (x > b), y - (y > b)))) for x, y in m]
                cand.append((n - 1, tuple(m)))
            # cut a piece out of the stroke's middle: two loose ends remain (an O opens to a C)
            cand.append((n + 2, rest + ((a, n), (b, n + 1))))
            for cn, ce in cand:
                if _connected(cn, ce):
                    c = canon(cn, ce)
                    if c not in out:
                        out.add(c)
                        todo.append(c)
    return frozenset(out)


def edge_count(g):
    return len(g[1])
