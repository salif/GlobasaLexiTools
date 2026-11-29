# Slot assignment search for the Globasa print script: the Python reference and fallback of
# globasa_fast.anneal_slot / slot_cost (rust/globasa_fast/src/script_search.rs). No side effects on import.
#   cost(a) = sum_{i<m} unit[i, a_i] + confusion * sum_{i,j} W[i, j] Q[a_i, a_j] / 2
# a: glyph per symbol (movable symbols first, then fixed ones); unit: (m, K) per-glyph costs of the
# m movable symbols; W: (n, n) misreading weights; Q: (K, K) look-alike penalties; close: (K, K) hard
# bans; fixed: [(symbol, glyph)]. Glyph 0 is the blank, never given to a movable symbol.
import numpy as np


def cost(a, W, Q, unit, confusion):
    m = len(unit)
    return float(unit[np.arange(m), a[:m]].sum() + confusion * (W * Q[np.ix_(a, a)]).sum() / 2)


def anneal_chain(W, Q, close, unit, fixed, seed, steps, confusion, t0, t1):
    """Heat-bath annealing (all candidates' cost changes at once) + swap moves; (cost, assignment)."""
    rng = np.random.default_rng(seed)
    m, K = unit.shape
    n = len(W)
    a = np.empty(n, dtype=np.int64)
    for i, g in fixed:
        a[i] = g
    a[:m] = rng.choice(np.arange(1, K), m, replace=False)
    scale = None
    for step in range(steps):
        x = int(rng.integers(m))
        others = np.delete(np.arange(n), x)
        wx = W[x, others]
        delta = unit[x] - unit[x, a[x]] + confusion * (Q[:, a[others]] @ wx - Q[a[x], a[others]] @ wx)
        bad = close[:, a[others]].any(1)
        bad[0] = True
        bad[a[others]] = True
        delta[bad] = np.inf
        fin = np.isfinite(delta)
        if not fin.any():
            continue
        if scale is None:
            scale = float(np.median(np.abs(delta[fin]))) or 1.
        temp = scale * t0 * (t1 / t0) ** (step / steps)
        p = np.zeros(K)
        p[fin] = np.exp(-(delta[fin] - delta[fin].min()) / temp)
        a[x] = rng.choice(K, p=p / p.sum())
        if step % 4 == 3 and m > 1:                                   # swap move (Metropolis)
            i, j = rng.choice(m, 2, replace=False)
            before = cost(a, W, Q, unit, confusion)
            a[i], a[j] = a[j], a[i]
            d = cost(a, W, Q, unit, confusion) - before
            if not (d < 0 or rng.random() < np.exp(-d / temp)):
                a[i], a[j] = a[j], a[i]
    return cost(a, W, Q, unit, confusion), a
