# Slot assignment search for the Globasa print script: the Python reference and fallback of
# globasa_fast.anneal_slot / slot_cost (rust/globasa_fast/src/script_search.rs). No side effects on import.
#   cost(a) = sum_{i<m} unit[i, a_i] + confusion * sum_t sum_{i,j} W[t, i, j] Q[t, a_i, a_j] / 2
# a: glyph per symbol (movable symbols first, then fixed ones); unit: (m, K) per-glyph costs of the
# m movable symbols; W: (T, n, n) misreading weights and Q: (T, K, K) look-alike penalties, one pair
# per term (T = 1 for one slot; the rule-based search adds a term per reduced slot); close: (K, K) hard
# bans; strict: (T, n, n) symbol pairs under a hard distinctness constraint in term t, close_strict:
# (T, K, K) glyph pairs too alike for them (constrained optimisation, user: hard minimum distance for
# the risky pairs, not a penalty weight); fixed: [(symbol, glyph)]. Glyph 0 is the blank, never given
# to a movable symbol; a glyph with an infinite unit cost is not usable for that symbol. Q[t], close
# and close_strict[t] must be symmetric.
import numpy as np


def cost(a, W, Q, unit, confusion):
    m = len(unit)
    pair = sum(float((W[t] * Q[t][np.ix_(a, a)]).sum()) for t in range(len(W)))
    return float(unit[np.arange(m), a[:m]].sum() + confusion * pair / 2)


def violations(a, close, strict, close_strict):
    """Number of broken hard constraints (distinctness, close pairs, strict pairs) of assignment a."""
    n = len(a)
    v = 0
    for i in range(n):
        for j in range(i + 1, n):
            v += a[i] == a[j] or bool(close[a[i], a[j]])
            v += sum(bool(strict[t, i, j] and close_strict[t][a[i], a[j]]) for t in range(len(strict)))
    return int(v)


def _ok_at(a, i, close, strict, close_strict):
    others = np.delete(np.arange(len(a)), i)
    if close[a[i], a[others]].any() or (a[others] == a[i]).any():
        return False
    for t in range(len(strict)):
        hard = others[strict[t, i, others]]
        if len(hard) and close_strict[t][a[i], a[hard]].any():
            return False
    return True


def anneal_chain(W, Q, close, unit, fixed, seed, steps, confusion, t0, t1, strict=None, close_strict=None):
    """Heat-bath annealing (all candidates' cost changes at once) + swap moves; (cost, assignment)."""
    rng = np.random.default_rng(seed)
    m, K = unit.shape
    n = W.shape[1]
    if strict is None:
        strict = np.zeros((1, n, n), dtype=bool)
        close_strict = np.zeros((1, 1, 1), dtype=bool)
    a = np.empty(n, dtype=np.int64)
    for i, g in fixed:
        a[i] = g
    used = np.zeros(K, dtype=bool)
    used[0] = True
    for _, g in fixed:
        used[g] = True
    for i in range(m):                    # random distinct start among usable glyphs (finite unit cost)
        free = np.flatnonzero(~used & np.isfinite(unit[i]))
        a[i] = rng.choice(free) if len(free) else np.flatnonzero(~used)[0]
        used[a[i]] = True
    scale = None
    for step in range(steps):
        x = int(rng.integers(m))
        others = np.delete(np.arange(n), x)
        delta = unit[x] - unit[x, a[x]]
        for t in range(len(W)):
            wx = W[t, x, others]
            delta = delta + confusion * (Q[t][:, a[others]] @ wx - Q[t][a[x], a[others]] @ wx)
        bad = close[:, a[others]].any(1)
        for t in range(len(strict)):
            hard = others[strict[t, x, others]]
            if len(hard):
                bad |= close_strict[t][:, a[hard]].any(1)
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
            feasible = _ok_at(a, i, close, strict, close_strict) and _ok_at(a, j, close, strict, close_strict)
            d = cost(a, W, Q, unit, confusion) - before if feasible else np.inf
            if not (d < 0 or rng.random() < np.exp(-d / temp)):
                a[i], a[j] = a[j], a[i]
    return cost(a, W, Q, unit, confusion), a
