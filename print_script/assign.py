# Assign pool glyphs to the symbols of each slot of the Globasa print script (Python reference search).
# Cost of a slot assignment a (symbol -> pool glyph):
#   sum_x f_x * complexity(a_x)/mean                       simple glyphs for frequent symbols
#   + CONFUSION * sum_{x<y} W_xy * Q(a_x, a_y)             look-alikes cost by misreading %
#   + TIE * sum_x f_x * write_ms(a_x)/mean                 tie-breaker: quick, one-stroke glyphs
#   + CONSISTENCY * sum_x dis(a_x, partner glyph of x)     a consonant keeps a similar form in every
#     position (user): onset <-> medial, final, half; flat per letter, so where compactness weighs
#     little (rare positions) the onset form wins. A reduced form may only DROP strokes of the onset
#     form (user): identical 0, REMOVE_COST per dropped stroke, MINOR_COST for another topological
#     minor (features collapsed or cut, user; topo.py); otherwise .5 + .5 x topological distance
# The consistency terms depend only on the partner slot's current glyphs, so each slot stays a
# per-glyph (unit) cost: slots are solved in ROUNDS of coordinate descent, onset first.
# f = symbol rate per block (block_stats.json), W = misreading % (+ FLOOR future risk), Q = P + Pr + Pr^T,
# P = exp(-D^2 / 2 tau^2) upright, Pr the same for glyph i rotated 180 deg against glyph j (boustrophedon).
# Hard: glyphs distinct; no pair closer than HARD_TAU * tau upright or rotated; blank only for the empty symbol.
# Search: print_script/search.py (Python reference) or globasa_fast.anneal_slot (Rust), RESTARTS chains.
# Inputs: print_script/out/block_stats.json, print_script/cache/ (glyph_pool.py).
# Writes print_script/out/assignment.json.
import json
import multiprocessing
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blockgram as B
sys.path.insert(0, B.ROOT)
from fast_ext import fast
import search

from problem import *       # settings, stats, meta, slot_problem, reduction_tables (problem.py)

reduction_cost = reduction_tables()


_K = len(meta["shapes"])
membudget.check("assign (5 slots + reduction tables)",
                5 * (membudget.table_bytes(_K) + 2 * membudget.table_bytes(_K, 1))
                + membudget.table_bytes(_K) + slot_problem_bytes(_K))
problems = {slot: slot_problem(slot) for slot in SYMBOLS}
chosen = {}                       # slot -> {symbol: glyph}


def consistency_unit(slot, names, m):
    """(m, K) pull of each symbol towards a reduction of its onset form (or, for the onset slot,
    towards a form that its reduced forms in the other slots are reductions of)."""
    extra = np.zeros((m, reduction_cost.shape[0]), dtype=np.float32)
    partners = [s for s in chosen if s != slot and (slot == "onset" or s == "onset")]
    for i, x in enumerate(names[:m]):
        for s in partners:
            if x in chosen[s]:
                g = chosen[s][x]
                extra[i] += CONSISTENCY * (reduction_cost[g] if slot == "onset" else reduction_cost[:, g])
    return extra


def solve(slot):
    names, f, W, Q, close, unit, fixed, strict, close_strict = problems[slot]
    unit = unit + consistency_unit(slot, names, len(unit))
    if fast is not None and hasattr(fast, "anneal_slot"):
        runs = fast.anneal_slot(W[None], Q[None], close, unit, [list(p) for p in fixed], SEED, RESTARTS,
                                STEPS, CONFUSION, T0, T1, strict[None], close_strict[None])
    else:                         # independent chains on all cores (fork: the tables are shared)
        global _job
        _job = (W, Q, close, unit, fixed, strict, close_strict)
        with multiprocessing.get_context("fork").Pool(min(RESTARTS, os.cpu_count() or 1)) as pool:
            runs = pool.map(_chain, range(RESTARTS))
    runs.sort(key=lambda r: r[0])
    return runs, unit


_job = None


def _chain(r):
    W, Q, close, unit, fixed, strict, close_strict = _job
    return search.anneal_chain(W[None], Q[None], close, unit, fixed, SEED + r, STEPS, CONFUSION, T0, T1,
                               strict[None], close_strict[None])


result = {"settings": {"CONFUSION": CONFUSION, "TIE": TIE, "FLOOR": FLOOR,
                       "TAU_FACTOR": TAU_FACTOR, "HARD_TAU": HARD_TAU, "RESTARTS": RESTARTS,
                       "STEPS": STEPS, "CONSISTENCY": CONSISTENCY, "ROUNDS": ROUNDS,
                       "STRICT_PCT": STRICT_PCT, "STRICT_TAU": STRICT_TAU,
                       "pool_key": meta["key"]},
          "search": "rust globasa_fast.anneal_slot" if fast is not None and hasattr(fast, "anneal_slot")
          else "python (fallback: globasa_fast.anneal_slot not built)",
          "slots": {}}
for rnd in range(ROUNDS):
    for slot in SYMBOLS:
        t = time.time()
        names, f, W, Q, close, _, fixed, strict, close_strict = problems[slot]
        runs, unit = solve(slot)
        best_cost, a = runs[0][0], np.asarray(runs[0][1])
        chosen[slot] = {names[i]: int(a[i]) for i in range(len(names))}
        m = len(unit)
        comp = float(unit[np.arange(m), a[:m]].sum())
        conf = best_cost - comp
        broken = search.violations(a, close, strict[None], close_strict[None])
        pairs = sorted(((float(W[i, j] * Q[a[i], a[j]]), names[i], names[j])
                        for i in range(len(names)) for j in range(i + 1, len(names))), reverse=True)[:5]
        result["slots"][slot] = {
            "cost": best_cost, "unit_terms": comp, "confusion": conf, "violated_constraints": broken,
            "strict_pairs": int(np.triu(strict, 1).sum()),
            "restart_costs": [round(r[0], 4) for r in runs],
            "glyphs": {names[i]: {"shape": int(a[i]), "edges": meta["shapes"][a[i]],
                                  "complexity": round(meta["complexity"][slot][a[i]], 2),
                                  "pen_lifts": meta["pen_lifts"][a[i]],
                                  "write_ms": round(meta["write_ms"][a[i]]),
                                  "rate": float(f[i]) if i < m else None}
                       for i in range(len(names))},
            "worst_pairs": [[p[1], p[2], round(p[0], 4)] for p in pairs],
        }
        print(f"round {rnd + 1} {slot:6} cost {best_cost:.3f} (unit {comp:.3f}, confusion {conf:.3f}) "
              f"restarts {runs[0][0]:.3f}..{runs[-1][0]:.3f}  strict pairs {int(np.triu(strict, 1).sum())}, "
              f"violated {broken}  {time.time() - t:.1f}s")
relation = {}
for s in SYMBOLS:
    if s == "onset":
        continue
    rel = {}
    for x, g in chosen[s].items():
        if x == EMPTY or x not in chosen["onset"]:
            continue
        full = chosen["onset"][x]
        rel[x] = ("same" if g == full else "dropped strokes" if 0 < reduction_cost[g, full] < MINOR_COST
                  else "minor" if reduction_cost[g, full] < .5 else "other")
    relation[s] = rel
result["relation_to_onset_form"] = relation
with open(os.path.join(OUT, "assignment.json"), "w", encoding="utf8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=1)
for s, rel in relation.items():
    print(f"{s:6}", " ".join(f"{x}:{r}" for x, r in rel.items()))
print(result["search"])
