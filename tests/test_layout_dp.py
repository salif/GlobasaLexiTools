"""The print-script layout DP (print_script/layout_dp.py) against brute force on tiny grids.

    venv/bin/python -m pytest tests/test_layout_dp.py -q

With at most 3 parts every disjoint arrangement of rectangles is guillotine-separable (the pinwheel
needs at least 4 around a gap), so the DP optimum must equal the brute-force optimum.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "print_script"))
import layout_dp


def tables(seed, parts, cap):
    rng = np.random.default_rng(seed)
    G = {}
    for p in parts:
        t = np.full((cap + 1, cap + 1), np.inf)
        base = rng.random()
        for w in range(1, cap + 1):
            for h in range(1, cap + 1):
                # costs fall with size, with noise; some small sizes infeasible
                t[w, h] = base + 3 / (w * h) + .3 * rng.random() if w * h > 1 or rng.random() < .5 else np.inf
        G[p] = t
    return G


@pytest.mark.parametrize("parts", [("C", "V"), ("C", "V", "F")])
@pytest.mark.parametrize("seed", range(6))
def test_dp_matches_brute_force(parts, seed):
    width, height, cap = 4, 3, 4
    G = tables(seed, parts, cap)
    dp_cost, dp_zones = layout_dp.guillotine(G, width, height, parts, cap)
    bf_cost, _ = layout_dp.brute_force(G, width, height, parts, cap)
    assert dp_cost == pytest.approx(bf_cost)
    if dp_zones is not None:
        assert sorted(z[0] for z in dp_zones) == sorted(parts)


def test_dp_zones_are_disjoint_and_inside():
    parts = ("C", "m", "V", "F")
    G = tables(3, parts, 4)
    cost, zones = layout_dp.guillotine(G, 4, 4, parts, 4)
    for i, a in enumerate(zones):
        assert 0 <= a[1] < a[3] <= 4 and 0 <= a[2] < a[4] <= 4
        for b in zones[i + 1:]:
            assert a[3] <= b[1] or b[3] <= a[1] or a[4] <= b[2] or b[4] <= a[2]
