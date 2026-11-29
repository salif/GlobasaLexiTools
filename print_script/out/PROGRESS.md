# Print script: progress while unattended

Plan: `~/.claude/plans/mossy-dreaming-bentley.md`. One entry per milestone, newest last.

## M0 Memory safety (done)
- **Freeze root cause:** a run with an 8,998-glyph pool needed about 10–14 GB:
  - K×K tables for 5 slots (D, Q, rotated, close, strict), reduction tables with K×K `uint64` and float64 temporaries built on import, and a Rust copy of every stacked table per rule combination;
  - `memlimit.py` caps at 40% of total RAM (12.4 GB), ignores the ~10 GB already in use, and can't stop native code at once.
- **New `print_script/membudget.py`:**
  - the budget is min(40% of RAM, MemAvailable − 3 GB);
  - every heavy stage prints its estimated peak and stops *before* allocating if over budget;
  - RLIMIT_DATA backstop (budget + 1 GB), so oversized allocations fail at once instead of swapping.
- **Lower peaks:**
  - reduction tables are lazy (only `assign.py` uses them), built in row blocks in float32;
  - Rust `anneal_slot` borrows the numpy buffers (zero copy; C-contiguous required and checked);
  - `pool_max` is back to 5,500.
- **Verified:** glyph_pool estimated 1.9 GB, measured peak 2.4 GB, 80 s. All 5 Rust-vs-Python search tests pass.

## M2 Statistics (computed; not yet wired into the search)
`print_script/slot_info.py` → `out/slot_info.json`. Choice when the slot is filled, Miller–Madow (95% bootstrap interval over the 24 sources), NSB, effective alternatives, and choice given the first consonant:

| Slot | bits | interval | NSB | alternatives | given first consonant |
|---|---|---|---|---|---|
| first consonant | 4.05 | 4.00–4.07 | 4.05 | 16.5 | — |
| final | 2.40 | 2.35–2.42 | 2.40 | 5.5 | 1.93 |
| vowel | 2.28 | 2.27–2.29 | 2.28 | 4.9 | 2.12 |
| r/l/y/w mark | 1.91 | 1.86–1.94 | 1.90 | 3.7 | **1.08** |

- **The estimators agree within 0.06 bits,** so the corpus is large enough for these quantities.
- **Layout implications:**
  - the r/l/y/w mark is clearly the low-choice part, especially given the first consonant (*tr pr kr bl*), so it should be small or marginal;
  - a filled final carries slightly more choice than a vowel.
- **Surendran–Niyogi functional load** ranks pairs much as the current misreading measure does (Spearman 0.93 first consonant, 0.96 vowel, 0.86 final, 1.0 mark). Kept the current measure; the comparison is recorded here.
- **Top biphones:** *tr pr kr sy bl* (first consonant + mark), *ka li ta ma sa*, *en an in on ul*.

## M1 Pending work stabilised (done)
- **Full pipeline on the hand-made block layout** with the new strokes (sweeps, hooks, ticks), at most 2 segments and 2 pen strokes per glyph, and consonants filling their slot. Pool 5,500 shapes.
  - Without the tengwaritis cap, 11 of 20 consonants use the stem template, since a stem is an easy way to fill a slot both ways. The cap (4) costs 8% (λ ≈ 0.09).
  - Memory: rule search estimated 2.3 GB, peak 2.0 GB.
- **Tejameskri benchmark,** by the optimiser's own measures (biased towards them):
  - consonants 4.60 against the optimiser's 2.85, with no constraint broken; worst pair *j/m*, its two H variants;
  - its vowel marks (dot or bar above or below) cost 7.64 against 0.87, because a 180° turn swaps *i/e* and *u/o*. Tejameskri wasn't designed for rotated lines;
  - the **inherent-*a*** variant of the optimiser's vowels is slightly better (0.853 against 0.868).
- **Commits:** `5b91b9c` (zero-copy Rust), `0d75c8b` (memory safety, strokes, two-stroke glyphs, slot fill), `21ec88f` (slot information).

## M3/M4 Layout search by dynamic programming (done)
`layout_search.py` → `out/layouts.json`, using `layout_dp.py` (checked against brute force: 13 tests pass).
- **Slot cost tables:** a reduced pool of 2,000 shapes, rendered in zones of every size on a 1/8-em grid (64 sizes, cached). One observer scale for all sizes. The Rust search runs per slot and stroke style (square, square + arcs, full), with the hard constraints and letter frequencies given filled. Takes 7 min, peak 1.9 GB.
- **First run exposed two missing constraints** (now added):
  1. **Minimum zone size, 2 grid steps (0.25 em).** A 1/8-em zone leaves 1/16 em after the gutter, less than the pen, and letters there differ only by blob position. The DP had built four vertical strips per block.
  2. **Zone proportions by choice:** at most 1:2 for the first consonant, 1:4 for vowel and final, unrestricted for the r/l/y/w mark, so only the low-choice part may become a thin marginal band.
- **Results:**
  - **The square style is infeasible everywhere:** straight lines alone can't give 20 distinct consonants that fill their zones.
  - **The best square block (cell 1.0 em, full style) is Hangul-like:** first consonant on the left (0.5 × 0.75 em), the r/l/y/w mark as a thin band above it (0.5 × 0.25), vowel top-right and final bottom-right (0.5 × 0.5 each). It follows the statistics: the low-choice mark is marginal, and the final, with as much choice as the vowel, gets an equal zone. Legibility 5.98, area 1.60 per syllable.
  - **Linear layouts are more compact at equal legibility,** because they only spend width on the parts a syllable has and use Latin's tighter line pitch (1.35 against 1.6 em, working values). The best within the budget: linear, square + arcs, x-height 1.0 em, first consonant 0.625 em, mark 0.25, vowel 0.375, final 0.25. Legibility 5.78, area 1.39.
  - **The hand-made layout is infeasible under the new minimum:** its r/l/y/w zone is only 0.16 em tall, so the current marks were too small. **Decision** (for review): the legibility budget now refers to the best square block.
- **The slot cost tables aren't perfectly monotone in zone size** (search noise; 6–30 cells per slot). The DP uses a monotone envelope for every part except the first consonant, whose letters must fill their zone.

## M5 Finalists through the full pipeline (done)
`finalists.py` → `out/layout_<n>.json`, `out/finalists.json`, and three runs on `review.html` (`2026-11-29_164710`, `_165219`, `_165741`). Total 15.5 min, peak 2.4 GB.

| # | Layout | Final cost | Tengwaritis cap |
|---|---|---|---|
| 2 | most legible block: cell 1.25 em; first consonant left (0.625 × 1); mark band top-right; final and vowel side by side below it | 4.152 | met (λ 0.08) |
| 1 | **square block, Hangul-like:** mark band above the first consonant; vowel over final on the right | **3.989** | met (λ 0.09) |
| 0 | linear, square + arcs: four full-height letters in a row | 7.114 | **not met** (5 letters even at λ 10) |

- **The linear finalist is the most compact** and looks like a compact alphabetic script. But with only lines and arcs, its full-height zones leave too few non-stem shapes for 20 consonants: the tengwaritis cap can't be met there, and that drives its high final cost.
- **The square block reads like an abugida,** with small vowel marks top right; its texture is airier and less even.
- **For your review:** compare the samples on `review.html`. The layout search favours linear on area and the square block on final cost once the coupling between first-consonant and reduced forms is included.
- **Note:** `out/` and the cache now hold finalist 0 (it ran last). A plain `make -C print_script` (no layout) rebuilds the hand-made layout's tables first (~1.5 min).

## M6 Pixel-first glyphs (binary done; SDF running)
`pixel_glyphs.py` → `out/pixel_glyphs.json`, `out/pixel_key.png`. Layout: the Hangul-like square block from the DP, at 16 px per em. Zones: first consonant 7×11 px, mark 7×3, vowel and final 7×7.
- **Constraints (all hard):**
  - 1-px strokes, one connected shape, at most 2 strokes, open counters;
  - easy to write: at most 4 corners, no near-retrace sharper than 20° (sharp *A*-like apexes allowed, your request);
  - first consonants fill their zone; no 180° twins; strict pairs kept apart.
  - Geometry from **digital straight segments**, and complexity measured on the rendered traced form, so staircases count as no detail (your question on assessing shapes cleanly on a grid).
- **Results** (same observer and cost; all glyphs valid, no constraint broken):

| Slot | Pixel font | Traced print form | Current stroke alphabet |
|---|---|---|---|
| first consonant | **5.28** | 6.87 | 8.85 |
| r/l/y/w mark | **1.23** | 1.27 | 1.45 |
| vowel | **2.07** | 2.78 | 2.72 |
| final | **1.89** | 2.05 | 2.34 |

- **The pixel font looks like a genuine sprite script.** The marks became the simplest shapes (a tick, two corners, a small box), as low choice predicts. The traced print forms are angular, because the straight-segment tracing has no curves yet. A few first consonants still look scribbly.
- **Bug found and fixed:** invalid rasterised starts were "repaired" by random pixel flips, which leaves noise; such starts are now seeded from other valid pool shapes (`.wolf/buglog.json`).
