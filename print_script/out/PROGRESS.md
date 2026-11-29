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
