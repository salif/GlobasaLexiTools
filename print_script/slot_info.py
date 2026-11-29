# Information per slot of the Globasa block grammar, estimated as the literature does (plan M2; user:
# sizes follow the CHOICE in a slot, not how often it is filled; bigrams used in a literature-grounded
# way). References are working references, to be checked against the sources:
#   Shannon 1951 (n-gram conditional entropy); Miller 1955 (bias correction); Nemenman, Shafee & Bialek
#   2002 (NSB estimator); Vitevitch & Luce 1999/2004 (positional segment frequency, biphone probability,
#   log-frequency weighted); Surendran & Niyogi 2006 after Hockett 1955 (entropy-based functional load).
# Per slot, over the cases where the slot is FILLED (empty symbol excluded, renormalised):
#   H(slot | filled): plug-in, Miller-Madow and NSB, perplexity 2^H;
#   H(slot | each other part of the same block, filled): choice in context (conditional entropy);
#   biphone probabilities of adjacent parts in the block, log10-frequency weighted (Vitevitch & Luce);
#   functional load FL(x, y) = (H(W) - H(W merged x=y in that slot)) / H(W) over the word distribution,
#   and its Spearman correlation with the current misreading measure (block_stats.json) for comparison.
# Corpus weighting as block_stats.py: Doxo_passages.tmx, sources weighted evenly. Bias-corrected
# estimators need integer counts: they use raw token counts; plug-in values use the even weighting.
# Uncertainty: bootstrap over the sources (resampled with replacement), percentile intervals.
# Writes print_script/out/slot_info.json.
import collections
import json
import math
import os
import re
import sys

import numpy as np
from scipy import special, stats as sstats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blockgram as B

OUT = os.path.join(B.ROOT, "print_script", "out")
BOOTSTRAP, SEED = 200, 7
SLOTS = {"onset": 1, "medial": 2, "vowel": 3, "final": 4}      # index into ("B", on, med, v, fin)
ALPHABET = {"onset": len(B.CONSONANTS), "medial": 4, "vowel": 5, "final": 7}
TU_RE = re.compile(r"<tu\b.*?</tu>", re.S)
CTX_RE = re.compile(r'x-context">(.*?)<')
SEG_RE = re.compile(r'xml:lang="glb">\s*<seg>(.*?)</seg>', re.S)
TAG_RE = re.compile(r"<[^>]+>")

parses = B.load_parses()
with open(os.path.join(B.ROOT, "Doxo_passages.tmx"), encoding="utf8") as fh:
    tmx = fh.read()
by_source = collections.defaultdict(collections.Counter)
for tu in TU_RE.findall(tmx):
    seg = SEG_RE.search(tu)
    if seg:
        ctx = CTX_RE.search(tu)
        src = ctx[1] if ctx else "?"
        by_source["Pilpil" if src.startswith("Pilpil") else src].update(
            B.WORD_RE.findall(TAG_RE.sub(" ", seg[1]).lower()))
del tmx
sources = sorted(by_source)
elements = {}


def blocks(word):
    if word not in elements:
        elements[word] = [e for e in B.word_elements(word, parses)[0] if e[0] == "B"]
    return elements[word]


# ---- estimators ----
def plugin(p):
    p = np.asarray([v for v in p if v > 0], dtype=float)
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())


def miller_madow(counts):
    counts = np.asarray([c for c in counts if c > 0], dtype=float)
    n = counts.sum()
    return plugin(counts) + (len(counts) - 1) / (2 * n * math.log(2))


def nsb(counts, K):
    """NSB entropy (bits): posterior mean over Dirichlet(beta) mixtures with the prior flat in the
    expected entropy xi(beta) (Nemenman, Shafee & Bialek 2002); numerical integration over log beta."""
    c = np.asarray([x for x in counts if x > 0], dtype=float)
    K = max(K, len(c))                       # names and unknown words can bring an extra symbol (q)
    n = np.zeros(K)
    n[:len(c)] = c
    N = n.sum()
    betas = np.exp(np.linspace(math.log(1e-4), math.log(1e3), 600))
    # d xi / d beta, with xi(beta) = psi0(K beta + 1) - psi0(beta + 1)
    dxi = K * special.polygamma(1, K * betas + 1) - special.polygamma(1, betas + 1)
    logev = (special.gammaln(K * betas) - special.gammaln(N + K * betas)
             + (special.gammaln(n[None, :] + betas[:, None]) - special.gammaln(betas[:, None])).sum(1))
    logw = logev + np.log(np.maximum(dxi, 1e-300)) + np.log(betas)          # d log beta measure
    w = np.exp(logw - logw.max())
    eh = (special.digamma(N + K * betas + 1)
          - ((n[None, :] + betas[:, None]) / (N + K * betas)[:, None]
             * special.digamma(n[None, :] + betas[:, None] + 1)).sum(1))
    return float((w * eh).sum() / w.sum() / math.log(2))


def conditional(joint, estimator):
    """H(Y | X) = sum_x p(x) H(Y | X = x) from a {x: Counter(y)} table."""
    total = sum(sum(c.values()) for c in joint.values())
    return sum(sum(c.values()) / total * estimator(c) for c in joint.values() if sum(c.values()) > 0)


# ---- tables from a set of sources (weights: even per source, and raw counts) ----
def tables(srcs):
    weighted = collections.defaultdict(collections.Counter)       # slot -> Counter(symbol), even weights
    raw = collections.defaultdict(collections.Counter)            # slot -> Counter(symbol), token counts
    def nested():                                                # slot -> other part -> its symbol -> Counter
        return collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    ctx_raw = collections.defaultdict(nested)
    ctx_w = collections.defaultdict(nested)
    words = collections.Counter()
    for s in srcs:
        total = sum(by_source[s].values())
        for w, c in by_source[s].items():
            words[w] += c / total
            for b in blocks(w):
                for slot, i in SLOTS.items():
                    if not b[i]:
                        continue
                    weighted[slot][b[i]] += c / total
                    raw[slot][b[i]] += c
                    for other, j in SLOTS.items():
                        if other != slot:
                            key = b[j] or "-"                      # "-": the other part is empty
                            ctx_raw[slot][other][key][b[i]] += c
                            ctx_w[slot][other][key][b[i]] += c / total
    return weighted, raw, ctx_raw, ctx_w, words


def measures(srcs):
    weighted, raw, ctx_raw, ctx_w, words = tables(srcs)
    out = {}
    for slot in SLOTS:
        h = plugin(weighted[slot].values())
        out[slot] = {"H_plugin": h, "H_miller_madow": miller_madow(raw[slot].values()),
                     "H_nsb": nsb(raw[slot].values(), ALPHABET[slot]), "perplexity": 2 ** h,
                     "given": {o: {"H_plugin": conditional(ctx_w[slot][o], lambda c: plugin(c.values())),
                                   "H_miller_madow": conditional(ctx_raw[slot][o],
                                                                 lambda c: miller_madow(c.values()))}
                               for o in SLOTS if o != slot}}
    return out, words


point, words = measures(sources)
rng = np.random.default_rng(SEED)
boot = collections.defaultdict(list)
for _ in range(BOOTSTRAP):
    sample = list(rng.choice(sources, len(sources), replace=True))
    m, _ = measures(sample)
    for slot, v in m.items():
        boot[(slot, "H_plugin")].append(v["H_plugin"])
        boot[(slot, "H_miller_madow")].append(v["H_miller_madow"])
        for o, g in v["given"].items():
            boot[(slot, f"given_{o}")].append(g["H_miller_madow"])
for slot, v in point.items():
    v["ci95"] = {k[1]: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
                 for k, x in boot.items() if k[0] == slot}

# ---- biphone probabilities of adjacent block parts (Vitevitch & Luce: log10 frequency weighted) ----
lexicon_freq = collections.Counter()
for s in sources:
    lexicon_freq.update(by_source[s])
adjacent = [("onset", "medial"), ("onset", "vowel"), ("medial", "vowel"), ("vowel", "final")]
biphone = {}
for a, b in adjacent:
    num, den = collections.Counter(), 0.
    for w, c in lexicon_freq.items():
        lw = math.log10(c + 1)
        for blk in blocks(w):
            x, y = blk[SLOTS[a]], blk[SLOTS[b]]
            if a == "onset" and b == "vowel" and blk[SLOTS["medial"]]:
                continue                                         # not adjacent when a medial intervenes
            if x and y:
                num[(x, y)] += lw
                den += lw
    biphone[f"{a}-{b}"] = {"mean_probability": float(sum(v * v for v in num.values()) / den ** 2) if den else 0,
                           "top": [[f"{x}{y}", round(v / den, 4)] for (x, y), v in num.most_common(12)]}

# ---- functional load (Surendran & Niyogi 2006): entropy drop when x and y merge in a slot ----
word_p = {w: p for w, p in words.items() if p > 0}
_full = {}


def full_elements(w):
    if w not in _full:
        _full[w] = B.word_elements(w, parses)[0]
    return _full[w]


# baseline over the same identity as the merged distributions: the written element sequence
_written = collections.Counter()
for w, p in word_p.items():
    _written[full_elements(w)] += p
h_words = plugin(_written.values())
current = json.load(open(os.path.join(OUT, "block_stats.json"), encoding="utf8"))["misreading_pct"]
fl = {}
for slot, i in SLOTS.items():
    symbols = sorted({b[i] for w in word_p for b in blocks(w) if b[i]})
    pairs = {}
    for xi in range(len(symbols)):
        for yi in range(xi + 1, len(symbols)):
            x, y = symbols[xi], symbols[yi]
            merged = collections.Counter()
            for w, p in word_p.items():          # the whole element sequence is the word's identity
                merged[tuple(e[:i] + (x if e[i] == y else e[i],) + e[i + 1:] if e[0] == "B" else e
                             for e in full_elements(w))] += p
            pairs[f"{x} {y}"] = (h_words - plugin(merged.values())) / h_words
    cur = current.get(slot, {})
    common = [k for k in pairs if k in cur or " ".join(reversed(k.split())) in cur]
    a = [pairs[k] for k in common]
    b = [cur.get(k, cur.get(" ".join(reversed(k.split())), 0)) for k in common]
    rho = float(sstats.spearmanr(a, b).statistic) if len(common) > 2 else None
    fl[slot] = {"pairs": dict(sorted(pairs.items(), key=lambda kv: -kv[1])),
                "spearman_vs_current": rho, "compared_pairs": len(common)}

result = {"method": "see header of print_script/slot_info.py", "sources": len(sources),
          "bootstrap": BOOTSTRAP, "slots": point, "biphone": biphone, "functional_load": fl,
          "word_entropy_bits": h_words}
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "slot_info.json"), "w", encoding="utf8") as fh:
    json.dump(result, fh, ensure_ascii=False, indent=1)
for slot, v in point.items():
    ctx = ", ".join(f"|{o} {g['H_miller_madow']:.2f}" for o, g in v["given"].items())
    ci = v["ci95"]["H_miller_madow"]
    print(f"{slot:6} H(filled) plug-in {v['H_plugin']:.2f}  MM {v['H_miller_madow']:.2f} [{ci[0]:.2f},{ci[1]:.2f}]"
          f"  NSB {v['H_nsb']:.2f}  perplexity {v['perplexity']:.1f}  given: {ctx}")
for slot, v in fl.items():
    top = list(v["pairs"].items())[:5]
    print(f"FL {slot:6} rho vs current {v['spearman_vs_current']}  top: "
          + ", ".join(f"{k} {x:.4f}" for k, x in top))
print("biphone:", {k: [t[0] for t in v["top"][:5]] for k, v in biphone.items()})
