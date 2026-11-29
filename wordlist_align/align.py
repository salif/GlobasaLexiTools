"""
Steps 1-3 of the word-list alignment for one pivot language (ALIGN_LANG = en | es | eo,
default en), over every TMX unit that has Globasa and that language. For English the
gold sentences (gold_alignments/en.tsv, gold tokenisation) are added as extra units so
eval_gold.py can score every tier.

  1. anchors: word-list + menalari glosses of each Globasa word (multi-word entries
     first, then the word, then its base with one grammatical affix removed) matched
     against the Apertium analyser's lemmas of the target tokens; multi-word glosses
     must match consecutively. A word is linked only when exactly one target span
     matches and no other Globasa word claims that span. Identical tokens (names,
     numbers, punctuation) are linked when unique on both sides.
  2. bridge: the Globasa sentence through qgb-X up to lexical selection, with word-bound
     blanks, so every unit knows its source word and carries the pair's candidate
     translations (analysis, CG, tagger, multiwords and lrx context choice included;
     transfer and generation are left out, see align_common.bridge_pipeline); unit ->
     real target token by lemma (unique on both sides: bridge_lemma), then by SimAlign
     mBERT argmax between the first-choice translations and the real sentence, same
     language (bridge_sim, ALIGN_SIM=0 skips). Multi-word blocks in steps 1-2 are
     resolved in order (refine_blocks), expression-only translations kept apart (mwe).
  3. eflomal over the whole corpus with LEX priors from the dictionary (lemma-aware)
     and from the link types of steps 1-2; final = anchors + bridge_lemma + the eflomal
     links that don't contradict them + bridge_sim links eflomal agrees with. eflomal
     without priors is kept for comparison.

Output: wordlist_align_cache/glb_<lang>.jsonl, one unit per line (git-ignored).
Run with venv/bin/python from the repo root.
"""
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from tempfile import TemporaryDirectory

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from align_common import (CACHE, PIVOTS, TMX, analyse, bridge_translate, gdfa, is_punct,
                          load_glosses, load_gold, lookup_keys, pharaoh, tokenize)

LANG = os.environ.get("ALIGN_LANG", "en")
USE_SIM = os.environ.get("ALIGN_SIM", "1") != "0"
USE_SYNTH = os.environ.get("ALIGN_SYNTH", "0") != "0"   # see the docstring, step 3
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
MAX_MWE = 4
DICT_ALPHA, LINK_ALPHA = 0.5, 1.0


def tmx_units():
    """[(key, context, glb tokens, target tokens)] streamed from the TMX, plus the Globasa
    tokens of every unit (for the synthetic corpus)."""
    units, all_glb, n = [], [], 0
    for _, el in ET.iterparse(TMX):
        if el.tag != "tu":
            continue
        segs = {t.get(XML_LANG): (t.findtext("seg") or "") for t in el.findall("tuv")}
        prop = el.find("prop")
        if segs.get("glb", "").strip():
            all_glb.append(tokenize(segs["glb"]))
            if segs.get(LANG, "").strip():
                units.append((f"tmx:{n}", prop.text if prop is not None else "",
                              all_glb[-1], tokenize(segs[LANG])))
        n += 1
        el.clear()
    return units, all_glb


def glb_groups(words, glosses):
    """[(word indices, gloss phrases)]: multi-word entries first, then words / bases."""
    groups, i = [], 0
    low = [w.lower() for w in words]
    while i < len(words):
        for k in range(min(MAX_MWE, len(words) - i), 1, -1):
            key = " ".join(low[i:i + k])
            if key in glosses:
                groups.append((tuple(range(i, i + k)), glosses[key]))
                i += k
                break
        else:
            g = next((glosses[k] for k in lookup_keys(low[i]) if k in glosses), None)
            groups.append(((i,), g))
            i += 1
    return groups


def spans(phrases, lemma_sets):
    """Target spans (tuples of positions) matching any gloss phrase; spans contained in a
    longer matching span are dropped."""
    found = set()
    n = len(lemma_sets)
    for ph in phrases:
        for j in range(n - len(ph) + 1):
            if all(ph[m] in lemma_sets[j + m] for m in range(len(ph))):
                found.add(tuple(range(j, j + len(ph))))
    return {s for s in found if not any(set(s) < set(o) for o in found)}


def anchors(words, tgt, glosses, lemmas):
    lemma_sets = [lemmas.get(t.lower(), frozenset({t.lower()})) for t in tgt]
    tgt_count = Counter(t.lower() for t in tgt)
    glb_count = Counter(w.lower() for w in words)
    candidates = []  # (word indices, span)
    for idx, phrases in glb_groups(words, glosses):
        word = " ".join(words[i] for i in idx).lower()
        if phrases:
            s = spans(phrases, lemma_sets)
            if len(s) == 1:
                candidates.append((idx, next(iter(s))))
                continue
        if len(idx) == 1 and glb_count[word] == 1 and tgt_count[word] == 1 and (
                is_punct(word) or word[0].isdigit() or not phrases):
            candidates.append((idx, (next(j for j, t in enumerate(tgt) if t.lower() == word),)))
    claims = Counter(j for _, span in candidates for j in span)
    return {(i, j) for idx, span in candidates if all(claims[j] == 1 for j in span)
            for i in idx for j in span}


def own_gloss_match(word, tok, glosses, lemmas):
    own = {ph[0] for k in lookup_keys(word) for ph in glosses.get(k, ()) if len(ph) == 1}
    return bool(own & lemmas.get(tok.lower(), frozenset({tok.lower()})))


def refine_blocks(links, words, tgt, glosses, lemmas):
    """A multi-word expression matched as a whole (no haji <-> no longer, min kom <->
    fewer than) links all-to-all. These expressions translate in order, but a part can
    take a translation it has only inside the expression (haji 'still' -> 'longer' in
    no haji). Inside each block (>= 2 words on both sides): parts whose own gloss matches
    one block token are fixed points, kept in left-to-right order; the gaps between them
    pair one-to-one when equal in size, else link as a group (fe kolyo -> considering).

    Returns (links, mwe links, blocks): the second set holds the links the part's own
    glosses don't support, i.e. translations that belong to the expression (kept out of
    the eflomal priors; for vetting they are evidence for the expression, not the part);
    blocks = [(Globasa indices, target indices)] of the blocks that have such links, for
    expressions.py to match as whole expressions."""
    by_glb = defaultdict(set)
    for i, j in links:
        by_glb[i].add(j)
    out, mwe, seen, blocks = set(links), set(), set(), []
    for i in sorted(by_glb):
        if i in seen:
            continue
        block_i, block_j, todo = set(), set(), [i]   # Globasa words sharing a target span
        while todo:
            x = todo.pop()
            if x in block_i:
                continue
            block_i.add(x)
            block_j |= by_glb[x]
            todo += [y for y in by_glb if by_glb[y] & block_j and y not in block_i]
        seen |= block_i
        if len(block_i) < 2 or len(block_j) < 2:
            continue
        bi, bj = sorted(block_i), sorted(block_j)
        hits = {x: [j for j in bj if own_gloss_match(words[x], tgt[j], glosses, lemmas)] for x in bi}
        claims = Counter(js[0] for js in hits.values() if len(js) == 1)
        fixed = [(x, js[0]) for x, js in hits.items() if len(js) == 1 and claims[js[0]] == 1]
        chain = []                                    # fixed points in order (no crossing)
        for x, j in sorted(fixed):
            if not chain or j > chain[-1][1]:
                chain.append((x, j))
        pairs = set(chain)
        bounds = [(-1, -1)] + chain + [(max(bi) + 1, max(bj) + 1)]
        for (x0, j0), (x1, j1) in zip(bounds, bounds[1:]):
            gi = [x for x in bi if x0 < x < x1]
            gj = [j for j in bj if j0 < j < j1]
            if gi and gj:
                pairs |= set(zip(gi, gj)) if len(gi) == len(gj) else {(x, j) for x in gi for j in gj}
        out -= {(x, j) for x in bi for j in bj}
        out |= pairs
        only = {(x, j) for x, j in pairs if not own_gloss_match(words[x], tgt[j], glosses, lemmas)}
        if only:
            mwe |= only
            blocks.append((bi, bj))
    return out, mwe, blocks


def bridge(mt, tgt, lemmas, sim_aligner):
    """mt: lexical units [(candidate lemmas, {src})] from bridge_translate ->
    (lemma links, SimAlign links), both as (glb, tgt) sets.
    Lemma: a unit is linked to the one target span its candidates match (single-word
    candidates against the token's lemmas, multi-word ones consecutively), unique on
    both sides. SimAlign: the pair's first-choice translations, as a sentence, against
    the real sentence (same language), mutual argmax, for what lemma matching left."""
    tgt_sets = [lemmas.get(t.lower(), frozenset({t.lower()})) for t in tgt]
    matches = {}
    for k, (cands, _) in enumerate(mt):
        found = set()
        for c in cands:
            ph = c.split()
            for j in range(len(tgt) - len(ph) + 1):
                if all(ph[m] in tgt_sets[j + m] for m in range(len(ph))):
                    found.add(tuple(range(j, j + len(ph))))
        matches[k] = {s for s in found if not any(set(s) < set(o) for o in found)}
    claims = Counter(j for spans_ in matches.values() if len(spans_) == 1
                     for j in next(iter(spans_)))
    lemma_pairs = {(k, j) for k, spans_ in matches.items() if len(spans_) == 1
                   and all(claims[x] == 1 for x in next(iter(spans_)))
                   for j in next(iter(spans_))}
    sim_pairs = set()
    if sim_aligner and mt and tgt:
        words, owner = [], []          # first-choice translation, word by word -> unit
        for k, (cands, _) in enumerate(mt):
            for w in cands[0].split():
                words.append(w)
                owner.append(k)
        taken_k = {k for k, _ in lemma_pairs}
        taken_j = {j for _, j in lemma_pairs}
        aligned = sim_aligner.get_word_aligns(words, list(tgt))
        sim_pairs = {(owner[w], j) for w, j in aligned["inter"]
                     if owner[w] not in taken_k and j not in taken_j}
    lift = lambda pairs: {(i, j) for k, j in pairs for i in mt[k][1]}
    return lift(lemma_pairs), lift(sim_pairs) - lift(lemma_pairs)


def run_eflomal(units, priors, extra=()):
    """gdfa links for units; extra = more (glb tokens, target tokens) training pairs
    (the synthetic corpus), appended after the units and not returned."""
    import eflomal
    src = [" ".join(w.lower() for w in u[2]) for u in units]
    tgt = [" ".join(t.lower() for t in u[3]) for u in units]
    src += [" ".join(w.lower() for w in g) for g, _ in extra]
    tgt += [" ".join(t.lower() for t in m) for _, m in extra]
    with TemporaryDirectory() as tmp:
        paths = {k: os.path.join(tmp, k) for k in ("src", "tgt", "fwd", "rev", "pri")}
        for k, lines in (("src", src), ("tgt", tgt), ("pri", priors)):
            with open(paths[k], "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        aligner = eflomal.Aligner(model=3, n_samplers=3,
                                  target_suffix_len=0 if LANG == "en" else 2)
        with open(paths["src"]) as s, open(paths["tgt"]) as t, open(paths["pri"]) as p:
            aligner.align(s, t, links_filename_fwd=paths["fwd"], links_filename_rev=paths["rev"],
                          priors_input=p if priors else None)
        with open(paths["fwd"]) as f, open(paths["rev"]) as r:
            return [gdfa(set(pharaoh(a.strip())), set(pharaoh(b.strip())))
                    for a, b in zip(f.read().split("\n"), r.read().split("\n"))][:len(units)]


def consistent(eflomal_links, settled):
    """eflomal links that don't contradict steps 1-2: the target isn't settled to another
    word, and a settled word only gains targets next to its settled ones."""
    by_glb, by_tgt = defaultdict(set), defaultdict(set)
    for i, j in settled:
        by_glb[i].add(j)
        by_tgt[j].add(i)
    keep = set()
    for i, j in eflomal_links:
        if by_tgt[j] and i not in by_tgt[j]:
            continue
        if by_glb[i] and not any(abs(j - x) <= 1 for x in by_glb[i]):
            continue
        keep.add((i, j))
    return keep


units, all_glb = tmx_units()
if os.environ.get("ALIGN_MAX_UNITS"):   # experiment: a corpus as small as Spanish's
    units = units[::max(1, len(units) // int(os.environ["ALIGN_MAX_UNITS"]))]
if LANG == "en":
    units += [(f"gold:{sid}", "gold", words, en) for sid, (words, en, _) in load_gold().items()]
print(f"{LANG}: {len(units)} units", flush=True)

glosses = load_glosses(LANG)
print(f"word-list glosses: {len(glosses)} Globasa entries", flush=True)

mt = bridge_translate([u[2] for u in units], LANG)
synthetic = []
if USE_SYNTH:
    # every Globasa unit of the TMX through qgb-X: extra eflomal training pairs
    synthetic = [(g, [w for c, _ in m for w in c[0].split()])
                 for g, m in zip(all_glb, bridge_translate(all_glb, LANG)) if m]
    print(f"synthetic pairs: {len(synthetic)}", flush=True)
lemmas = analyse([t for u in units for t in u[3]], LANG)

sim = None
if USE_SIM:
    from simalign import SentenceAligner
    sim = SentenceAligner(model="bert", token_type="bpe", matching_methods="a", device="cpu")

rows = []
for n, (key, ctx, words, tgt) in enumerate(units):
    a, mwe_a, blocks_a = refine_blocks(anchors(words, tgt, glosses, lemmas), words, tgt, glosses, lemmas)
    bl, bs = bridge(mt[n], tgt, lemmas, sim)
    bl, mwe_b, blocks_b = refine_blocks(bl, words, tgt, glosses, lemmas)
    blocks = {tuple(b[0]): b for b in blocks_b}
    blocks.update({tuple(b[0]): b for b in blocks_a})       # anchors win on the same words
    rows.append({"key": key, "ctx": ctx, "glb": words, "tgt": tgt, "mt": [c[0] for c, _ in mt[n]],
                 "anchors": a, "bridge_lemma": bl, "bridge_sim": bs, "mwe": mwe_a | mwe_b,
                 "blocks": [list(map(list, b)) for b in blocks.values()]})
    if n % 500 == 0:
        print(f"  steps 1-2: {n}/{len(units)}", flush=True)

# LEX priors: dictionary pairs (gloss word in a target type's lemmas), then observed link types
tgt_types = defaultdict(set)  # lemma -> target token types
for u in units:
    for t in u[3]:
        for lem in lemmas.get(t.lower(), {t.lower()}):
            tgt_types[lem].add(t.lower())
glb_types = {w.lower() for u in units for w in u[2]}
prior = Counter()
for w in glb_types:
    for key in lookup_keys(w)[:1]:
        for ph in glosses.get(key, ()):
            if len(ph) == 1:
                for t in tgt_types.get(ph[0], ()):
                    prior[(w, t)] = max(prior[(w, t)], DICT_ALPHA)
link_types = Counter((r["glb"][i].lower(), r["tgt"][j].lower())
                     for r in rows for i, j in (r["anchors"] | r["bridge_lemma"]) - r["mwe"])
for pair, c in link_types.items():
    prior[pair] += LINK_ALPHA * min(c, 5)
priors = [f"LEX\t{s}\t{t}\t{a:g}" for (s, t), a in prior.items()]
print(f"priors: {len(priors)} LEX lines", flush=True)

plain = run_eflomal(units, [], synthetic)
with_priors = run_eflomal(units, priors, synthetic)
for r, p, q in zip(rows, plain, with_priors):
    # SimAlign bridge links (~89% precise on the gold) never settle a word: they count
    # only where eflomal agrees (gold F1: 90.1 settling, 91.3 confirmed, 2026-11-29)
    settled = r["anchors"] | r["bridge_lemma"]
    r["eflomal_plain"], r["eflomal_prior"] = p, q
    r["final"] = settled | consistent(q, settled) | (r["bridge_sim"] & (p | q))

CACHE.mkdir(exist_ok=True)
out = CACHE / f"glb_{LANG}.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps({k: sorted(v) if isinstance(v, (set, frozenset)) else v
                            for k, v in r.items()}, ensure_ascii=False) + "\n")
print(f"wrote {out}")
