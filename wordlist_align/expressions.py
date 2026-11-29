"""
Post step: match multi-word expressions as wholes for sense alignment. Wherever align.py
found expression-only links (a part translating differently inside the expression:
haji 'still' -> 'longer' in no haji), the block is taken as one Globasa expression and
matched to one expression per language, so sense alignment works on *no haji* <->
"no longer" / "ne plu" / "nicht mehr" / "ne … plus" rather than crediting 'longer' to haji.

Per occurrence (unit + language):
  - pivots (en/es/eo): the block's own target span (source 'block');
  - English Wiktionary entries: the word list's English glosses of the expression (no haji ->
    "no longer", "not anymore") and its English span in the unit, each looked up as an entry of its
    own (all parts of speech, WiktionaryLMDB); its translation tables are the reference;
  - every language (pivots included, except English): the entry's translations in that
    language searched in the sentence, gaps allowed ("ne … plus"); a match must overlap
    the projected span (project.py links of the block's words, votes >= 2), or be the
    only match in the sentence when nothing was projected (source 'dictionary', with the
    entry's sense tables listing it);
  - otherwise the projected span itself (source 'projection', not dictionary-checked).

Output (wordlist_align_cache/, git-ignored): expressions.jsonl (one occurrence per line)
and expressions.tsv (per Globasa expression, language and target expression: count,
source, English entry, matching senses). Run after align.py (en, es, eo) and project.py.
"""
import csv
import json
import os
import sys
import unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from align_common import CACHE, ROOT, load_glosses, tokenize_lang
from wiktionary_db import WiktionaryDB, decode_key

MIN_VOTES = 2
# TMX language -> Wiktionary translation-table codes
WIKT_CODES = {"zh": ["cmn", "zh"], "es-MX": ["es"], "fil": ["tl", "fil"], "no": ["nb", "no", "nn"],
              "sr": ["sh", "sr"], "ko": ["ko"], "fa": ["fa", "pes"]}
STRESS_LANGS = {"ru", "uk", "be", "bg", "sr"}


def norm_tok(tok, lang):
    t = unicodedata.normalize("NFD", tok.lower())
    if lang in STRESS_LANGS:
        t = t.replace("́", "").replace("̀", "")
    return unicodedata.normalize("NFC", t)


def phrase_matches(phrase, toks, lang):
    """Token index sets where the dictionary phrase occurs in the sentence, in order;
    '…' / '...' in the phrase allow any tokens in between."""
    parts = [[norm_tok(t, lang) for t in tokenize_lang(p, lang)]
             for p in phrase.replace("...", "…").split("…")]
    parts = [p for p in parts if p]
    low = [norm_tok(t, lang) for t in toks]
    found = []

    def search(k, start, acc):
        if k == len(parts):
            found.append(frozenset(acc))
            return
        p = parts[k]
        for j in range(start, len(low) - len(p) + 1):
            if low[j:j + len(p)] == p:
                search(k + 1, j + len(p), acc + list(range(j, j + len(p))))

    if parts:
        search(0, 0, [])
    return set(found)


def show(toks, idx, lang=None):
    """Target expression text: tokens in order, '…' for gaps; Chinese and Japanese
    characters joined without spaces."""
    idx = sorted(idx)
    out = []
    for a, b in zip([None] + idx, idx):
        if a is not None and b != a + 1:
            out.append(" … ")
        elif out:
            out.append("" if lang in ("zh", "ja") else " ")
        out.append(toks[b])
    return "".join(out)


def english_entries(db, expr):
    """[(word, pos)] Wiktionary entries spelled exactly like expr."""
    pref = expr.encode() + b"\x00"
    out = []
    with db.env.begin(db=db.db_senses) as txn:
        cur = txn.cursor()
        if cur.set_range(pref):
            for k, _ in cur:
                k = bytes(k)
                if not k.startswith(pref):
                    break
                out.append(decode_key(k))
    return out


# blocks from the pivot alignments: unit key -> {Globasa indices: {pivot: (tokens, target indices)}}
blocks, glb_words, ctxs = defaultdict(dict), {}, {}
for pivot in ("en", "es", "eo"):
    with open(CACHE / f"glb_{pivot}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r["key"].startswith("tmx:") or not r.get("blocks"):
                continue
            glb_words[r["key"]] = r["glb"]
            ctxs[r["key"]] = r["ctx"]
            for bi, bj in r["blocks"]:
                blocks[r["key"]].setdefault(tuple(bi), {})[pivot] = (r["tgt"], bj)
print(f"{sum(len(b) for b in blocks.values())} expression blocks in {len(blocks)} units")

# English alignment of every unit with a block (for blocks found through es/eo only)
en_final = {}
with open(CACHE / "glb_en.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["key"] in blocks:
            en_final[r["key"]] = (r["tgt"], r["final"])
en_glosses = load_glosses("en")

db = WiktionaryDB(path=str(ROOT / "WiktionaryLMDB"))
entry_cache = {}


def entry_tables(expr):
    """English entries for expr and their translation tables {sense: {code: [words]}}."""
    if expr not in entry_cache:
        tables = {}
        for word, pos in english_entries(db, expr):
            for sense, langs in (db.get_translations(word, pos) or {}).items():
                tables[(word, pos, sense)] = {code: [t.word for t in ts] for code, ts in langs.items()}
        entry_cache[expr] = tables
    return entry_cache[expr]


def dictionary_match(tables, lang, toks, projected):
    """(token indices, [(entry, pos, sense)]) of the entry translation found in the sentence."""
    hits = defaultdict(set)   # token index set -> senses
    for key, langs in tables.items():
        for code in WIKT_CODES.get(lang, [lang]):
            for phrase in langs.get(code, ()):
                for m in phrase_matches(phrase, toks, lang):
                    hits[m].add(key)
    if projected:
        hits = {m: s for m, s in hits.items() if m & projected}
    elif len(hits) != 1:
        return None
    if not hits:
        return None
    best = max(hits, key=lambda m: (len(m & projected), len(m)))
    return best, sorted(hits[best])


occurrences = []
# languages of the multi-language file, per unit
multi = defaultdict(list)
with open(CACHE / "glb_multi.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["key"] in blocks:
            multi[r["key"]].append(r)

for key, by_glb in blocks.items():
    words = glb_words[key]
    for bi, pivots in by_glb.items():
        glb_expr = " ".join(words[i] for i in bi).lower()
        # English expressions to look up as entries: the word list's glosses of the
        # expression, then its English span here (block, else the English alignment)
        en_exprs = [" ".join(ph) for ph in sorted(en_glosses.get(glb_expr, ()))]
        if "en" in pivots:
            en_exprs.append(show(*pivots["en"]).lower())
        elif key in en_final:
            toks, final = en_final[key]
            span = {j for i, j in final if i in bi}
            if span:
                en_exprs.append(show(toks, span).lower())
        tables = {}
        for e in dict.fromkeys(en_exprs):
            if "…" not in e:
                tables.update(entry_tables(e))
        entry = sorted({(w, p) for w, p, _ in tables})
        rows = [(p, toks, set(bj), None) for p, (toks, bj) in pivots.items()]
        rows += [(r["lang"], r["tgt"], None, {k for i, k, v in r["links"] if i in bi and v >= MIN_VOTES})
                 for r in multi.get(key, ())]
        for lang, toks, own, projected in rows:
            span, source, senses = None, None, []
            if lang == "en" and own:
                span, source, senses = own, "block", sorted(tables)
            else:
                match = dictionary_match(tables, lang, toks, own or projected or set()) if tables else None
                if match:
                    span, senses = match
                    source = "block+dictionary" if own else "dictionary"
                elif own:
                    span, source = own, "block"
                elif projected:
                    span, source = projected, "projection"
            if span:
                occurrences.append({"key": key, "ctx": ctxs[key], "glb_expr": glb_expr, "glb": list(bi),
                                    "lang": lang, "tgt": sorted(span), "tgt_expr": show(toks, span, lang),
                                    "source": source, "en_entry": entry,
                                    "senses": [list(s) for s in senses]})
db.close()

with open(CACHE / "expressions.jsonl", "w", encoding="utf-8") as f:
    for o in occurrences:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")

summary = Counter()
detail = {}
for o in occurrences:
    k = (o["glb_expr"], o["lang"], o["tgt_expr"].lower(), o["source"])
    summary[k] += 1
    detail[k] = (" / ".join(f"{w} ({p})" for w, p in o["en_entry"]),
                 " / ".join(sorted({s[2] for s in o["senses"]})))
with open(CACHE / "expressions.tsv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t", lineterminator="\n")
    w.writerow(["glb_expression", "lang", "target_expression", "count", "source", "en_entry", "senses"])
    for k, n in sorted(summary.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[1])):
        w.writerow([*k[:3], n, k[3], *detail[k]])

by_source = Counter(o["source"] for o in occurrences)
print(f"{len(occurrences)} occurrences ({dict(by_source)}), "
      f"{len({o['glb_expr'] for o in occurrences})} Globasa expressions, "
      f"{len({(o['glb_expr'], o['lang']) for o in occurrences})} expression-language pairs")
print(f"wrote {CACHE / 'expressions.jsonl'} and expressions.tsv")
