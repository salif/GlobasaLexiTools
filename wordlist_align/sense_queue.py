"""
The sense vetter's queue "Aligned translations": Wiktionary senses of Globasa words and
multi-word expressions that the parallel texts support, most supported first.

For every word-list word (single words) and every expression from expressions.py:
  1. its English glosses in the word list (no haji -> "no longer", "not anymore") are looked
     up as English Wiktionary entries (every part of speech); each translation table is a
     sense of the vetter (id = sense_ranking.row_id(word, table label));
  2. every occurrence's aligned translation is matched against each table, per language:
     Spanish and Esperanto from the pivot alignments over the whole TMX (align.py final
     links), the other languages from project.py (votes >= 2), expressions from
     expressions.jsonl. Words inside an expression block give no single-word evidence
     (haji in no haji counts for the expression only), and expression-only links never do;
  3. a sense is supported by the languages whose aligned word its table lists
     (Spanish/Esperanto: Apertium lemmas; Chinese/Japanese: the characters; others: the
     table word as a prefix of an aligned token, at least 4 letters, so inflection matches).

Distinctive evidence: a match that hits only this one of the word's senses where the language
distinguishes them (see the comment by `distinct`). The queue lists only senses with
distinctive evidence (their shared matches shown too); the report lists every supported sense.

Positive evidence only: a sense no translation points to is not a rejected sense, and
nothing here scores a sense. Order: senses with the broadest distinctive support first
(language families, languages, occurrences of distinctive matches; all matches last),
whatever the word.

Output: wordlist_align_cache/sense_queue.tsv (one row per sense and language; the vetter's
SV_ALIGN_QUEUE) and sense_queue_report.tsv (one row per sense). Run after align.py,
project.py and expressions.py.
"""
import csv
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from align_common import (CACHE, ROOT, WIKT_CODES, WORDLIST, analyse, english_entries, is_punct,
                          load_glosses, norm_tok, tokenize_lang)
from sense_ranking import row_id
from wiktionary_db import WiktionaryDB

MIN_VOTES = 2
LMDB = os.environ.get("SQ_LMDB", str(ROOT / "WiktionaryLMDB"))
EVIDENCE_PER_SENSE = 12   # languages written per sense (most families first)
FAMILY = {
    **dict.fromkeys(["es", "es-MX", "fr", "pt", "it", "ca", "ro", "la", "gl"], "Romance"),
    **dict.fromkeys(["de", "nl", "da", "no", "sv", "en"], "Germanic"),
    **dict.fromkeys(["ru", "uk", "pl", "cs", "sk", "sr", "szl", "bg"], "Slavic"),
    "br": "Celtic", "el": "Greek", "fi": "Uralic", "hu": "Uralic",
    **dict.fromkeys(["fa", "bn", "hi", "si"], "Indo-Iranian"),
    "ar": "Semitic", "he": "Semitic", "tr": "Turkic", "zh": "Sinitic", "ja": "Japonic",
    "ko": "Koreanic", "vi": "Austroasiatic", "id": "Austronesian", "fil": "Austronesian",
    "sw": "Bantu", "eo": "Esperanto",
}
PIVOTS = ("es", "eo")      # English tables list no English, so English can't tell senses apart


def marked(toks, idx, lang):
    sep = "" if lang in ("zh", "ja") else " "
    return sep.join(f"⟦{t}⟧" if n in idx else t for n, t in enumerate(toks))


# --- occurrences: (lemma, lang, aligned tokens, Globasa sentence, target sentence) ---------------
words_in_list = set()
wl = pd.read_csv(WORDLIST, usecols=["Word"], dtype=str)
for w in wl["Word"].dropna():
    for part in w.split(","):
        words_in_list.add(part.strip().lower())

occurrences = []
block_words = defaultdict(set)          # unit key -> Globasa indices inside expression blocks
pivot_rows = {}
for pivot in ("en", "es", "eo"):
    with open(CACHE / f"glb_{pivot}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r["key"].startswith("tmx:"):
                continue
            for bi, _ in r.get("blocks", ()):
                block_words[r["key"]].update(bi)
            if pivot in PIVOTS:
                pivot_rows[(r["key"], pivot)] = r

for (key, lang), r in pivot_rows.items():
    mwe = {tuple(x) for x in r["mwe"]}
    by_glb = defaultdict(set)
    for i, j in r["final"]:
        if (i, j) not in mwe:
            by_glb[i].add(j)
    for i, js in by_glb.items():
        w = r["glb"][i].lower()
        if i in block_words[key] or is_punct(w) or w not in words_in_list:
            continue
        occurrences.append((w, lang, [r["tgt"][j] for j in sorted(js)],
                            marked(r["glb"], {i}, "glb"), marked(r["tgt"], js, lang)))

with open(CACHE / "glb_multi.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        by_glb = defaultdict(set)
        for i, k, v in r["links"]:
            if v >= MIN_VOTES:
                by_glb[i].add(k)
        for i, ks in by_glb.items():
            w = r["glb"][i].lower()
            if i in block_words[r["key"]] or is_punct(w) or w not in words_in_list:
                continue
            occurrences.append((w, r["lang"], [r["tgt"][k] for k in sorted(ks)],
                                marked(r["glb"], {i}, "glb"), marked(r["tgt"], ks, r["lang"])))

with open(CACHE / "expressions.jsonl", encoding="utf-8") as f:
    for line in f:
        o = json.loads(line)
        if o["lang"] == "en":
            continue
        toks = tokenize_lang(o["tgt_expr"].replace("…", " "), o["lang"])
        occurrences.append((o["glb_expr"], o["lang"], toks, o["glb_expr"], o["tgt_expr"]))
print(f"{len(occurrences)} aligned occurrences of {len({o[0] for o in occurrences})} Globasa words "
      f"and expressions", flush=True)

# --- senses: English glosses -> English Wiktionary entries -> translation tables ---------------
en_glosses = load_glosses("en")
db = WiktionaryDB(path=LMDB)
tables, sense_eng = {}, {}             # lemma -> {label: {code: [words]}}; (lemma, label) -> "eng (pos)"
for lemma in {o[0] for o in occurrences}:
    t = {}
    for ph in sorted(en_glosses.get(lemma, ())):
        eng = " ".join(ph)
        for word, pos in english_entries(db, eng):
            for label, langs in (db.get_translations(word, pos) or {}).items():
                t.setdefault(label, defaultdict(list))
                for code, ts in langs.items():
                    t[label][code] += [x.word for x in ts]
                sense_eng.setdefault((lemma, label), f"{word} ({pos})")
    tables[lemma] = t
db.close()

lemma_sets = {lang: analyse([t for o in occurrences if o[1] == lang for t in o[2]], lang)
              for lang in PIVOTS}


def lists(table_words, aligned, lang):
    """The table words the aligned translation matches."""
    hits = []
    if lang in ("zh", "ja"):
        s = "".join(aligned)
        return [w for w in table_words if w.replace(" ", "") and w.replace(" ", "") in s]
    if lang in lemma_sets:
        have = set().union(*(lemma_sets[lang].get(a.lower(), {a.lower()}) for a in aligned))
    else:
        have = None
    low = [norm_tok(a, lang) for a in aligned]
    for w in table_words:
        parts = [norm_tok(p, lang) for p in w.replace("…", " ").replace("...", " ").split()]
        if not parts or any(p.startswith("-") for p in parts):
            continue
        if have is not None:
            ok = all(p in have for p in parts)
        else:
            ok = all(any(a == p or len(p) >= 4 and a.startswith(p[:max(4, len(p) - 2)]) for a in low)
                     for p in parts)
        if ok:
            hits.append(w)
    return hits


# A match is distinctive when it hits exactly one of the word's senses and the language has
# entries in another of them too (derecho / droit / Recht sit in both "entitlement" and "right
# side": shared; Swahili haki, Esperanto rajto only in "entitlement": distinctive). A sense
# whose only rival tables lack the language isn't contrasted there: shared. A word with a
# single sense: distinctive.
support = defaultdict(lambda: defaultdict(Counter))   # (lemma, label) -> lang -> matched word counts
distinct = defaultdict(lambda: defaultdict(int))     # (lemma, label) -> lang -> distinctive count
example = {}
for lemma, lang, aligned, ex_glb, ex_tgt in occurrences:
    codes = WIKT_CODES.get(lang, [lang])
    senses_of = tables.get(lemma, {})
    hit_by_label, has_lang = {}, set()
    for label, langs in senses_of.items():
        words = [w for c in codes for w in langs.get(c, ())]
        if words:
            has_lang.add(label)
            hits = lists(words, aligned, lang)
            if hits:
                hit_by_label[label] = hits[0]
    for label, word in hit_by_label.items():
        support[(lemma, label)][lang][word] += 1
        if len(hit_by_label) == 1 and (len(senses_of) == 1 or has_lang - {label}):
            distinct[(lemma, label)][lang] += 1
            example[(lemma, label, lang)] = example.get((lemma, label, lang), (ex_glb, ex_tgt, True))
        example.setdefault((lemma, label, lang), (ex_glb, ex_tgt, False))

# --- queue -------------------------------------------------------------------------------------
def strength(key):
    """(distinctive families, distinctive occurrences, families, occurrences)."""
    by_lang, d = support[key], distinct[key]
    return (len({FAMILY.get(l, l) for l in d}), sum(d.values()),
            len({FAMILY.get(l, l) for l in by_lang}), sum(sum(c.values()) for c in by_lang.values()))


def rank(key):
    """Senses with the broadest distinctive support first: language families, then languages
    with a match only this sense lists, then such matches, then all matches. Shared matches
    alone don't lift a sense (user, 2026-11-29: 'of' = "made from" had 170 matches but only
    Japanese の was distinctive)."""
    d_fam, d_occ, fam, occ = strength(key)
    return (-d_fam, -len(distinct[key]), -d_occ, -occ, key)


order = sorted(support, key=rank)

with open(CACHE / "sense_queue.tsv", "w", encoding="utf-8", newline="") as f, \
        open(CACHE / "sense_queue_report.tsv", "w", encoding="utf-8", newline="") as g:
    q = csv.writer(f, delimiter="\t", lineterminator="\n")
    rep = csv.writer(g, delimiter="\t", lineterminator="\n")
    q.writerow(["id", "glb", "eng", "label", "distinct_families", "distinct_occurrences",
                "families", "occurrences", "distinct_languages", "lang", "family", "distinctive", "matched", "count",
                "example_glb", "example_tgt"])
    rep.writerow(["id", "glb", "eng", "label", "distinct_families", "distinct_occurrences",
                  "families", "occurrences", "languages (distinctive*)"])
    for key in order:
        lemma, label = key
        by_lang, d = support[key], distinct[key]
        st = strength(key)
        sid = row_id(lemma, label)
        langs = sorted(by_lang, key=lambda l: (-d.get(l, 0), -sum(by_lang[l].values()), l))
        rep.writerow([sid, lemma, sense_eng[key], label, *st,
                      " ".join(f"{l}{'*' if d.get(l) else ''}:{sum(by_lang[l].values())}" for l in langs)])
        if not st[0]:
            continue                      # shared evidence only: report, not queue
        # one row per language: distinctive first, spreading families
        seen, picked = set(), []
        for l in langs:
            if FAMILY.get(l, l) not in seen:
                picked.append(l)
                seen.add(FAMILY.get(l, l))
        picked += [l for l in langs if l not in picked]
        picked.sort(key=lambda l: not d.get(l))
        for l in picked[:EVIDENCE_PER_SENSE]:
            ex_glb, ex_tgt, _ = example[(lemma, label, l)]
            q.writerow([sid, lemma, sense_eng[key], label, *st, len(d), l, FAMILY.get(l, l),
                        "yes" if d.get(l) else "", " / ".join(w for w, _ in by_lang[l].most_common(3)),
                        sum(by_lang[l].values()), ex_glb, ex_tgt])

n_distinct = sum(1 for k in support if strength(k)[0] >= 1)
n_distinct2 = sum(1 for k in support if strength(k)[0] >= 2)
print(f"{len(support)} supported senses of {len({k[0] for k in support})} words/expressions; "
      f"{n_distinct} with distinctive evidence ({n_distinct2} from 2+ language families)")
print(f"wrote {CACHE / 'sense_queue.tsv'} and sense_queue_report.tsv")
