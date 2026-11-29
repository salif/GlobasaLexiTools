"""
Shared pieces of the word-list alignment pipeline (wordlist_align/): importable, no side
effects. Scripts: align.py (steps 1-3, glb <-> eng/spa/epo), eval_gold.py (English gold),
project.py (step 4, other languages through the three pivots).

Alignments are word-level: (Globasa word index, target token index) pairs over the
tokenisation of tokenize().
"""
import csv
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import unicodedata

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRANS = ROOT / "GlobasaTranslation"
WORDLIST = ROOT / "word-list.csv"
MENALARI = ROOT / "menalariExtension.tsv"
TMX = ROOT / "Doxo_passages.tmx"
GOLD = ROOT / "gold_alignments" / "en.tsv"
CACHE = ROOT / "wordlist_align_cache"

# pivot: (TMX lang, word-list column, menalari column, analyser, Apertium glb->X pair dir, mode)
PIVOTS = {
    "en": ("TranslationEng", "Eng with Senses", TRANS / "apertium-eng/eng.automorf.bin",
           TRANS / "apertium-qgb-eng", "qgb-eng"),
    "es": ("TranslationSpa", "Spanish", TRANS / "apertium-spa/spa.automorf.bin",
           TRANS / "apertium-qgb-spa", "qgb-spa"),
    "eo": ("TranslationEpo", "Esperanto", TRANS / "apertium-epo/epo.automorf.bin",
           TRANS / "apertium-qgb-epo", "qgb-epo"),
}

TOKEN = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.U)
POS_PREFIX = re.compile(r"^\s*[^,:()_]{1,40}:\s*")       # "v.tr: ", "s: ", "adv sfx: "
ITALIC = re.compile(r"_[^_]*_")                           # context notes: _existence_
PARENS = re.compile(r"\([^)]*\)|\[[^\]]*\]|<[^>]*>")      # qualifiers, menalari [sense] / <f>
PUNCT = re.compile(r"^[^\w]+$", re.U)
ANALYSIS = re.compile(r"\^([^/$]*)/([^$]*)\$")
# Grammatical affixes (as in run_giza_improved.py), tried when a word isn't in the list
SUFFIXES = sorted("li do ne mo cu gi abil ible bisu musi gimu kal laye fil pul ple ya".split(),
                  key=len, reverse=True)
PREFIXES = ["be", "nen", "du", "ri"]


STREAM_SPECIAL = re.compile(r"([\^$/\[\]\\<>@{}*#+~])")


def escape_stream(tok):
    """Backslash-escape Apertium stream characters."""
    return STREAM_SPECIAL.sub(r"\\\1", tok)


def tokenize(text):
    return TOKEN.findall(text)


CJK_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
CJK_SPLIT = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]|[^\s\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]+")


def tokenize_lang(text, lang):
    """tokenize(), except Chinese and Japanese: one token per character (as mBERT reads them)."""
    if lang in ("zh", "ja"):
        return [t for piece in CJK_SPLIT.findall(text)
                for t in ([piece] if CJK_CHAR.match(piece) else tokenize(piece))]
    return tokenize(text)


def is_punct(tok):
    return bool(PUNCT.match(tok))


# --- word list --------------------------------------------------------------------------

def gloss_phrases(cell):
    """Word-list / menalari cell -> set of gloss phrases (tuples of lowercase tokens)."""
    out = set()
    if not isinstance(cell, str):
        return out
    for segment in cell.split(";"):
        segment = POS_PREFIX.sub("", segment.strip())
        segment = PARENS.sub(" ", ITALIC.sub(" ", segment))
        for part in segment.split(","):
            toks = tuple(t.lower() for t in tokenize(part) if not is_punct(t))
            if toks and not toks[0].startswith("-"):
                out.add(toks)
                if len(toks) > 1 and toks[-1] in ("se", "si"):     # Spanish levantarse
                    out.add(toks[:-1])
                if toks[-1].endswith("se") and len(toks[-1]) > 5:
                    out.add(toks[:-1] + (toks[-1][:-2],))
    return out


def load_glosses(lang):
    """{globasa word or multi-word entry (lowercase): set of gloss phrases} for one pivot."""
    col, men_col = PIVOTS[lang][0], PIVOTS[lang][1]
    glosses = {}
    wl = pd.read_csv(WORDLIST, usecols=["Word", col], dtype=str)
    for word, cell in zip(wl["Word"], wl[col]):
        if isinstance(word, str):
            for w in word.split(","):           # "Word" can list spelling variants
                w = w.strip().lower()
                if w and not w.startswith(("-", "(")):
                    glosses.setdefault(w, set()).update(gloss_phrases(cell))
    men = pd.read_csv(MENALARI, sep="\t", usecols=["Globasa", men_col], dtype=str, quoting=3)
    for word, cell in zip(men["Globasa"], men[men_col]):
        if isinstance(word, str) and isinstance(cell, str):
            glosses.setdefault(word.strip().lower(), set()).update(gloss_phrases(cell))
    return {w: g for w, g in glosses.items() if g}


def lookup_keys(word):
    """The word itself, then bases with one grammatical affix removed (derived words)."""
    w = word.lower()
    keys = [w]
    for s in SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 3:
            keys.append(w[:-len(s)])
    for p in PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 3:
            keys.append(w[len(p):])
    return keys


# --- target analysis ---------------------------------------------------------------------

def analyse(tokens, lang):
    """{lowercase token: frozenset of lemmas (incl. the token)} via the Apertium analyser,
    one call for all distinct tokens."""
    distinct = sorted({t.lower() for t in tokens if t.strip()})
    if not distinct:
        return {}
    out = subprocess.run(["lt-proc", str(PIVOTS[lang][2])],
                         input="\n".join(map(escape_stream, distinct)) + "\n",
                         capture_output=True, text=True, check=True).stdout.split("\n")
    lemmas = {}
    for tok, line in zip(distinct, out):
        found = {tok}
        for _, readings in ANALYSIS.findall(line):
            for reading in readings.split("/"):
                if reading.startswith("*"):
                    continue
                for part in reading.split("+"):
                    lemma = part.split("<", 1)[0].lower()
                    if lemma:
                        found.add(lemma)
        lemmas[tok] = frozenset(found)
    return lemmas


# --- Apertium bridge (glb -> X up to lexical selection, word-bound blanks) -----------------

LEX_UNIT = re.compile(r"(?:\[\[t:(\d+:\d+)\]\])?\^((?:\\.|[^$\\])*)\$")
UNESCAPED_SLASH = re.compile(r"(?<!\\)/")
UNESCAPE = re.compile(r"\\(.)")


def bridge_pipeline(lang):
    """The pair's qgb-X mode up to and including lexical selection (lrx-proc), without
    its qgb-case.py stage. Stopping before transfer keeps one unit per source word in
    source order, so the word-bound blank ids stay exact: on 2026-11-29 the transfer /
    generation stages started shifting the blanks ([[t:0]]at [[/]]morning), and the
    [NOCAP] case mark lands between a blank and its word, which cg-proc rejects."""
    pair_dir, mode = PIVOTS[lang][3], PIVOTS[lang][4]
    stages = (pair_dir / "modes" / f"{mode}.mode").read_text().strip().split("|")
    keep = []
    for s in stages:
        if "qgb-case.py" not in s:
            keep.append(s)
        if "lrx-proc" in s:
            break
    return " | ".join(keep).replace("$1", "-g").replace("$2", "")


def bridge_translate(sentences, lang):
    """sentences: list of Globasa token lists. Returns, per sentence, the lexical units after
    lexical selection as [(candidate translations, {source word index})]: candidates are
    lowercase lemmas (first = the pair's choice; multi-word ones as space-joined strings).
    A multi-word Globasa token (fe kolyo ki) gives several units with the same index."""
    # sentence and word number in every blank ([[t:n:i]]): units are routed by the blank,
    # not by output line (the stream doesn't keep one line per input sentence)
    lines = [" ".join(f"[[t:{n}:{i}]]{escape_stream(t)}[[/]]" for i, t in enumerate(toks))
             for n, toks in enumerate(sentences)]
    proc = subprocess.run(["bash", "-c", bridge_pipeline(lang)], input="\n".join(lines) + "\n",
                          capture_output=True, text=True)
    if proc.returncode or "Error" in proc.stderr or proc.stdout.lstrip().startswith("Error"):
        raise RuntimeError(f"qgb-{lang} bridge failed: {(proc.stderr or proc.stdout)[:500]}")
    result = [[] for _ in sentences]
    current = None
    for blank, body in LEX_UNIT.findall(proc.stdout):
        if blank:
            current = tuple(map(int, blank.split(":")))
        if current is None:
            continue
        n, i = current
        if n >= len(sentences) or i >= len(sentences[n]):
            continue
        cands = []
        for f in UNESCAPED_SLASH.split(body)[1:] or [body]:
            lemma = UNESCAPE.sub(r"\1", f.split("<", 1)[0]).lstrip("*#@~").lower()
            if lemma and lemma not in cands:
                cands.append(lemma)
        if cands:
            result[n].append((cands, {i}))
    return result


# --- gold --------------------------------------------------------------------------------

def merge_pieces(tokens):
    """Gold/baseline Globasa pieces (imanunenible -mo, be- krea) -> words; returns
    (words, piece index -> word index)."""
    words, owner = [], []
    glue_next = False
    for t in tokens:
        if words and (t.startswith("-") and len(t) > 1 or glue_next):
            words[-1] += t.strip("-")
        else:
            words.append(t.rstrip("-") if t.endswith("-") and len(t) > 1 else t)
        glue_next = t.endswith("-") and len(t) > 1
        owner.append(len(words) - 1)
    return words, owner


def load_gold():
    """{sid: (glb words, en tokens, set of word-level links)}: the last save per sentence,
    non-empty only."""
    last = {}
    with open(GOLD, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) >= 4:
                last[row[0]] = row
    gold = {}
    for sid, row in last.items():
        links = json.loads(row[3]) or []   # some saves hold null
        pieces = row[1].split()
        words, owner = merge_pieces(pieces)
        en = row[2].split()
        word_links = {(owner[s], t) for s, t in links
                      if 0 <= s < len(pieces) and 0 <= t < len(en)}
        if word_links:
            gold[sid] = (words, en, word_links)
    return gold


def score(pred, gold):
    """pred, gold: {sid: set of links}. Precision, recall, F1 over the gold sentences."""
    tp = sum(len(pred.get(s, set()) & g) for s, g in gold.items())
    np_ = sum(len(pred.get(s, set())) for s in gold)
    ng = sum(len(g) for g in gold.values())
    p = tp / np_ if np_ else 0.0
    r = tp / ng if ng else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def gdfa(fwd, rev):
    """grow-diag-final-and symmetrisation of two link sets."""
    links = fwd & rev
    union = fwd | rev
    neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    changed = True
    while changed:
        changed = False
        src = {s for s, _ in links}
        tgt = {t for _, t in links}
        for s, t in sorted(union - links):
            if (s not in src or t not in tgt) and any((s + a, t + b) in links for a, b in neighbours):
                links.add((s, t))
                src.add(s)
                tgt.add(t)
                changed = True
    src = {s for s, _ in links}
    tgt = {t for _, t in links}
    for s, t in sorted(union - links):
        if s not in src and t not in tgt:
            links.add((s, t))
            src.add(s)
            tgt.add(t)
    return links


@lru_cache(maxsize=None)
def pharaoh(line):
    return frozenset(tuple(map(int, p.split("-"))) for p in line.split() if "-" in p)


# --- Wiktionary (English edition, WiktionaryLMDB) ---------------------------------------

# TMX language -> Wiktionary translation-table codes
WIKT_CODES = {"zh": ["cmn", "zh"], "es-MX": ["es"], "fil": ["tl", "fil"], "no": ["nb", "no", "nn"],
              "sr": ["sh", "sr"], "ko": ["ko"], "fa": ["fa", "pes"]}
STRESS_LANGS = {"ru", "uk", "be", "bg", "sr"}


def norm_tok(tok, lang):
    t = unicodedata.normalize("NFD", tok.lower())
    if lang in STRESS_LANGS:
        t = t.replace("́", "").replace("̀", "")
    return unicodedata.normalize("NFC", t)


def english_entries(db, expr):
    """[(word, pos)] entries of a wiktionary_db.WiktionaryDB spelled exactly like expr (prefix scan
    over its senses keys "word\0pos", every part of speech)."""
    pref = expr.encode() + b"\x00"
    out = []
    with db.env.begin(db=db.db_senses) as txn:
        cur = txn.cursor()
        if cur.set_range(pref):
            for k, _ in cur:
                k = bytes(k)
                if not k.startswith(pref):
                    break
                out.append(tuple(k.decode("utf-8").split("\x00", 1)))
    return out
