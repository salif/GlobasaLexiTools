"""Mode manifests for the browser translator (web/), generated from the compiled pairs.

For every installed Globasa mode of the pairs in PAIRS, builds the pipeline the apertium
command runs for plain text: apertium-destxt, then the mode as apertium-wblank-mode
rewrites it (apertium-normalize first, word-bound blanks attached after the analyser and
detached before generation; taken from the installed apertium-wblank-mode itself), then
apertium-retxt. The AP_SETVAR stream command goes in after destxt and out before retxt.
Writes

    web/dist/pairs/index.json      the modes: label, languages, preferences, size
    web/dist/pairs/<mode>.json     ordered steps (wasm tool or Python script) and files
    web/dist/pairs/files/<dir>/... the compiled files and Python steps, copied

Paths inside the pipelines become /p/<pair dir>/<file>, the same in the wasm tools'
file system and in Pyodide's. Generated output: never edit by hand, rerun instead.

    python3 web/build_modes.py
"""
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from apertium_common import APERTIUM_ROOT  # noqa: E402

PAIRS = ["qgb-eng", "qgb-fra", "qgb-spa", "qgb-epo", "qgb-deu", "qgb-nld", "qgb-jpn"]
# Not in the browser: grc (treebank corpus pipelines); qgb->jpn is empty by choice (no Japanese
# lexicon yet), so only jpn->qgb of qgb-jpn is built.
EXCLUDED = {"qgb-grc": "corpus pipelines, not text",
            "Globasa → Japanese": "no Japanese lexicon yet; Japanese → Globasa only"}
SKIP_MODES = {"qgb-jpn": lambda src, tgt: src == "qgb"}
# sed steps run as web/py/sed.py (a GNU sed subset) in Pyodide, at /web/sed.py
SED = os.path.join(HERE, "py", "sed.py")
EXTRA_FILES = {SED: "/web/sed.py"}
OUT = os.path.join(HERE, "dist", "pairs")
TOOLS = {"lt-proc", "cg-proc", "apertium-tagger", "apertium-pretransfer", "lrx-proc",
         "lsx-proc", "apertium-anaphora", "rtx-proc", "apertium-destxt", "apertium-retxt",
         "apertium-normalize", "apertium-wblank-attach", "apertium-wblank-detach"}
# Files of the apertium installation itself, served from web/dist/wasm/ (build_wasm.sh)
SYSTEM_FILES = {"/usr/share/apertium/nfcn.nrm": "/icu/nfcn.nrm"}
DATA_EXT = (".py", ".tsv", ".json", ".lst")
LANG_NAMES = {"qgb": "Globasa", "eng": "English", "deu": "German", "fra": "French",
              "nld": "Dutch", "spa": "Spanish", "epo": "Esperanto", "jpn": "Japanese"}
# Same as the Word Viewer's translation aide: choice = one option at a time.
PREF_KINDS = {"eng_variety": "choice"}

# Python steps that need a local NLP service, and the switch that turns each off.
# The runner sets the switch and reports "(fallback: no neural service in browser)".
# qgb-neural.py's manfem and render stages need no service and run as they are.
NEURAL = {"qgb-neural.py": ("QGB_NEURAL", {"parse", "coref", "focus"}),
          "eng-qgb-neural.py": ("ENG_QGB_NEURAL", None),
          "fra-qgb-neural.py": ("FRA_QGB_NEURAL", None)}
# ... except for these languages: qgb-neural.py jpn builds its analysis from the stream itself
# (glb-neural-jpn.py plugin, no service), so its focus stage runs as it is.
NO_SERVICE = {("qgb-neural.py", "jpn")}
# a Python step importing MeCab (tokenize.py of jpn->qgb): the page loads src/mecab.mjs first
MECAB_RE = re.compile(r"^\s*import MeCab\b", re.M)

# Steps whose service the page can stand in for with a model of its own (src/tagger.mjs), keyed
# by the step's script and arguments: the step's client is pointed at http://browser-nlp
# (py/runner.py answers it); the "neural" switch above stays the fallback when the browser model
# is not loaded. needs_parse: without the parser files the step is not run on the browser model
# (the switch turns it off). no_parser: added to the note when the parser is missing. fallback:
# what the browser model never gives (always labelled).
# LitBank mode (src/coref.mjs): LitBank annotates people, places, organisations, facilities,
# vehicles and GPEs only; chapters/scene breaks start a new document
LITBANK_LIMIT = ("LitBank model: people, places, organisations and vehicles only, so it/its for "
                 "things gets no chain; no chain crosses a chapter heading or scene break")
# needs_coref: run on the browser model only with the LitBank mode on (else the neural switch);
# note_coref / fallback_coref: note and limit when the mode is on.
ENG_PAGE = {"lang": "eng", "env": {"ENG_NLP_URL": "http://browser-nlp", "QGB_NLP_URL": "http://browser-nlp"}}
BROWSER_NLP = {
    ("eng-qgb-neural.py", "pos"): {
        **ENG_PAGE, "note": "in-browser tagger and parser (stanza combined + gum tagger, combined parser; "
                            "non-transformer)",
        "no_parser": "no parser in browser, so the name and that/which checks are skipped"},
    ("eng-qgb-neural.py", "coref"): {
        **ENG_PAGE, "needs_parse": True, "note": "in-browser parser",
        "fallback": "no coreference model in browser (LitBank mode off); sesu only for an agreeing "
                    "pronoun subject with no other owner in the clause",
        "note_coref": "in-browser parser + LitBank coreference (bert-base, LitBank-trained)",
        "fallback_coref": LITBANK_LIMIT},
    ("qgb-neural.py", "eng", "parse"): {
        **ENG_PAGE, "needs_parse": True, "note": "in-browser parser (questions)"},
    ("qgb-neural.py", "eng", "focus"): {
        **ENG_PAGE, "needs_parse": True, "needs_coref": True,
        "note": "in-browser parser + LitBank coreference (focus tracking)",
        "note_coref": "in-browser parser + LitBank coreference (focus tracking)",
        "fallback_coref": LITBANK_LIMIT},
}

JOIN_RE = re.compile(r'os\.path\.join\(\s*(?:HERE|_HERE)\s*,\s*"\.\."\s*,\s*"([^"]+)"(?:\s*,\s*"([^"]+)")?\s*\)')


def virtual(path):
    """Absolute pair path -> /p/<dir>/<file> (or the EXTRA_FILES path)."""
    if path in EXTRA_FILES:
        return EXTRA_FILES[path]
    rel = os.path.relpath(path, APERTIUM_ROOT)
    if rel.startswith(".."):
        raise ValueError(f"outside {APERTIUM_ROOT}: {path}")
    return "/p/" + rel.replace(os.sep, "/")


def mode_langs(name):
    m = re.fullmatch(r"([a-z]{2,3})(?:_\w+)?-([a-z]{2,3})(?:_(\w+))?", name)
    return (m.group(1), m.group(2), m.group(3)) if m else (None, None, None)


def read_prefs(path):
    """[{id, kind, description, options}] from prefs/<mode>.xml (as the translation aide)."""
    if not os.path.exists(path):
        return []
    out = []
    for pref in ET.parse(path).getroot().iter("preference"):
        desc = next((d.text for d in pref.findall("description") if d.get("lang") == "eng"), None) \
            or next((d.text for d in pref.findall("description")), "") or pref.get("id")
        out.append({"id": pref.get("id"), "kind": PREF_KINDS.get(pref.get("id"), "switch"),
                    "description": " ".join(desc.split()),
                    "options": [o.get("id") for o in pref.iter("option")]})
    return out


def dir_data(d):
    """Top-level data and script files of a pair folder."""
    return [os.path.join(d, f) for f in sorted(os.listdir(d))
            if f.endswith(DATA_EXT) and os.path.isfile(os.path.join(d, f))]


def script_refs(script, d):
    """Files a Python step reads: names of files in its folder that occur in its text,
    and os.path.join(HERE, "..", dir[, file]) references to sibling folders."""
    text = open(script, encoding="utf-8").read()
    refs = set()
    for f in os.listdir(d):
        p = os.path.join(d, f)
        if os.path.isfile(p) and f"\"{f}\"" in text:
            refs.add(p)
    for sub, f in JOIN_RE.findall(text):
        other = os.path.join(APERTIUM_ROOT, sub)
        if not os.path.isdir(other):
            continue
        if f:
            if os.path.isfile(os.path.join(other, f)):
                refs.add(os.path.join(other, f))
        else:
            refs.update(dir_data(other))
    return refs


def url_path(v):
    """virtual path -> path under pairs/files/ (/p/a/b -> a/b, /web/sed.py -> _web/sed.py)"""
    return v[len("/p/"):] if v.startswith("/p/") else "_" + v.lstrip("/")


def build_mode(pair, d, name):
    steps, files = [], set(dir_data(d))
    needs = set()
    mode = subprocess.run(["apertium-wblank-mode", os.path.join(d, "modes", name + ".mode")],
                          capture_output=True, text=True, check=True).stdout.strip()
    # $1 = -g (generator), $2 = "" (tagger option), as the apertium command passes them
    cmds = [c.strip().replace("$1", "-g").replace("$2", "") for c in mode.split(" | ")]
    for cmd in ["apertium-destxt"] + cmds + ["apertium-retxt"]:
        argv = shlex.split(cmd)
        if argv[0] == "python3":
            argv = [a for a in argv[1:] if a != "-I"]
            script = argv[0]
            files.add(script)
            files |= script_refs(script, os.path.dirname(script))
            args = []
            for a in argv[1:]:           # e.g. fra-qgb-imparfait.py <pair>/fra-qgb.imparfait.json
                if a.startswith("/"):
                    files.add(a)
                    args.append(virtual(a))
                else:
                    args.append(a)
            step = {"py": virtual(script), "args": args, "cmd": cmd}
            base = os.path.basename(script)
            if MECAB_RE.search(open(script, encoding="utf-8").read()):
                needs.add("mecab")
            if base in NEURAL and (base, argv[1] if len(argv) > 1 else "") not in NO_SERVICE:
                env, stages = NEURAL[base]
                stage = argv[-1] if len(argv) > 1 else ""
                if stages is None or stage in stages:
                    step["neural"] = env
                if (base, *argv[1:]) in BROWSER_NLP:
                    step["browser_nlp"] = BROWSER_NLP[(base, *argv[1:])]
            steps.append(step)
        elif argv[0] in TOOLS:
            args = []
            for a in argv[1:]:
                if a in SYSTEM_FILES:
                    args.append(SYSTEM_FILES[a])
                elif a.startswith("/"):
                    files.add(a)
                    args.append(virtual(a))
                else:
                    args.append(a)
            steps.append({"tool": argv[0], "args": args, "cmd": cmd})   # cmd: native, for tests
        elif argv[0] == "sed":
            files.add(SED)
            args = []
            for a in argv[1:]:           # sed -E -f <pair>/apertium-qgb-jpn.jpn-qgb.case.sed
                if a.startswith("/"):
                    files.add(a)
                    args.append(virtual(a))
                else:
                    args.append(a)
            steps.append({"py": EXTRA_FILES[SED], "args": args, "cmd": cmd})
        else:
            raise ValueError(f"{name}: unsupported step {argv[0]!r}")
    missing = sorted(f for f in files if not os.path.exists(f))
    if missing:
        raise FileNotFoundError(f"{name}: missing {missing[0]}")
    return steps, files, sorted(needs)


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "files"))
    index, copied = [], set()
    for pair in PAIRS:
        d = os.path.join(APERTIUM_ROOT, f"apertium-{pair}")
        xml = open(os.path.join(d, "modes.xml"), encoding="utf-8").read()
        for m in re.finditer(r'<mode name="([^"]+)"([^>]*)>', xml):
            name, attrs = m.groups()
            src, tgt, variant = mode_langs(name)
            if 'install="yes"' not in attrs or "qgb" not in (src, tgt):
                continue
            if pair in SKIP_MODES and SKIP_MODES[pair](src, tgt):
                continue
            if not os.path.exists(os.path.join(d, "modes", name + ".mode")):
                continue
            steps, files, needs = build_mode(pair, d, name)
            text = open(os.path.join(d, "modes", name + ".mode"), encoding="utf-8").read()
            prefs = read_prefs(os.path.join(d, "prefs", name + ".xml"))
            if "qgb-story.py" in text and not any(p["id"] == "story" for p in prefs):
                prefs.append({"id": "story", "kind": "switch", "options": [],
                              "description": 'Story mode: narrative past without "le"'})
            entries = []
            for f in sorted(files):
                v = virtual(f)
                dst = os.path.join(OUT, "files", url_path(v))
                if v not in copied:
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copyfile(f, dst)
                    copied.add(v)
                entries.append({"path": v, "url": "files/" + url_path(v),
                                "size": os.path.getsize(f)})
            label = f"{LANG_NAMES.get(src, src)} → {LANG_NAMES.get(tgt, tgt)}"
            if variant:
                label += f" ({variant})"
            manifest = {"mode": name, "label": label, "src": src, "tgt": tgt, "needs": needs,
                        "steps": steps, "files": entries}
            with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=1)
            index.append({"mode": name, "label": label, "src": src, "tgt": tgt, "prefs": prefs,
                          "neural": sorted({s["neural"] for s in steps if "neural" in s}),
                          # the page offers its LitBank mode (src/coref.mjs) for this direction
                          "litbank": any("note_coref" in s.get("browser_nlp", {}) for s in steps),
                          "needs": needs, "bytes": sum(e["size"] for e in entries)})
    index.sort(key=lambda p: (p["mode"] not in ("eng-qgb", "qgb-eng"), p["label"]))
    # content hash of everything copied: the page's cache name, so a rebuild invalidates it
    h = hashlib.sha256()
    for r, _, fs in sorted(os.walk(OUT)):
        for f in sorted(fs):
            h.update(f.encode())
            with open(os.path.join(r, f), "rb") as fh:
                h.update(fh.read())
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"version": h.hexdigest()[:12], "modes": index, "excluded": EXCLUDED},
                  f, ensure_ascii=False, indent=1)
    for p in index:
        print(f"{p['mode']:16} {p['bytes'] / 1e6:6.1f} MB  {len(p['prefs'])} prefs  neural={','.join(p['neural']) or '-'}")
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs)
    print(f"{len(index)} modes, {total / 1e6:.1f} MB in {OUT}")


main()
