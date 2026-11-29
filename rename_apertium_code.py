"""Rename the Apertium language code of Globasa (glb -> qgb, decided 2026-11-29) in git checkouts.

A code token is OLD standing alone: not next to a letter or digit (glb-eng, eng_glb, "glb",
apertium-glb.glb.dix, LANG1=glb). Upper case (GLB_NEURAL, ENG_GLB_NEURAL) is renamed as well,
to upper case. Inside a word (apertium_glbdir, tglb) nothing is touched: the report lists such
glued words separately, to be renamed by hand where they are code.

    python3 rename_apertium_code.py report DIR...   every distinct context with counts (no change)
    python3 rename_apertium_code.py apply DIR...    rename tracked paths (git mv), rewrite contents

Only files git tracks are touched; binary files (a NUL byte) only get their path renamed.
Contexts that must keep the old code (data language tags, e.g. the TMX's glb-x-fokus) are listed
as regular expressions, one per line, in the file named by RENAME_KEEP (default:
rename_apertium_code.keep next to this script); a token whose context matches one is left.
A line "PATH_RE<TAB>CONTEXT_RE" applies only to files whose path (relative to the repo) matches
PATH_RE. CONTEXT_RE is searched (use ^…$ to match the whole context).
RENAME_ONLY=FILE (same format) turns the tool around: only contexts matching one of its rules are
renamed (for repos where the old code is mostly data, e.g. GlobasaLexiTools itself).
OLD / NEW: environment variables RENAME_OLD (default glb) and RENAME_NEW (default qgb).
"""
import collections
import os
import re
import subprocess
import sys

OLD = os.environ.get("RENAME_OLD", "glb")
NEW = os.environ.get("RENAME_NEW", "qgb")
HERE = os.path.dirname(os.path.abspath(__file__))
KEEP_FILE = os.environ.get("RENAME_KEEP", os.path.join(HERE, "rename_apertium_code.keep"))

GLUED = re.compile(rf"[A-Za-z0-9_]*(?:{OLD}|{OLD.upper()})[A-Za-z0-9_]*")
TOKEN = re.compile(rf"(?<![A-Za-z0-9])({OLD}|{OLD.upper()})(?![A-Za-z0-9])")
# the context shown in the report and matched by the keep list: the token with its
# identifier-like surroundings (apertium-glb-eng.glb-eng.dix, GLB_NEURAL, xml:lang="glb")
CONTEXT = re.compile(rf"[\w.\-/@:=\"'<>]*?(?<![A-Za-z0-9])(?:{OLD}|{OLD.upper()})(?![A-Za-z0-9])[\w.\-/@:=\"'<>]*")


ONLY_FILE = os.environ.get("RENAME_ONLY")


def load_keep(path=KEEP_FILE):
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        rules = []
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            path, _, ctx = line.rstrip("\n").rpartition("\t")
            rules.append((re.compile(path) if path else None, re.compile(ctx)))
        return rules


def tracked(repo):
    out = subprocess.run(["git", "-C", repo, "ls-files", "-z"], capture_output=True, check=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def new_token(tok):
    return NEW.upper() if tok.isupper() else NEW


def matches(rules, ctx, rel):
    return any(c.search(ctx) and (p is None or p.search(rel)) for p, c in rules)


def rename_text(text, keep, hits, rel="", only=None):
    """text with the code tokens renamed outside kept contexts; hits counts contexts."""
    out, pos = [], 0
    for m in CONTEXT.finditer(text):
        ctx = m.group(0)
        kept = matches(keep, ctx, rel) or (only is not None and not matches(only, ctx, rel))
        hits[(ctx, kept)] += 1
        out.append(text[pos:m.start()])
        out.append(ctx if kept else TOKEN.sub(lambda t: new_token(t.group(1)), ctx))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def read_text(path):
    with open(path, "rb") as f:
        data = f.read()
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def process(repo, apply, keep, only=None):
    hits = collections.Counter()
    glued = collections.Counter()
    where = {}
    changed = 0
    for rel in tracked(repo):
        path = os.path.join(repo, rel)
        if not os.path.isfile(path) or os.path.islink(path):
            continue
        text = read_text(path)
        if text is not None:
            for g in GLUED.findall(text):
                if not TOKEN.search(g):
                    glued[(g, rel)] += 1
            local = collections.Counter()
            new = rename_text(text, keep, local, rel, only)
            for k, n in local.items():
                hits[k] += n
                where.setdefault(k, rel)
            if apply and new != text:
                with open(path, "w", encoding="utf-8", newline="") as f:
                    f.write(new)
                changed += 1
    renames = []
    for rel in tracked(repo):
        parts = rel.split("/")
        new_parts = [p if only is not None and not matches(only, p, rel) else
                     TOKEN.sub(lambda t: new_token(t.group(1)), p) for p in parts]
        if new_parts != parts:
            renames.append((rel, "/".join(new_parts)))
    if apply:
        for old, new in renames:
            d = os.path.dirname(os.path.join(repo, new))
            os.makedirs(d, exist_ok=True)
            subprocess.run(["git", "-C", repo, "mv", old, new], check=True)
    return hits, where, renames, changed, glued


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("report", "apply"):
        sys.exit(__doc__)
    apply = sys.argv[1] == "apply"
    keep = load_keep()
    only = load_keep(ONLY_FILE) if ONLY_FILE else None
    for repo in sys.argv[2:]:
        hits, where, renames, changed, glued = process(repo, apply, keep, only)
        print(f"== {repo}: {sum(hits.values())} tokens in {len(hits)} contexts, "
              f"{len(renames)} paths, {changed} files rewritten")
        if not apply:
            for (ctx, kept), n in sorted(hits.items(), key=lambda kv: (-kv[1], kv[0])):
                print(f"{n:6} {'KEEP ' if kept else ''}{ctx}\t{where[(ctx, kept)]}")
            for old, new in renames:
                print(f"  mv {old} -> {new}")
            for (g, rel), n in sorted(glued.items()):
                print(f"  glued {n:4} {g}\t{rel}")


main()
