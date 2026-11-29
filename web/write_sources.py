"""SOURCES.json for the browser translator bundle: every repository and pinned version it is built from.

The pairs and the Apertium tools are GPL, so a published bundle must point to its exact sources.
This lists GlobasaLexiTools, the Globasa pairs, the monolingual dictionaries they compile against,
the tool sources build_wasm.sh pins, the npm packages (Pyodide, onnxruntime-web) and the Hugging
Face model revisions, each with its commit.

    python3 web/write_sources.py            write web/dist/SOURCES.json (warnings on stderr)
    python3 web/write_sources.py --check    ... and exit 1 if a repository has uncommitted changes
                                            or its commit is not the head of its public branch

deploy.sh --push runs --check: a bundle only goes public when its sources are public.
"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAIRS_DIR = os.path.join(ROOT, "GlobasaTranslation")
PAIRS = ["apertium-qgb", "apertium-qgb-eng", "apertium-qgb-spa", "apertium-qgb-epo", "apertium-qgb-fra",
         "apertium-qgb-deu", "apertium-qgb-nld", "apertium-qgb-jpn"]
MONO = ["apertium-eng", "apertium-spa", "apertium-epo", "apertium-fra", "apertium-deu", "apertium-nld", "apertium-jpn"]
# monolingual dictionaries with local commits: published from these forks, not from upstream
FORKS = {"apertium-eng": "https://github.com/Palaeos/apertium-eng.git",
         "apertium-epo": "https://github.com/Palaeos/apertium-epo.git",
         "apertium-jpn": "https://github.com/Palaeos/apertium-jpn.git"}


def git(path, *args):
    r = subprocess.run(["git", "-C", path, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


# the parts of GlobasaLexiTools the bundle is built from (other uncommitted files do not matter)
OWN_PATHS = ["web", "apertium_common.py", "clause_rules_to_apertium.py", "build_bidix.py"]


def repo_entry(path, url, problems, paths=()):
    name = os.path.basename(path)
    head = git(path, "rev-parse", "HEAD")
    branch = git(path, "branch", "--show-current")
    dirty = bool(git(path, "status", "--porcelain", "--untracked-files=no", "--", *paths))
    if dirty:
        problems.append(f"{name}: uncommitted changes")
    remote = subprocess.run(["git", "ls-remote", url, f"refs/heads/{branch}"], capture_output=True, text=True,
                            env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), timeout=60)
    public = remote.stdout.split()[0] if remote.returncode == 0 and remote.stdout.strip() else ""
    if not public:
        problems.append(f"{name}: {url} (branch {branch}) not reachable or empty: create/push it")
    elif public != head:
        # an older commit of the upstream branch is public too: HEAD is in the tracked branch's history
        origin = git(path, "remote", "get-url", "origin")
        behind_ok = (origin.removesuffix(".git").lower() == url.removesuffix(".git").lower()
                     and git(path, "rev-list", "--count", "@{u}..HEAD") == "0")
        if not behind_ok:
            problems.append(f"{name}: {head[:8]} is not the head of {url} {branch} ({public[:8]}): push it")
    return {"repo": url.removesuffix(".git"), "branch": branch, "commit": head, "uncommitted_changes": dirty}


def main():
    check = "--check" in sys.argv
    problems = []
    sources = {"built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "licence": "GPL-3.0-or-later (see LICENSE); the components below keep their own licences"}
    sources["GlobasaLexiTools"] = repo_entry(ROOT, "https://github.com/Palaeos/GlobasaLexiTools.git", problems, OWN_PATHS)
    sources["pairs"] = {}
    for p in PAIRS:
        d = os.path.join(PAIRS_DIR, p)
        sources["pairs"][p] = repo_entry(d, git(d, "remote", "get-url", "origin") or f"https://github.com/Palaeos/{p}.git",
                                         problems)
    sources["monolingual"] = {}
    for m in MONO:
        d = os.path.join(PAIRS_DIR, m)
        sources["monolingual"][m] = repo_entry(d, FORKS.get(m) or git(d, "remote", "get-url", "origin"), problems)
    # tool sources pinned in build_wasm.sh: "name url commit"
    wasm = open(os.path.join(HERE, "build_wasm.sh"), encoding="utf-8").read()
    sources["wasm_tools"] = {name: {"repo": url.removesuffix(".git"), "commit": rev}
                             for name, url, rev in re.findall(r'^\s*"(\S+) (https://\S+) (\S+)"', wasm, re.M)}
    sources["wasm_tools"]["emsdk"] = {"version": re.search(r'EMSDK_VERSION:-([^}]+)\}', wasm).group(1)}
    pkg = json.load(open(os.path.join(HERE, "package.json"), encoding="utf-8"))
    sources["npm"] = pkg.get("dependencies", {}) | pkg.get("devDependencies", {})
    models = json.load(open(os.path.join(HERE, "models.json"), encoding="utf-8"))
    sources["models"] = {k: {"repo": f"https://huggingface.co/{v['repo']}", "revision": v["revision"]}
                         for k, v in models.items() if isinstance(v, dict) and v.get("repo")}
    for k, v in sources["models"].items():
        if not v["revision"]:
            problems.append(f"model {k}: no Hugging Face revision pinned (web/upload_models.py)")
    out = os.path.join(HERE, "dist", "SOURCES.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(sources, f, ensure_ascii=False, indent=1)
    print(f"wrote {out}")
    for p in problems:
        print(f"  not public yet: {p}", file=sys.stderr)
    if check and problems:
        sys.exit(f"{len(problems)} source(s) not public: commit/push them before publishing")


main()
