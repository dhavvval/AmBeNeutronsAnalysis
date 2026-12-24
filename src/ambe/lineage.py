"""
Change impact and frozen (blessed) results for the AmBe chain.

    ambe impact [--changed PATH ...] [--since REF] [--out FILE]
    ambe freeze PATH [PATH ...] --reason TEXT

`impact` follows a change through the recorded chain: changed files -> `ambe` commands that
import them -> run directories those commands wrote (provenance manifests) -> runs whose configs
read those outputs -> documents that cite them. It ends with three recovery recipes: undo the
change, rebuild the affected chain with it, and reproduce the pre-change results.

`freeze` adds paths to configs/frozen_paths.txt and removes write permission. The `ambe` CLI
refuses to run into a frozen run directory; the Claude hook and sandbox read the same list.
"""

from __future__ import annotations

import argparse
import ast
import datetime as _dt
import json
import os
import re
import stat
import subprocess
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
APP = REPO.parent
CAMPAIGNS = Path(os.environ.get("AMBE_CAMPAIGNS", "/exp/annie/data/users/dajana/campaigns"))
PATCHES = CAMPAIGNS.parent / "patches"
FROZEN_LIST = Path(os.environ.get("AMBE_FROZEN_LIST") or os.environ.get("ANNIE_FROZEN_LIST")
                   or REPO / "configs" / "frozen_paths.txt")

CODE_SPECS = {
    "AmBeNeutronsAnalysis": (REPO, ["src", "configs", "workflow", "scripts", "pyproject.toml"]),
    "EB_BC_TA": (APP / "EB_BC_TA", ["UserTools", "configfiles", "DataModel", "Makefile"]),
    "EB_BC_TA_pr/full": (APP / "EB_BC_TA_pr" / "full", ["UserTools", "configfiles", "DataModel", "Makefile"]),
    "EventBuild": (APP / "EventBuild", ["UserTools", "configfiles", "DataModel", "Makefile"]),
    "grid_wcsim": (APP / "grid_wcsim", ["*.py", "*.sh", "*.mac", "*.txt"]),
}
TA_PRODUCT_HINTS = {
    "AmBeWF": "AmBe_MC_toolchain", "BeamClusterAnalysisMC": "AmBe_MC_toolchain",
    "AmBeWaveform": "AmBeWaveforms", "BeamClusterAnalysis": "BeamCluster",
    "CC_MC_RECO": "genie",
}


# --------------------------------------------------------------------------- frozen list
def frozen_paths(path: Path | None = None) -> list[Path]:
    try:
        lines = Path(path or FROZEN_LIST).read_text().splitlines()
    except OSError:
        return []
    out = []
    for ln in lines:
        p = ln.split("#", 1)[0].strip().rstrip("/")
        if p.startswith("/"):
            out.append(Path(p))
    return out


def _under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def frozen_hit(path: Path) -> Path | None:
    path = Path(os.path.normpath(path))
    return next((f for f in frozen_paths() if _under(path, f)), None)


def frozen_inside(directory: Path) -> list[Path]:
    directory = Path(os.path.normpath(directory))
    return [f for f in frozen_paths() if f != directory and directory in f.parents]


def check_run_dir(run_dir: Path) -> None:
    """Called by the `ambe` CLI before anything is written into run_dir."""
    hit = frozen_hit(run_dir)
    if hit:
        raise SystemExit(f"[frozen] {run_dir} is frozen ({hit}, listed in {FROZEN_LIST}).\n"
                         "Blessed results are never rewritten. Copy the config with a new run_name to rerun.")
    inside = frozen_inside(run_dir)
    if inside:
        print(f"[frozen] {run_dir} holds frozen results; writes to them are refused:", flush=True)
        for f in inside:
            print(f"           {f}", flush=True)


def freeze(paths: list[str], reason: str) -> list[str]:
    stamp = _dt.date.today().isoformat()
    have = {str(p) for p in frozen_paths()}
    lines = []
    for raw in paths:
        p = Path(raw).resolve()
        if not p.exists():
            raise SystemExit(f"[freeze] {p} does not exist")
        targets = [p] if p.is_file() else [p, *p.rglob("*")]
        for t in targets:
            if not t.is_symlink():
                t.chmod(t.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        if str(p) not in have:
            lines.append(f"{p}    # frozen {stamp}: {reason}")
    if lines:
        FROZEN_LIST.chmod(FROZEN_LIST.stat().st_mode | stat.S_IWUSR) if FROZEN_LIST.exists() else None
        with open(FROZEN_LIST, "a") as fh:
            fh.write("\n".join(lines) + "\n")
    return lines


# --------------------------------------------------------------------------- changed files
def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def repo_of(path: Path) -> tuple[str, Path] | None:
    path = path.resolve()
    best = None
    for name, (root, _) in CODE_SPECS.items():
        if _under(path, root.resolve()) and (best is None or len(str(root)) > len(str(best[1]))):
            best = (name, root.resolve())
    return best


def working_changes(name: str, since: str | None = None) -> list[Path]:
    root, specs = CODE_SPECS[name]
    if not (root / ".git").exists():
        return []
    rng = [since] if since else ["HEAD"]
    tracked = _git(root, "diff", "--name-only", *rng, "--", *specs).split()
    untracked = _git(root, "ls-files", "-o", "--exclude-standard", "--", *specs).split()
    return sorted({(root / f) for f in tracked + untracked})


def file_state(path: Path) -> str:
    hit = repo_of(path)
    if not hit:
        return "outside repos"
    _, root = hit
    rel = str(path.resolve().relative_to(root))
    if not path.exists():
        return "deleted"
    if _git(root, "ls-files", "--error-unmatch", rel).strip():
        return "modified" if _git(root, "diff", "--name-only", "HEAD", "--", rel).strip() else "unchanged vs HEAD"
    return "NEW (untracked)"


# --------------------------------------------------------------------------- ambe import graph
def module_name(path: Path) -> str | None:
    src = REPO / "src"
    try:
        rel = path.resolve().relative_to(src.resolve())
    except ValueError:
        return None
    if rel.suffix != ".py":
        return None
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def import_graph() -> dict[str, set[str]]:
    mods = {module_name(p): p for p in (REPO / "src" / "ambe").rglob("*.py")}
    mods.pop(None, None)
    graph: dict[str, set[str]] = {}
    for mod, path in mods.items():
        pkg = mod if path.name == "__init__.py" else mod.rsplit(".", 1)[0]
        deps: set[str] = set()
        try:
            tree = ast.parse(path.read_text(errors="replace"))
        except SyntaxError:
            graph[mod] = deps
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                deps.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = pkg.split(".")[: len(pkg.split(".")) - node.level + 1]
                    head = ".".join(base + ([node.module] if node.module else []))
                else:
                    head = node.module or ""
                deps.add(head)
                deps.update(f"{head}.{a.name}" for a in node.names)
        graph[mod] = {d for d in deps if d in mods and d != mod}
    return graph


def importers(changed: set[str], graph: dict[str, set[str]]) -> set[str]:
    rev = defaultdict(set)
    for m, deps in graph.items():
        for d in deps:
            rev[d].add(m)
    seen, todo = set(changed), list(changed)
    while todo:
        for m in rev[todo.pop()]:
            if m not in seen:
                seen.add(m)
                todo.append(m)
    return seen


def commands() -> dict[tuple[str, str], str]:
    from .cli import COMMANDS
    return {k: v.split(":")[0] for k, v in COMMANDS.items()}


# --------------------------------------------------------------------------- manifests and configs
def output_root() -> Path:
    from .paths import output_root as _root
    return _root()


def load_runs(root: Path | None = None) -> list[dict]:
    root = root or output_root()
    latest: dict[tuple, dict] = {}
    for mf in root.glob("**/configs/provenance_ambe_*.json"):
        try:
            rec = json.loads(mf.read_text())
        except (OSError, ValueError):
            continue
        argv = rec.get("argv") or []
        if len(argv) < 3:
            continue
        cfg = (rec.get("config") or {}).get("path")
        if not cfg and "--config" in argv:
            cfg = str((REPO / argv[argv.index("--config") + 1]).resolve())
        run = {"run_dir": Path(os.path.realpath(mf.parent.parent)), "cmd": (argv[1], argv[2]),
               "config": os.path.realpath(cfg) if cfg else None, "utc": rec.get("utc", ""),
               "argv": argv, "head": ((rec.get("repos") or {}).get("AmBeNeutronsAnalysis") or {}).get("head"),
               "clean": ((rec.get("repos") or {}).get("AmBeNeutronsAnalysis") or {}).get("clean")}
        key = (str(run["run_dir"]), run["cmd"], cfg)
        if key not in latest or run["utc"] > latest[key]["utc"]:
            latest[key] = run
    return sorted(latest.values(), key=lambda r: r["utc"])


CFG_RE = re.compile(r"configs/[A-Za-z0-9_./-]+\.ya?ml")
OUT_RE = re.compile(r"ambe_output/[A-Za-z0-9_./-]+")


def config_refs(cfg: Path, run_dirs: list[Path]) -> tuple[set[Path], set[Path]]:
    try:
        text = cfg.read_text(errors="replace")
    except OSError:
        return set(), set()
    cfgs = {Path(os.path.realpath(REPO / m)) for m in CFG_RE.findall(text)} - {cfg}
    outs = set()
    for m in OUT_RE.findall(text):
        p = Path(os.path.realpath(REPO / m))
        hit = [d for d in run_dirs if _under(p, d)]
        if hit:
            outs.add(max(hit, key=lambda d: len(str(d))))
    return cfgs, outs


# --------------------------------------------------------------------------- impact
def impact(changed: list[Path]) -> dict:
    changed = [Path(os.path.abspath(p)) for p in changed]
    by_repo = defaultdict(list)
    for p in changed:
        hit = repo_of(p)
        by_repo[hit[0] if hit else "other"].append(p)

    graph = import_graph()
    changed_mods = {m for p in by_repo.get("AmBeNeutronsAnalysis", []) if (m := module_name(p))}
    touched_mods = importers(changed_mods, graph)
    cmd_mod = commands()
    entry = "ambe.cli" in touched_mods
    affected_cmds = set(cmd_mod) if entry else {k for k, m in cmd_mod.items() if m in touched_mods}

    runs = load_runs()
    root = Path(os.path.realpath(output_root()))
    run_dirs = sorted({r["run_dir"] for r in runs}, key=lambda d: -len(str(d)))
    changed_cfgs = {Path(os.path.realpath(p)) for p in by_repo.get("AmBeNeutronsAnalysis", []) if p.suffix in (".yaml", ".yml")}

    all_cfgs = {Path(r["config"]) for r in runs if r["config"]} | {Path(os.path.realpath(c)) for c in (REPO / "configs").glob("*.yaml")}
    refs = {c: config_refs(c, run_dirs) for c in all_cfgs}

    hit_runs: dict[tuple, str] = {}
    for r in runs:
        cfg = Path(r["config"]) if r["config"] else None
        if r["cmd"] in affected_cmds:
            hit_runs[(str(r["run_dir"]), r["cmd"])] = ("CLI entry point changed" if entry else
                                                       f"command imports changed code ({'/'.join(r['cmd'])})")
        elif cfg in changed_cfgs:
            hit_runs[(str(r["run_dir"]), r["cmd"])] = f"config changed ({cfg.name})"

    edges = []
    for _ in range(10):
        hot_dirs = {Path(k[0]) for k in hit_runs}
        hot_cfgs = changed_cfgs | {Path(r["config"]) for r in runs
                                   if r["config"] and (str(r["run_dir"]), r["cmd"]) in hit_runs}
        grew = False
        for r in runs:
            key = (str(r["run_dir"]), r["cmd"])
            if key in hit_runs or not r["config"]:
                continue
            cfg = Path(r["config"])
            up_cfgs, up_dirs = refs.get(cfg, (set(), set()))
            via = sorted(os.path.relpath(c, REPO) for c in up_cfgs & hot_cfgs) + \
                sorted(os.path.relpath(d, root) for d in up_dirs & hot_dirs)
            if via:
                hit_runs[key] = "reads " + ", ".join(via)
                edges.append((via, key))
                grew = True
        if not grew:
            break

    affected = [dict(r, why=hit_runs[(str(r["run_dir"]), r["cmd"])]) for r in runs
                if (str(r["run_dir"]), r["cmd"]) in hit_runs]
    return {"changed": changed, "by_repo": dict(by_repo), "changed_mods": changed_mods, "entry": entry,
            "touched_mods": touched_mods, "affected_cmds": affected_cmds, "affected": affected,
            "graph": graph}


def documents(run_dirs: list[Path], limit: int = 40) -> dict[str, list[str]]:
    needles = sorted({d.name for d in run_dirs if len(d.name) > 5})
    if not needles:
        return {}
    roots = [str(REPO / "docs"), str(CAMPAIGNS)]
    args = ["grep", "-rlF", "--include=*.md", "--include=*.tex"]
    for n in needles:
        args += ["-e", n]
    try:
        files = subprocess.run(args + roots, capture_output=True, text=True, timeout=120).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return {}
    out = {}
    for f in files[: limit * 3]:
        try:
            text = Path(f).read_text(errors="replace")
        except OSError:
            continue
        hits = [n for n in needles if n in text]
        if hits:
            out[f] = hits
    return dict(sorted(out.items())[:limit])


def doc_status() -> dict[str, str]:
    try:
        entries = json.loads((CAMPAIGNS / "index.json").read_text())
    except (OSError, ValueError):
        return {}
    return {e["path"]: e.get("status", "") + ("" if e.get("approved") else " (proposed)") for e in entries}


def ta_section(by_repo: dict) -> list[str]:
    lines = []
    for name in ("EB_BC_TA", "EB_BC_TA_pr/full", "EventBuild"):
        files = by_repo.get(name, [])
        if not files:
            continue
        root = CODE_SPECS[name][0]
        tools = {p.relative_to(root).parts[1] for p in files if p.relative_to(root).parts[0] == "UserTools"
                 and len(p.relative_to(root).parts) > 2}
        chains = {p.relative_to(root).parts[1] for p in files if p.relative_to(root).parts[0] == "configfiles"
                  and len(p.relative_to(root).parts) > 2}
        for tc in (root / "configfiles").glob("*/ToolsConfig"):
            text = tc.read_text(errors="replace")
            if any(re.search(rf"\b{re.escape(t)}\b", text) for t in tools):
                chains.add(tc.parent.name)
        lines.append(f"- **{name}**: tools {sorted(tools) or '-'}; toolchains using them {sorted(chains) or '-'}")
        fams = sorted({fam for ch in chains for key, fam in TA_PRODUCT_HINTS.items() if key in ch})
        if fams:
            cfgs = sorted(c.name for c in (REPO / "configs").glob("*.yaml")
                          if any(f in c.read_text(errors="replace") for f in fams))
            lines.append(f"  - product families built by these chains: {fams}; `ambe` configs reading them: "
                         f"{', '.join(cfgs[:25]) or '-'}{' …' if len(cfgs) > 25 else ''}")
        lines.append(f"  - pnfs products do **not** change until they are regenerated. To propagate: rebuild "
                     f"`{name}` in the toolanalysis container (`make <toolchain>`; WCSim lib first on "
                     "LD_LIBRARY_PATH), pilot one file, rebuild the grid tarball, resubmit (asks), then rerun the "
                     "`ambe` configs above under new run names.")
    grid = by_repo.get("grid_wcsim", [])
    if grid:
        lines.append(f"- **grid_wcsim**: {', '.join(str(p.relative_to(CODE_SPECS['grid_wcsim'][0])) for p in grid)} "
                     "— affects future submissions/staging only; existing products are unchanged.")
    return lines


def report(res: dict, docs_limit: int = 40, full: bool = False) -> str:
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    root = output_root().resolve()
    L = [f"# Change impact — {now}", "", "## 1. What changed"]
    graph = res["graph"]
    for repo, files in sorted(res["by_repo"].items()):
        L.append(f"- **{repo}**")
        for p in files:
            line = f"  - `{p}` — {file_state(p)}"
            mod = module_name(p)
            if mod and mod in graph:
                base = sorted(graph[mod])
                users = sorted(m for m, d in graph.items() if mod in d)
                line += f"; builds on {', '.join(base[:8]) or 'no ambe modules'}; imported by {', '.join(users[:8]) or 'nothing yet'}"
            if frozen_hit(p):
                line += f"; **FROZEN ({frozen_hit(p)})**"
            L.append(line)
    cmds = sorted("ambe " + " ".join(c) for c in res["affected_cmds"])
    L += ["", "## 2. `ambe` commands that run the changed code"]
    if res.get("entry"):
        L.append(f"**ALL {len(cmds)} commands**: the change reaches `ambe.cli`, the entry point every command passes "
                 "through. Outputs change only if the change alters what commands compute or where they write.")
    else:
        L.append(", ".join(f"`{c}`" for c in cmds) if cmds else "none (no changed module is imported by a CLI command)")

    aff = res["affected"]
    L += ["", f"## 3. Run directories with results produced by affected commands or configs ({len(aff)})"]
    if aff:
        L += ["", "| run dir | command | config | last run (UTC) | why | frozen |", "|---|---|---|---|---|---|"]
        for r in (aff if full or len(aff) <= 60 else aff[-60:]):
            d = Path(r["run_dir"]).resolve()
            fz = frozen_hit(d) or (frozen_inside(d) and f"{len(frozen_inside(d))} frozen file(s) inside")
            cfg = Path(r["config"]).name if r["config"] else "?"
            L.append(f"| `{d.relative_to(root) if _under(d, root) else d}` | {' '.join(r['cmd'])} | {cfg} | "
                     f"{r['utc']} | {r['why']} | {'**' + str(fz) + '**' if fz else ''} |")
        if not full and len(aff) > 60:
            L.append(f"\n… {len(aff) - 60} older rows not shown (`--full`).")
    else:
        L.append("none recorded")

    dirs = sorted({Path(r["run_dir"]).resolve() for r in aff})
    docs = documents(dirs, docs_limit)
    status = doc_status()
    L += ["", f"## 4. Documents that cite these results ({len(docs)})"]
    L += [f"- `{f}` — cites {', '.join(n)}{' — ' + status[f] if f in status else ''}" for f, n in docs.items()] or ["none found"]

    frozen_rows = [d for d in dirs if frozen_hit(d) or frozen_inside(d)]
    L += ["", "## 5. Frozen / blessed results in the affected set"]
    L += [f"- `{d}` → {frozen_hit(d) or ', '.join(map(str, frozen_inside(d)))}" for d in frozen_rows] or ["none"]

    ta = ta_section(res["by_repo"])
    if ta:
        L += ["", "## 6. Upstream (ToolAnalysis / grid)"] + ta

    L += ["", "## 7. Recovery", "", "**a. Undo the change**"]
    for repo, files in sorted(res["by_repo"].items()):
        if repo not in CODE_SPECS:
            continue
        rootp = CODE_SPECS[repo][0]
        rel = " ".join(str(p.relative_to(rootp)) for p in files if p.exists() and file_state(p) == "modified")
        new = " ".join(str(p.relative_to(rootp)) for p in files if file_state(p) == "NEW (untracked)")
        if rel:
            patch = PATCHES / f"change_{repo.replace('/', '_')}_{_dt.datetime.now():%Y%m%dT%H%M}.patch"
            L += [f"- `mkdir -p {PATCHES} && git -C {rootp} diff -- {rel} > {patch}`  (keep the change)",
                  f"- `git -C {rootp} checkout -- {rel}`  (restore the committed version; this also drops any OTHER "
                  "uncommitted edits in these files, so read the saved patch first and re-apply what you keep)"]
        if new:
            L.append(f"- new files, move aside to drop them: `{new}`")
    if aff:
        L += ["", "**b. Rebuild the affected chain with the change** (in this order; frozen runs go to a new run_name)"]
        for r in (aff if full or len(aff) <= 60 else aff[-60:]):
            d = Path(r["run_dir"]).resolve()
            argv = " ".join(r["argv"])
            if frozen_hit(d):
                L.append(f"- FROZEN `{d.name}`: copy `{Path(r['config']).name}` with a new `run_name`, then `{argv}` on the copy")
            else:
                L.append(f"- `{argv}`")
        heads = sorted({(r["head"] or "?")[:9] + ("" if r["clean"] else " (dirty)") for r in aff})
        L += ["", "**c. Reproduce the pre-change results** — recorded AmBeNeutronsAnalysis commits: " + ", ".join(heads),
              "- `git -C " + str(REPO) + " stash push -m pre-impact && git -C " + str(REPO) + " checkout <head>`, "
              "rerun the list in (b) into new run names, then `git checkout -` and `git stash pop`.",
              "- '(dirty)' manifests had uncommitted edits: their exact state is not recoverable from git."]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ambe impact|freeze")
    sub = ap.add_subparsers(dest="cmd", required=True)
    im = sub.add_parser("impact", help="what a change affects downstream, and how to recover")
    im.add_argument("--changed", nargs="*", default=None, help="files; default: working-tree code changes")
    im.add_argument("--since", default=None, help="git ref to diff against instead of HEAD")
    im.add_argument("--out", default=None)
    im.add_argument("--docs", type=int, default=40)
    im.add_argument("--full", action="store_true", help="list every affected run, not only the newest 60")
    fz = sub.add_parser("freeze", help="mark results as frozen (blessed) and read-only")
    fz.add_argument("paths", nargs="+")
    fz.add_argument("--reason", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "freeze":
        for ln in freeze(a.paths, a.reason) or ["(already frozen)"]:
            print(ln)
        return 0

    if a.changed:
        changed = [Path(p) for p in a.changed]
    else:
        changed = [p for name in CODE_SPECS for p in working_changes(name, a.since)]
    if not changed:
        print("no changed code/config files")
        return 0
    text = report(impact(changed), a.docs, a.full)
    if a.out:
        Path(a.out).write_text(text)
        print(f"written {a.out}")
    print(text)
    return 0
