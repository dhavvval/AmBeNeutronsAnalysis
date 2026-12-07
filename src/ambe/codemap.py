"""
Map of the code, its outputs and the decks, generated from the files themselves.

    python3 src/ambe/codemap.py --out <file.md> [--fls-dir DIR] [--current deck1,deck2]

Sections: every `ambe` command (module, flags, csv/parquet read and written, runs recorded
in the provenance manifests); who writes and who reads each csv/parquet; for each deck in
docs/presentations, every figure with the function whose filename template matches it and
the command that last ran in the figure's output folder before the file was written.
Decks are compiled with `pdflatex -recorder` into a temporary directory unless --fls-dir
already holds the .fls/.log/.pdf. Standard library only.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE_DIRS = ("src/ambe", "scripts")
DECKS = REPO / "docs" / "presentations"
READ = {"read_csv", "read_parquet", "read_table", "ParquetFile", "read_json", "load"}
WRITE = {"to_csv", "to_parquet", "savefig", "write_text", "to_json", "dump"}
IMG = re.compile(r"<([^<>,\s][^<>,]*?\.(?:png|pdf|jpe?g))>", re.I)


def _tmpl(node):
    """(regex, number of literal characters, longest literal piece) for a str constant, f-string or str + str."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return re.escape(node.value), len(node.value), node.value
    if isinstance(node, ast.JoinedStr):
        rx, n, key = "", 0, ""
        for v in node.values:
            if isinstance(v, ast.Constant):
                rx, n = rx + re.escape(str(v.value)), n + len(str(v.value))
                key = max(key, str(v.value), key=len)
            else:
                rx += ".+?"
        return rx, n, key
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _tmpl(node.left), _tmpl(node.right)
        if a is None and b is None:
            return None
        a, b = a or (".+?", 0, ""), b or (".+?", 0, "")
        return a[0] + b[0], a[1] + b[1], max(a[2], b[2], key=len)
    return None


class Mod:
    def __init__(self, path: Path):
        self.path = path
        self.rel = path.relative_to(REPO).as_posix()
        parts = list(path.relative_to(REPO).with_suffix("").parts)
        self.name = ".".join(parts[1:] if parts[0] == "src" else parts)
        src = path.read_text(errors="replace")
        self.lines = src.count("\n") + 1
        tree = ast.parse(src)
        self.doc = (ast.get_docstring(tree) or "").strip()
        self.funcs = sorted(((n.name, n.lineno, n.end_lineno) for n in ast.walk(tree)
                             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), key=lambda f: f[1])
        parent = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        self.templates, self.artifacts, self.consts = [], [], set()
        self.flags, self.imports = defaultdict(list), set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                self.consts.add(n.value)
                if isinstance(parent.get(n), (ast.JoinedStr, ast.FormattedValue)):
                    continue
            if isinstance(n, (ast.Constant, ast.JoinedStr, ast.BinOp)):
                t = _tmpl(n)
                if t and t[1] >= 4:
                    self.templates.append((t[0], t[1], t[2], ast.unparse(n), self.func_at(n.lineno), n.lineno))
            if isinstance(n, ast.Call):
                fn = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
                if fn in ("csv_path", "parquet_path") and n.args:
                    self.artifacts.append((fn.split("_")[0], ast.unparse(n.args[0]), self._mode(n, parent),
                                           self.func_at(n.lineno), n.lineno))
                elif fn == "add_argument" and n.args and isinstance(n.args[0], ast.Constant):
                    flag = str(n.args[0].value)
                    if flag.startswith("-"):
                        hlp = next((k.value.value for k in n.keywords if k.arg == "help"
                                    and isinstance(k.value, ast.Constant)), "")
                        self.flags[self.func_at(n.lineno)].append((flag, " ".join(str(hlp).split())))
            if isinstance(n, ast.ImportFrom):
                if n.level:
                    base = self.name.split(".")[: len(self.name.split(".")) - n.level]
                    mod = ".".join(base + ([n.module] if n.module else []))
                    names = [mod] if n.module else [f"{mod}.{a.name}" for a in n.names]
                else:
                    names = [n.module or ""]
                self.imports.update(x for x in names if x.startswith(("ambe", "scripts")))
            if isinstance(n, ast.Import):
                self.imports.update(a.name for a in n.names if a.name.startswith(("ambe", "scripts")))

    def func_at(self, line: int) -> str:
        best = None
        for name, a, b in self.funcs:
            if a <= line <= (b or a) and (best is None or a >= best[1]):
                best = (name, a)
        return best[0] if best else "<module>"

    @staticmethod
    def _mode(n, parent) -> str:
        p = n
        for _ in range(5):
            p = parent.get(p)
            if p is None:
                break
            if isinstance(p, ast.Call):
                fn = p.func.attr if isinstance(p.func, ast.Attribute) else getattr(p.func, "id", "")
                if fn in READ:
                    return "r"
                if fn in WRITE:
                    return "w"
        return "ref"


def scan_code() -> dict[str, Mod]:
    mods = {}
    for d in CODE_DIRS:
        for p in sorted((REPO / d).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            try:
                m = Mod(p)
            except SyntaxError:
                continue
            mods[m.name] = m
    return mods


def commands() -> dict[tuple, str]:
    tree = ast.parse((REPO / "src/ambe/cli.py").read_text())
    for n in ast.walk(tree):
        tgt = n.target if isinstance(n, ast.AnnAssign) else (n.targets[0] if isinstance(n, ast.Assign) else None)
        if getattr(tgt, "id", "") == "COMMANDS":
            return ast.literal_eval(n.value)
    return {}


_CLOSURE: dict = {}


def closure(name: str, mods: dict) -> set:
    if name in _CLOSURE:
        return _CLOSURE[name]
    seen, todo = set(), [name]
    while todo:
        x = todo.pop()
        if x in seen:
            continue
        seen.add(x)
        for c in (mods[x].imports if x in mods else ()):
            todo.append(c if c in mods else c.rsplit(".", 1)[0])
    _CLOSURE[name] = seen
    return seen


def template_index(mods: dict) -> tuple[dict, list]:
    exact, pats = defaultdict(list), []
    for m in mods.values():
        for rx, n, key, text, func, line in m.templates:
            if ".+?" not in rx:
                exact[key].append((n, m.name, func, line, text))
            elif len(key) >= 4:
                pats.append((re.compile(rx), n, key, rx.startswith(".+?"), m.name, func, line, text))
    return exact, pats


def manifests() -> list[dict]:
    out = []
    for pat in ("ambe_output/*/configs/provenance_ambe_*.json", "ambe_output/*/*/configs/provenance_ambe_*.json"):
        for p in (REPO).glob(pat):
            try:
                d = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            argv = [str(a) for a in d.get("argv", [])]
            i = next((k for k, a in enumerate(argv[:-1]) if (a, argv[k + 1]) in CMDS), None)
            if i is None:
                continue
            out.append(dict(run=p.parent.parent.relative_to(REPO).as_posix(),
                            utc=dt.datetime.strptime(d["utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc),
                            key=(argv[i], argv[i + 1]), argv="ambe " + " ".join(argv[i:]),
                            clean=d.get("clean")))
    return sorted(out, key=lambda m: m["utc"])


def compile_decks(out: Path, names: list[str]) -> None:
    env = dict(os.environ, max_print_line="100000")

    def one(n):
        subprocess.run(["pdflatex", "-recorder", "-interaction=nonstopmode", f"-output-directory={out}", f"{n}.tex"],
                       cwd=DECKS, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, names))


def deck_figures(fls_dir: Path, name: str) -> tuple[list[dict], list[str]]:
    log = fls_dir / f"{name}.log"
    pages = {}
    if log.exists():
        text = log.read_text(errors="replace")
        page = 0
        for m in re.finditer(r"\[(\d+)(?=[\s<{\]])|" + IMG.pattern, text, re.I):
            if m.group(1):
                page = int(m.group(1))
            elif m.group(2) and m.group(2).startswith("/exp") and m.group(2) not in pages:
                pages[m.group(2)] = page
    figs, seen = [], set()
    fls = fls_dir / f"{name}.fls"
    for line in (fls.read_text(errors="replace").splitlines() if fls.exists() else []):
        if not line.startswith("INPUT "):
            continue
        p = line[6:].strip()
        if not re.search(r"\.(png|pdf|jpe?g)$", p, re.I) or not p.startswith("/exp") or p in seen:
            continue
        if p.startswith(str(fls_dir)):
            continue
        seen.add(p)
        figs.append(dict(path=p, page=pages.get(p)))
    titles = []
    pdf = fls_dir / f"{name}.pdf"
    if pdf.exists():
        r = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True)
        for pg in r.stdout.split("\f")[:-1] if r.stdout.endswith("\f") else r.stdout.split("\f"):
            first = next((ln.strip() for ln in pg.splitlines() if ln.strip()), "")
            titles.append(re.sub(r"\s{2,}", " ", first)[:70])
    missing = re.findall(r"File `([^']+)' not found", log.read_text(errors="replace")) if log.exists() else []
    return sorted(figs, key=lambda f: (f["page"] or 10 ** 6)), titles, sorted(set(missing))


def producer(path: str, index: tuple, by_sub: dict) -> list[tuple]:
    exact, pats = index
    p = Path(path)
    stem, fname, sub = p.stem, p.name, p.parent.name
    keys = (stem, fname, f"{sub}/{stem}", f"{sub}/{fname}")
    joined = "\n".join(keys)
    cands = [(n + 1000, "full", mn, func, line, text) for k in keys for n, mn, func, line, text in exact.get(k, ())]
    if "__" in stem:
        base = stem.split("__")[0]
        cands += [(n + 900, "full", mn, func, line, text + "  (ctx.filename: name__campaign__run)")
                  for n, mn, func, line, text in exact.get(base, ())]
    for rx, n, key, lead, mn, func, line, text in pats:
        if key not in joined:
            continue
        if n >= max(5, 0.3 * len(stem)) and any(rx.fullmatch(k) for k in keys):
            cands.append((n, "full", mn, func, line, text))
        elif n >= 8 and not lead and rx.match(stem):
            cands.append((n, "prefix", mn, func, line, text))
    if not cands:
        return []
    subs = by_sub.get(sub, set())
    cands.sort(key=lambda c: (c[1] == "full", c[2] in subs, c[0]), reverse=True)
    best = cands[0]
    uniq = []
    for c in cands:
        if (c[1], c[2] in subs, c[0]) != (best[1], best[2] in subs, best[0]):
            break
        if (c[2], c[3]) not in [(u[2], u[3]) for u in uniq]:
            uniq.append(c)
    return uniq[:3]


def run_of(path: str) -> str | None:
    rel = os.path.relpath(path, REPO)
    parts = Path(rel).parts
    if len(parts) > 2 and parts[0] == "ambe_output":
        return "/".join(parts[:3] if parts[1] == "ambe_data" else parts[:2])
    return None


def _fmt_t(t):
    return t.strftime("%Y-%m-%d") if t else ""


def main(argv=None):
    ap = argparse.ArgumentParser(prog="codemap")
    ap.add_argument("--out", required=True, help="markdown file to write")
    ap.add_argument("--fls-dir", default=None, help="directory with <deck>.fls/.log/.pdf from pdflatex -recorder")
    ap.add_argument("--current", default="", help="comma-separated deck names listed first")
    a = ap.parse_args(argv)

    global CMDS
    CMDS = commands()
    mods = scan_code()
    mans = manifests()
    by_key = defaultdict(list)
    by_run = defaultdict(list)
    for m in mans:
        by_key[m["key"]].append(m)
        by_run[m["run"]].append(m)
    by_sub = defaultdict(set)
    for m in mods.values():
        for c in m.consts:
            if re.fullmatch(r"[A-Za-z0-9_\-]{3,}", c):
                by_sub[c].add(m.name)
    index = template_index(mods)
    mod_cmds = defaultdict(list)
    for k, v in CMDS.items():
        mod_cmds[v.split(":")[0]].append(k)

    names = sorted(p.stem for p in DECKS.glob("*.tex"))
    cur = [n for n in a.current.split(",") if n in names]
    names = cur + [n for n in names if n not in cur]
    fls_dir = Path(a.fls_dir) if a.fls_dir else Path(tempfile.mkdtemp(prefix="codemap_"))
    todo = [n for n in names if not (fls_dir / f"{n}.fls").exists()]
    if todo:
        compile_decks(fls_dir, todo)

    L = ["---", "type: reference", "campaign: ambe-codebase", "status: current", f"date: {dt.date.today()}",
         "generator: AmBeNeutronsAnalysis/src/ambe/codemap.py", "---", "",
         f"# Code map: AmBeNeutronsAnalysis (generated {dt.date.today()})", "",
         "Generated by `python3 src/ambe/codemap.py`. Do not edit by hand; rerun it.", "",
         "How each column is found:", "",
         "- **module / function**: `src/ambe/cli.py` COMMANDS and the module's own code.",
         "- **reads / writes**: `ctx.csv_path(...)` / `ctx.parquet_path(...)` calls inside "
         "`pd.read_*` (r) or `.to_*` (w); `ref` = path built and used elsewhere.",
         "- **runs**: provenance manifests `ambe_output/<run>/configs/provenance_ambe_*.json`, one per command run. "
         f"The record starts on {_fmt_t(mans[0]['utc']) if mans else '?'}: 0 runs means not run since then, not unused.",
         "- **figure → function**: the string or f-string in the code whose pattern matches the "
         "file name (`full`), or the start of it (`prefix`). Several equally good matches are all listed.",
         "- **figure → command**: the last manifest in the figure's output folder written before the "
         "figure file. ✓ = that command's module is the matched function's module or imports it.", ""]

    # ---- commands
    L += ["## 1. `ambe` commands", "",
          "| command | module:function | lines | runs | first | last | last config |", "|---|---|---:|---:|---|---|---|"]
    for (g, c), target in CMDS.items():
        mn, fn = target.split(":")
        m = mods.get(mn)
        rs = by_key.get((g, c), [])
        cfg = ""
        if rs:
            mm = re.search(r"--config\s+(\S+)", rs[-1]["argv"])
            cfg = Path(mm.group(1)).name if mm else ""
        L.append(f"| `ambe {g} {c}` | `{mn}:{fn}` | {m.lines if m else '?'} | {len(rs)} | "
                 f"{_fmt_t(rs[0]['utc']) if rs else ''} | {_fmt_t(rs[-1]['utc']) if rs else ''} | {cfg} |")
    L.append("")

    L += ["## 2. Command details", ""]
    seen_mod = set()
    for (g, c), target in CMDS.items():
        mn, fn = target.split(":")
        m = mods.get(mn)
        if m is None:
            continue
        L += [f"### `ambe {g} {c}` → [{m.rel}]({m.rel})", ""]
        if m.doc and mn not in seen_mod:
            L += ["> " + " ".join(m.doc.split("\n\n")[0].split()), ""]
        if mn in seen_mod:
            L += [f"Same module as an earlier command; artifacts listed there.", ""]
        fl = m.flags.get(fn) or [x for k, v in m.flags.items() if k.startswith(fn) for x in v]
        if fl:
            L += ["Flags: " + "; ".join(f"`{f}`" + (f" ({h[:110]})" if h else "") for f, h in fl), ""]
        if mn not in seen_mod:
            w = sorted({f"`{x[1]}`" for x in m.artifacts if x[2] == "w"})
            r = sorted({f"`{x[1]}`" for x in m.artifacts if x[2] == "r"})
            if w:
                L += ["Writes: " + ", ".join(w), ""]
            if r:
                L += ["Reads: " + ", ".join(r), ""]
            uses = sorted(x for x in m.imports if x in mods and x != mn and not x.endswith(("context", "plotting", "io", "paths")))
            if uses:
                L += ["Uses: " + ", ".join(f"`{u}`" for u in uses), ""]
        rs = by_key.get((g, c), [])
        if rs:
            ex = []
            for x in reversed(rs):
                if x["argv"] not in ex:
                    ex.append(x["argv"])
                if len(ex) == 3:
                    break
            L += ["Recent runs:", ""] + [f"    {e}" for e in ex] + [""]
        seen_mod.add(mn)

    # ---- artifacts
    L += ["## 3. Who writes and who reads each csv / parquet", "",
          "Names are the argument of `csv_path` / `parquet_path`; `{...}` parts are filled at run time.", "",
          "| kind | name | written by | read by |", "|---|---|---|---|"]
    art = defaultdict(lambda: {"w": set(), "r": set(), "ref": set()})
    for m in mods.values():
        for kind, name, mode, func, line in m.artifacts:
            art[(kind, name)][mode].add(f"{m.name.split('.')[-1]}:{func}")
    for (kind, name), d in sorted(art.items(), key=lambda kv: kv[0][1]):
        if not d["w"] and not d["r"]:
            continue
        L.append(f"| {kind} | `{name}` | {', '.join(sorted(d['w']))} | {', '.join(sorted(d['r']))} |")
    L.append("")

    # ---- other modules
    in_cli = {v.split(':')[0] for v in CMDS.values()}
    reach = set().union(*(closure(x, mods) for x in in_cli)) if in_cli else set()
    L += ["## 4. Modules no `ambe` command reaches", "",
          "Not imported, directly or indirectly, by any module in COMMANDS: run by path, by "
          "`python -m`, from shell launchers, or no longer used.", "",
          "| module | lines | first docstring line |", "|---|---:|---|"]
    for mn, m in sorted(mods.items()):
        if mn not in reach and not mn.endswith("__init__"):
            first = " ".join(m.doc.split("\n\n")[0].split())[:120]
            L.append(f"| [{m.rel}]({m.rel}) | {m.lines} | {first} |")
    L.append("")

    # ---- decks
    L += ["## 5. Decks: every figure, the function that draws it, the command that last ran", ""]
    summary = ["| deck | pages | figures | matched to code | command ✓ | output folders |", "|---|---:|---:|---:|---:|---|"]
    body = []
    for n in names:
        figs, titles, missing = deck_figures(fls_dir, n)
        nmatch = ncmd = 0
        runs = defaultdict(int)
        rows = []
        for f in figs:
            p = Path(f["path"])
            exists = p.exists()
            mtime = dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc) if exists else None
            prod = producer(f["path"], index, by_sub)
            run = run_of(f["path"])
            if run:
                runs[run] += 1
            cmd, ok = "", ""
            if run and mtime:
                prev = [x for x in by_run.get(run, []) if x["utc"] <= mtime + dt.timedelta(seconds=120)]
                if prev:
                    cmd = prev[-1]["argv"]
                    cm = CMDS[prev[-1]["key"]].split(":")[0]
                    if prod and any(c[2] in closure(cm, mods) for c in prod):
                        ok = "✓"
            if not cmd and prod:
                ks = list(dict.fromkeys(k for c in prod for k in mod_cmds.get(c[2], [])))
                if ks:
                    cmd = "(no manifest before the file) module of " + " / ".join(f"`ambe {g} {c}`" for g, c in ks[:3])
            nmatch += bool(prod)
            ncmd += ok == "✓"
            where = os.path.relpath(f["path"], REPO) if f["path"].startswith(str(REPO)) else f["path"]
            prods = "<br>".join(f"`{c[2].split('.')[-1]}:{c[3]}` L{c[4]}" + (" (prefix)" if c[1] == "prefix" else "")
                                for c in prod) or ("**not found**" + (
                "; folder name in " + ", ".join(f"`{x.split('.')[-1]}`" for x in sorted(by_sub[p.parent.name])[:3])
                if by_sub.get(p.parent.name) else ""))
            pg = f["page"] or ""
            title = titles[f["page"] - 1] if f["page"] and f["page"] <= len(titles) else ""
            rows.append(f"| {pg} | {title.replace('|', '/')} | `{where}` | {prods} | "
                        f"{('`' + cmd + '`') if cmd and not cmd.startswith('(') else cmd} {ok} |")
        folders = ", ".join(f"`{r.split('/', 1)[1]}` ({k})" for r, k in sorted(runs.items(), key=lambda kv: -kv[1]))
        summary.append(f"| [{n}](#{n}) | {len(titles)} | {len(figs)} | {nmatch} | {ncmd} | {folders} |")
        body += [f"### {n}", "", f"`docs/presentations/{n}.tex`: {len(titles)} pages, {len(figs)} figures."
                 + (f" **Missing files: {len(missing)}** ({', '.join(missing[:6])})." if missing else ""), ""]
        if rows:
            body += ["| page | slide title | figure | function | command (✓ = consistent) |", "|---:|---|---|---|---|"] + rows
        body.append("")
    L += summary + [""] + body
    Path(a.out).write_text("\n".join(L) + "\n")
    if not a.fls_dir:
        shutil.rmtree(fls_dir, ignore_errors=True)
    print(f"[codemap] {a.out}: {len(CMDS)} commands, {len(mods)} modules, {len(mans)} manifests, {len(names)} decks"
          + (f" (fls in {fls_dir})" if a.fls_dir else ""))


CMDS: dict = {}

if __name__ == "__main__":
    main()
