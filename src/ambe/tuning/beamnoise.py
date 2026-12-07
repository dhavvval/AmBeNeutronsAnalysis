"""
Data-driven dark-noise overlay for beam MC (Michel / dirt-muon tuning samples).

    ambe tune beamnoise --config configs/mctune_beamnoise_v1.yaml [--jobs 2] [--max-runs N]

Per run of inputs.run_list, root/slim_beamnoise.C (toolanalysis container) keeps the beam spills that pass
Doran's data event cuts (BeamCluster_extract/extract_data.C) and have no tank cluster
(numberOfClusters <= cuts.max_clusters) in the window type cuts.extended, with their tank hits; every cuts.prescale-th
of them is written (optional, default 1).
The per-run files are merged into <run_dir>/root/beamnoise_<run_name>.root: tree Event with
eventTimeTank, hitT, hitPE, hitChankey, the OverlayFile format of ToolAnalysis DummyTriggerHitsOverlay.

  beamnoise_runs.csv      per run: entries, beam spills passing the data cuts, selected and kept spills, hits, max hit time
  beamnoise_hittime.csv   hits per kept spill in 100 ns bins of hitT
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..context import RunContext

MACRO = Path(__file__).parent / "root" / "slim_beamnoise.C"
SLIM_RE = re.compile(r"SLIM (\S+) entries (\d+) beam (\d+) selected (\d+) kept (\d+) hits (\d+) maxhitT (\S+)")


def _container(ctx: RunContext, cmd: str) -> subprocess.CompletedProcess:
    full = f"cd {ctx.inputs['ta_repo']}; source Setup.sh >/dev/null 2>&1; {cmd}"
    return subprocess.run(["singularity", "exec", "-B", "/exp/annie:/exp/annie", "-B", "/pnfs:/pnfs",
                           ctx.inputs["image"], "bash", "-c", full], capture_output=True, text=True)


def _prescale(ctx: RunContext) -> int:
    return int(ctx.cuts.get('prescale', 1))


def _cut_key(ctx: RunContext) -> str:
    return f"extended={int(ctx.cuts['extended'])},max_clusters={int(ctx.cuts['max_clusters'])},prescale={_prescale(ctx)}"


def slim_run(ctx: RunContext, run: int, out: Path) -> dict:
    src = Path(ctx.inputs["beamcluster_dir"]) / f"BeamCluster_{run}.root"
    tmp = out.with_name(out.stem + ".tmp.root")
    r = _container(ctx, f"root -l -b -q '{MACRO}(\"{src}\",\"{tmp}\",{int(ctx.cuts['extended'])},"
                        f"{int(ctx.cuts['max_clusters'])},{_prescale(ctx)})'")
    m = SLIM_RE.search(r.stdout)
    if r.returncode != 0 or m is None or not tmp.exists():
        raise SystemExit(f"[tune beamnoise] run {run} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    tmp.rename(out)
    row = dict(run=run, entries=int(m[2]), beam=int(m[3]), selected=int(m[4]), kept=int(m[5]), hits=int(m[6]),
               max_hitT=float(m[7]), cuts=_cut_key(ctx))
    out.with_suffix(".json").write_text(json.dumps(row))
    print(f"[tune beamnoise] R{run}: {row['selected']}/{row['beam']} beam spills selected, {row['kept']} kept, "
          f"{row['hits']} hits", flush=True)
    return row


def hit_time_profile(path: Path, t_max: float = 2500.0, width: float = 100.0) -> pd.DataFrame:
    import awkward as ak
    import uproot
    t = uproot.open(path)["Event"]
    n_spills = t.num_entries
    edges = None
    counts = None
    for a in t.iterate(["hitT"], step_size="200 MB"):
        x = ak.to_numpy(ak.flatten(a.hitT))
        if edges is None:
            edges = np.arange(np.floor(min(x.min(), 0) / width) * width, max(t_max, 2500.0) + width, width)
            counts = np.zeros(len(edges) - 1)
        counts += np.histogram(np.clip(x, edges[0], edges[-1] - 1e-9), edges)[0]
    return pd.DataFrame(dict(t_lo=edges[:-1], t_hi=edges[1:], hits=counts, hits_per_spill=counts / n_spills))


def run(ctx: RunContext, jobs: int, max_runs: Optional[int]):
    runs = [int(x) for x in Path(ctx.inputs["run_list"]).read_text().split()]
    if max_runs:
        runs = runs[:max_runs]
    part_dir = ctx.run_dir / "root" / "per_run"
    part_dir.mkdir(parents=True, exist_ok=True)

    def one(r):
        out = part_dir / f"beamnoise_R{r}.root"
        if out.exists() and out.with_suffix(".json").exists():
            row = json.loads(out.with_suffix(".json").read_text())
            if row.get("cuts") == _cut_key(ctx):
                return row
        return slim_run(ctx, r, out)

    with ThreadPoolExecutor(jobs) as ex:
        rows = list(ex.map(one, runs))
    df = pd.DataFrame(rows)
    ctx.csv_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(ctx.csv_path("beamnoise_runs"), index=False)

    merged = ctx.run_dir / "root" / f"beamnoise_{ctx.run_name}.root"
    parts = " ".join(str(part_dir / f"beamnoise_R{r}.root") for r in runs)
    r = _container(ctx, f"hadd -f {merged} {parts}")
    if r.returncode != 0:
        raise SystemExit(f"[tune beamnoise] hadd failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    prof = hit_time_profile(merged, float(df.max_hitT.max()))
    prof.to_csv(ctx.csv_path("beamnoise_hittime"), index=False)
    print(f"[tune beamnoise] {len(runs)} runs, {df.selected.sum()} of {df.beam.sum()} beam spills selected, "
          f"{df.kept.sum()} kept, {df.hits.sum()} hits ({df.hits.sum() / max(df.kept.sum(), 1):.2f} per spill), "
          f"max hitT {df.max_hitT.max():.0f} ns -> {merged}")


def cli(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune beamnoise")
    p.add_argument("--jobs", type=int, default=2, help="runs slimmed in parallel")
    p.add_argument("--max-runs", type=int, help="pilot: first N runs of the list")
    a = p.parse_args(list(argv or []))
    for k in ("run_list", "beamcluster_dir", "image", "ta_repo"):
        if k not in ctx.inputs:
            p.error(f"config inputs.{k} missing")
    for k in ("extended", "max_clusters"):
        if k not in ctx.cuts:
            p.error(f"config cuts.{k} missing")
    run(ctx, a.jobs, a.max_runs)
