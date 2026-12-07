"""
MC-tuning Phase D: per-PMT-type cluster charge of OUR AmBe selection, data vs each QE scan point.

Selection (= the step-3 forward-fold candidates, configs/step3_ambe2v4_bkgnorm.yaml): TA ClusterFinder
20 ns / 5 hits + C++ time merge clusters with clusterTime in 2-67 us on veto-passing triggers; data
IC-gated (700-1200). No PE / charge-balance box.

Backgrounds (the step-3 matching): accidentals are in the MC (one 6256 dummy trigger overlaid per event
by DummyTriggerHitsOverlay); false starts are subtracted from the data as F_r x (veto-passing IC-gated
6264 clusters), F_r = frozen F_rsb_g of run r (factors csv, md5 checked).

chi2 (Doran's recipe, chi2.py): per trial, k clusters per source position drawn from data and from MC
(k = smallest data or MC count over the positions, so every position weighs the same); the data
histogram loses (k / N_pos) x the position's false-start histogram; bins merged until data and MC raw
counts are >= 10; chi2 = sum (d - m)^2 / (d_raw + m + (k / N_pos)^2 var_FS); median over the trials.

    ambe tune ambeextract --config configs/mctune_ambe_phaseD.yaml [--points P ...] [--parts data,mc]
    ambe tune ambechi2    --config configs/mctune_ambe_phaseD.yaml [--jobs N]
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..context import RunContext, load_context
from .chi2 import CHANNEL_OFFSET, TYPE_GROUPS, build_group_lookup, generate_merged_bins, load_pmt_types

BRANCHES = ["eventNumber", "clusterTime", "clusterPE", "clusterChargeBalance",
            "Cluster_HitChankey", "Cluster_HitPE"]
DEPTHS = [100, 50, 0, -50, -100]
DEFAULT_BINS = {"total": (0, 150, 1.0), "hamamatsu": (0, 60, 0.5), "watchboy": (0, 60, 0.5),
                "watchman": (0, 30, 0.5), "lux": (0, 40, 0.5), "etel": (0, 40, 0.5), "lux_etel": (0, 60, 0.5)}


def _md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _blk(ctx: RunContext) -> dict:
    blk = dict((ctx.extra or {}).get("tune_ambe") or {})
    if not blk:
        raise SystemExit(f"[tune ambe] {ctx.config_path} has no tune_ambe: block")
    return blk


def _lookup(blk: dict) -> dict:
    return build_group_lookup(load_pmt_types(blk["geometry_csv"]), blk.get("dead_mask", ()))


def cluster_table(arrays, lookup: dict, window: tuple) -> pd.DataFrame:
    """One row per cluster in window: entry, eventNumber, time, PE, CB, and q_/n_ per PMT group."""
    import awkward as ak
    ct = arrays["clusterTime"]
    entry = ak.broadcast_arrays(ak.local_index(ct, axis=0), ct)[0]
    keep = (ct >= window[0]) & (ct <= window[1])
    ids = arrays["Cluster_HitChankey"][keep]
    pes = arrays["Cluster_HitPE"][keep]
    out = pd.DataFrame({
        "entry": ak.to_numpy(ak.flatten(entry[keep])).astype(np.int64),
        "eventNumber": ak.to_numpy(ak.flatten(ak.broadcast_arrays(arrays["eventNumber"], ct)[0][keep])).astype(np.int64),
        "clusterTime": ak.to_numpy(ak.flatten(ct[keep])),
        "clusterPE": ak.to_numpy(ak.flatten(arrays["clusterPE"][keep])),
        "clusterCB": ak.to_numpy(ak.flatten(arrays["clusterChargeBalance"][keep])),
    })
    ids, pes = ak.flatten(ids, axis=1), ak.flatten(pes, axis=1)
    nh = ak.to_numpy(ak.num(ids, axis=1))
    cid = np.repeat(np.arange(len(nh)), nh)
    idx = ak.to_numpy(ak.flatten(ids)).astype(np.int64) - CHANNEL_OFFSET
    pe = ak.to_numpy(ak.flatten(pes)).astype(np.float64)
    for g, member in lookup.items():
        m = member[idx].astype(np.float64)
        out["q_" + g] = np.bincount(cid, weights=pe * m, minlength=len(nh))
        out["n_" + g] = np.bincount(cid, weights=m, minlength=len(nh)).astype(np.int32)
    return out


def entry_to_trigger(path, triggers: pd.DataFrame) -> np.ndarray:
    """Tree entry -> `ambe data randoms` trigger number (-1 if none): randoms numbers the entries with a non-zero,
    first-seen eventTimeTank. Checked against the random_triggers parquet."""
    import uproot
    with uproot.open(path) as f:
        ett = f["Event"]["eventTimeTank"].array(library="np").astype(np.int64)
    _, first = np.unique(ett, return_index=True)
    valid = np.zeros(len(ett), dtype=bool)
    valid[first] = True
    valid &= ett != 0
    trig = np.full(len(ett), -1, dtype=np.int64)
    trig[valid] = np.arange(int(valid.sum()))
    ref = triggers.set_index("trigger").event_tank_time
    k = trig[valid]
    if len(ref) != len(k) or not np.array_equal(ref.reindex(k).to_numpy(np.int64), ett[valid]):
        raise SystemExit(f"[tune ambe] {path}: entry -> trigger map does not reproduce random_triggers")
    return trig


def _read(path, wanted_entries=None, step=20000):
    import uproot
    parts = []
    with uproot.open(path) as f:
        t = f["Event"]
        for start in range(0, t.num_entries, step):
            stop = min(start + step, t.num_entries)
            if wanted_entries is not None and not np.any((wanted_entries >= start) & (wanted_entries < stop)):
                continue
            parts.append((start, t.arrays(BRANCHES, entry_start=start, entry_stop=stop)))
    return parts


# ------------------------------------------------------------------------------------------------ data
def factors(blk: dict) -> pd.DataFrame:
    p = Path(blk["factors_csv"])
    got = _md5(p)
    if got != blk["factors_md5"]:
        raise SystemExit(f"[tune ambe] {p} md5 {got} is not the frozen {blk['factors_md5']}")
    return pd.read_csv(p)


def extract_data(blk: dict, lookup: dict, window: tuple) -> pd.DataFrame:
    dctx = load_context(blk["data_config"])
    fac = factors(blk)
    bkg = int(blk["background_run"])
    ei = pd.read_parquet(dctx.parquet_path(f"{dctx.run_name}__eventindex_{blk.get('gate', 'ic')}_{blk['data_method']}"),
                         columns=["run", "trigger", "is_cosmic", "n_accepted_clusters"])
    ei = ei[~ei.is_cosmic & ei.run.isin(list(fac.run) + [bkg])]
    files = {int(Path(p).stem.split("_")[-1]): p for p in dctx.inputs["root_files"]}
    out = []
    for run, trig in ei.groupby("run"):
        rt = pd.read_parquet(dctx.parquet_path(f"{dctx.run_name}__random_triggers_{run}"),
                             columns=["trigger", "event_tank_time"])
        e2t = entry_to_trigger(files[run], rt)
        want_t = set(trig.trigger)
        want = np.sort(np.flatnonzero(np.isin(e2t, list(want_t))))
        rows = []
        for start, arr in _read(files[run], want):
            c = cluster_table(arr, lookup, window)
            c["entry"] += start
            c = c[c.entry.isin(want)]
            rows.append(c.assign(entry=e2t[c.entry.to_numpy()]))
        c = pd.concat(rows, ignore_index=True).rename(columns={"entry": "trigger"})
        n_tree = c.groupby("trigger").size().reindex(trig.trigger).fillna(0).astype(int).to_numpy()
        bad = int((n_tree != trig.n_accepted_clusters.to_numpy()).sum())
        if bad:
            raise SystemExit(f"[tune ambe] run {run}: {bad} triggers whose cluster count differs from the event index")
        c.insert(0, "run", run)
        out.append(c)
        print(f"  data run {run}: {len(trig)} veto-passing gated triggers, {len(c)} clusters", flush=True)
    d = pd.concat(out, ignore_index=True)
    return d.merge(fac[["run", "port", "x", "y", "z", "F_rsb_g"]], on="run", how="left")


# -------------------------------------------------------------------------------------------------- MC
def extract_mc(mc_config: str, method: str, lookup: dict, window: tuple, max_files: Optional[int] = None) -> pd.DataFrame:
    mctx = load_context(mc_config)
    ei = pd.read_parquet(mctx.parquet_path(f"{mctx.run_name}__eventindex_mc_{method}"),
                         columns=["_source_file", "eventNumber", "label", "sourceX", "sourceY", "sourceZ", "is_cosmic"])
    ok = ei[~ei.is_cosmic]
    import glob
    pats = mctx.inputs["root_files"]
    pats = pats if isinstance(pats, list) else [pats]
    paths = sorted(f for pat in pats for f in glob.glob(str(pat)))
    paths = [f for f in paths if Path(f).name in set(ok._source_file)] if not max_files else paths
    if max_files:
        paths = paths[:max_files]
    out = []
    for i, p in enumerate(paths):
        name = Path(p).name
        good = ok[ok._source_file == name]
        rows = [cluster_table(arr, lookup, window) for _, arr in _read(p)]
        c = pd.concat(rows, ignore_index=True).drop(columns="entry")
        c = c.merge(good[["eventNumber", "label", "sourceX", "sourceY", "sourceZ"]], on="eventNumber", how="inner")
        c.insert(0, "_source_file", name)
        out.append(c)
        if i % 50 == 0:
            print(f"  mc {i + 1}/{len(paths)} {name}: {len(c)} clusters", flush=True)
    return pd.concat(out, ignore_index=True)


def cli_extract(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune ambeextract")
    p.add_argument("--parts", default="data,mc")
    p.add_argument("--points", nargs="+", help="scan points to extract (default: all in tune_ambe.mc_configs)")
    p.add_argument("--max-files", type=int, help="MC: first N files per point (pilot)")
    a = p.parse_args(list(argv or []))
    blk = _blk(ctx)
    lookup = _lookup(blk)
    window = tuple(float(v) for v in blk["window_ns"])
    ctx.parquet_dir.mkdir(parents=True, exist_ok=True)
    if "data" in a.parts.split(","):
        print("=== data ===", flush=True)
        d = extract_data(blk, lookup, window)
        d.to_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_data"))
        print(f"  wrote {len(d)} data clusters", flush=True)
    if "mc" in a.parts.split(","):
        for point, cfg in blk["mc_configs"].items():
            if a.points and point not in a.points:
                continue
            print(f"=== MC {point} ===", flush=True)
            m = extract_mc(cfg, blk.get("mc_method", "clusterfinder"), lookup, window, a.max_files)
            m.to_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{point}"))
            print(f"  wrote {len(m)} MC clusters", flush=True)


# ------------------------------------------------------------------------------------------------ chi2
def assign_labels(data: pd.DataFrame, mc: pd.DataFrame, partial: bool = False) -> pd.DataFrame:
    """MC label of each data run: same x and z, nearest y (must agree within 1 cm)."""
    pos = mc.drop_duplicates("label")[["label", "sourceX", "sourceY", "sourceZ"]]
    lab = {}
    for r in data.drop_duplicates("run").itertuples():
        if pd.isna(r.x):
            continue
        q = pos[(np.abs(pos.sourceX - r.x) < 1) & (np.abs(pos.sourceZ - r.z) < 1)]
        i = int(np.argmin(np.abs(q.sourceY.to_numpy() - r.y))) if len(q) else -1
        if i < 0 or abs(q.sourceY.iloc[i] - r.y) > 1:
            if partial:
                print(f"[tune ambe] run {r.run}: no MC position, dropped (--partial)")
                continue
            raise SystemExit(f"[tune ambe] run {r.run}: no MC position at x={r.x:g} y={r.y:g} z={r.z:g}")
        lab[r.run] = q.label.iloc[i]
    return data.assign(label=data.run.map(lab))


def position_inputs(data: pd.DataFrame, mc: pd.DataFrame, bkg_run: int, field: str, require_hit: bool) -> dict:
    """{label: (data values, MC values, false-start values, false-start weights)} for one charge field."""
    fs = data[data.run == bkg_run]
    src = data[(data.run != bkg_run) & data.label.notna()]
    if require_hit:
        n = "n_" + field[2:]
        src, fs, mc = src[src[n] > 0], fs[fs[n] > 0], mc[mc[n] > 0]
    fsv = fs[field].to_numpy()
    out = {}
    for label, d in src.groupby("label"):
        m = mc[mc.label == label][field].to_numpy()
        F = float(d.drop_duplicates("run").F_rsb_g.sum())
        out[label] = (d[field].to_numpy(), m, fsv, F)
    return out


def chi2_subtracted(d_vals, m_vals, fs_hist_fn, bins, min_counts=10):
    cd, _ = np.histogram(d_vals, bins=bins)
    cm, _ = np.histogram(m_vals, bins=bins)
    fb = generate_merged_bins(bins, cd, cm, min_counts)
    cd, _ = np.histogram(d_vals, bins=fb)
    cm, _ = np.histogram(m_vals, bins=fb)
    fs, fs_var = fs_hist_fn(fb)
    d = cd - fs
    var = cd + cm + fs_var
    ok = var > 0
    return float(np.sum((d[ok] - cm[ok]) ** 2 / var[ok])), int(ok.sum()) - 1


def trials(inputs: dict, labels: list, bins, n_trials: int, seed: int, min_counts=10):
    rng = np.random.default_rng(seed)
    labels = [l for l in labels if l in inputs and len(inputs[l][0]) and len(inputs[l][1])]
    k = min(min(len(inputs[l][0]), len(inputs[l][1])) for l in labels)
    scale = {l: k / len(inputs[l][0]) for l in labels}

    def fs_hist(fb):
        h = np.zeros(len(fb) - 1)
        v = np.zeros(len(fb) - 1)
        for l in labels:
            c, _ = np.histogram(inputs[l][2], bins=fb)
            w = scale[l] * inputs[l][3]
            h += w * c
            v += w * w * c
        return h, v

    chi2s, dofs = [], []
    for _ in range(n_trials):
        dv = np.concatenate([rng.choice(inputs[l][0], k, replace=False) for l in labels])
        mv = np.concatenate([rng.choice(inputs[l][1], k, replace=False) for l in labels])
        c, n = chi2_subtracted(dv, mv, fs_hist, bins, min_counts)
        chi2s.append(c)
        dofs.append(n)
    n_fs = sum(scale[l] * inputs[l][3] * len(inputs[l][2]) for l in labels)
    return chi2s, dofs, k * len(labels), n_fs


def _row(task):
    point, row, group, inputs, labels, bins, n_trials, seed = task
    c, d, n, nfs = trials(inputs, labels, bins, n_trials, seed)
    lo, hi = np.percentile(c, [16, 84])
    dof = int(np.median(d))
    return dict(point=point, row=row, group=group, chi2=float(np.median(c)), dof=dof,
                chi2_dof=float(np.median(c)) / dof if dof > 0 else np.nan,
                chi2_dof_16=lo / dof if dof > 0 else np.nan, chi2_dof_84=hi / dof if dof > 0 else np.nan,
                n_per_side=n, n_false_start_subtracted=nfs, n_positions=len(labels))


def cli_chi2(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune ambechi2")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--trials", type=int)
    p.add_argument("--tag", default="")
    p.add_argument("--partial", action="store_true", help="drop data runs without an MC position (pilots)")
    a = p.parse_args(list(argv or []))
    blk = _blk(ctx)
    n_trials = int(a.trials or blk.get("n_trials", 1000))
    seed = int(blk.get("seed", 12345))
    groups = blk.get("groups", list(TYPE_GROUPS))
    bins_cfg = {**DEFAULT_BINS, **(blk.get("binning") or {})}
    bkg = int(blk["background_run"])
    data = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_data"))
    tasks = []
    for point in blk["mc_configs"]:
        mc = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{point}"))
        d = assign_labels(data, mc, a.partial)
        pos = mc.drop_duplicates("label").set_index("label")
        for gi, group in enumerate(groups):
            inputs = position_inputs(d, mc, bkg, "q_" + group, require_hit=(group != "total"))
            bins = np.arange(*[float(v) for v in bins_cfg[group]])
            rows = [("all", sorted(inputs))]
            rows += [(f"y{y:+d}", sorted(l for l in inputs if round(pos.sourceY[l]) == y)) for y in DEPTHS]
            for ri, (row, labels) in enumerate(rows):
                if labels:
                    tasks.append((point, row, group, inputs, labels, bins, n_trials, seed + 1000 * gi + ri))
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            res = list(ex.map(_row, tasks))
    else:
        res = [_row(t) for t in tasks]
    df = pd.DataFrame(res)
    out = ctx.csv_path(f"{ctx.run_name}__chi2_table{('_' + a.tag) if a.tag else ''}")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df[df.row == "all"].pivot(index="group", columns="point", values="chi2_dof").round(2).to_string())
    print(f"[tune ambe] wrote {out}")
