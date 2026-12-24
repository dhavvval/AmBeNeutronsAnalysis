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
from .chi2 import (CHANNEL_OFFSET, TYPE_GROUPS, build_group_lookup, generate_merged_bins, generate_quantile_bins,
                   load_pmt_types)

BRANCHES = ["eventNumber", "clusterTime", "clusterPE", "clusterChargeBalance",
            "Cluster_HitChankey", "Cluster_HitPE"]
HIT_BRANCHES = ["Cluster_HitT", "hitT", "hitPE", "hitChankey"]
HIT_BRANCHES_MC = ["hitIsDarknoise", "hitTruePE"]
DEPTHS = [100, 50, 0, -50, -100]
N_POSITIONS = 25
DEFAULT_BINS = {"total": (0, 150, 1.0), "hamamatsu": (0, 60, 0.5), "watchboy": (0, 60, 0.5),
                "watchman": (0, 30, 0.5), "lux": (0, 40, 0.5), "etel": (0, 40, 0.5), "lux_etel": (0, 60, 0.5)}
# Doran thesis binning (MC-tuning-recreation/prd_table/chi2_table.py); WM, LUX, ETEL alone have no thesis figure -> LUX+ETEL range
STEVEN_BINS = {"total": (5, 70, 1.0), "hamamatsu": (0, 30, 0.5), "watchboy": (0, 25, 0.5), "watchman": (0, 25, 0.5),
               "lux": (0, 25, 0.5), "etel": (0, 25, 0.5), "lux_etel": (0, 25, 0.5)}
STEVEN_HITS_BINS = {"total": (6, 36, 2.0)}


def charge_bins(group, bins_cfg, preset=None, qmax=None, scale=None):
    """Fixed charge edges of a group: config/default, or Doran's (preset 'steven'); qmax drops edges above it;
    scale multiplies the bin width over the same first/last edge."""
    lo, hi, w = [float(v) for v in (STEVEN_BINS if preset == "steven" else bins_cfg)[group]]
    b = np.arange(lo, hi, w)
    if scale:
        b = np.arange(b[0], b[-1] + 1e-9, w * scale)
    return b[b <= qmax + 1e-9] if qmax is not None else b


def range_bins(bins, vals, qrange):
    """Restrict fixed edges to the data quantile range qrange=(lo, hi), snapped outwards to the edges."""
    v = np.asarray(vals, dtype=float)
    v = v[(v >= bins[0]) & (v < bins[-1])]
    lo, hi = np.quantile(v, qrange)
    i0 = max(int(np.searchsorted(bins, lo, side="right")) - 1, 0)
    i1 = min(int(np.searchsorted(bins, hi, side="left")), len(bins) - 1)
    return bins[i0:i1 + 1]


def add_binning_args(p):
    p.add_argument("--bins-preset", choices=["steven"], help="Doran's thesis binning (STEVEN_BINS); use with --tag/--name")
    p.add_argument("--qmax", type=float, help="drop charge bins above QMAX p.e. (e.g. 60); use with --tag/--name")
    p.add_argument("--data-range", nargs=2, type=float, metavar=("QLO", "QHI"),
                   help="chi2 only inside the data quantiles QLO-QHI of each row (e.g. 0.05 0.95), snapped to bin edges")
    p.add_argument("--bin-scale", type=float, help="multiply every charge bin width by S (e.g. 0.5, 2, 4); use with --tag/--name")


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


def hit_table(arrays, window: tuple, half_ns: float, mc: bool = False, entries=None) -> pd.DataFrame:
    """One row per (cluster in window, event hit with |hitT - clusterTime| <= half_ns), plus the cluster's own
    ClusterFinder hits farther out; in_cluster marks the cluster's hits (matched on chankey and T).
    entries: local entry numbers to keep (others are skipped before the pairing)."""
    import awkward as ak
    ct = arrays["clusterTime"]
    keep = (ct >= window[0]) & (ct <= window[1])
    if entries is not None:
        ev_ok = np.zeros(len(ct), dtype=bool)
        ev_ok[np.asarray(entries, dtype=np.int64)] = True
        keep = keep & ev_ok
    ncl = ak.to_numpy(ak.num(ct[keep]))
    ev_of_cl = np.repeat(np.arange(len(ncl)), ncl)
    ctf = ak.to_numpy(ak.flatten(ct[keep])).astype(np.float64)
    nh = ak.to_numpy(ak.num(arrays["hitT"]))
    ht = ak.to_numpy(ak.flatten(arrays["hitT"])).astype(np.float64)
    ev_of_h = np.repeat(np.arange(len(nh)), nh)
    span = 1e7
    order = np.argsort(ev_of_h * span + ht, kind="stable")
    gv = (ev_of_h * span + ht)[order]
    lo = np.searchsorted(gv, ev_of_cl * span + ctf - half_ns, side="left")
    hi_ = np.searchsorted(gv, ev_of_cl * span + ctf + half_ns, side="right")
    cnt = hi_ - lo
    cl = np.repeat(np.arange(len(ctf)), cnt)
    hi = order[np.repeat(lo, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))]
    ch = ak.to_numpy(ak.flatten(arrays["hitChankey"])).astype(np.int16)
    pe_h = ak.to_numpy(ak.flatten(arrays["hitPE"])).astype(np.float32)
    cht = arrays["Cluster_HitT"][keep]
    nmem = ak.to_numpy(ak.flatten(ak.num(cht, axis=2)))
    mt = ak.to_numpy(ak.flatten(cht, axis=None)).astype(np.float64)
    mem = pd.DataFrame({"cl": np.repeat(np.arange(len(ctf)), nmem),
                        "chankey": ak.to_numpy(ak.flatten(arrays["Cluster_HitChankey"][keep], axis=None)).astype(np.int16),
                        "tk": np.round(mt, 3),
                        "pe": ak.to_numpy(ak.flatten(arrays["Cluster_HitPE"][keep], axis=None)).astype(np.float32)}
                       ).drop_duplicates(["cl", "chankey", "tk"])
    out = pd.DataFrame({"cl": cl, "chankey": ch[hi], "tk": np.round(ht[hi], 3), "dt": (ht[hi] - ctf[cl]).astype(np.float32),
                        "pe": pe_h[hi]})
    if mc:
        out["dark"] = ak.to_numpy(ak.flatten(arrays["hitIsDarknoise"]))[hi].astype(bool)
        out["true_pe"] = ak.to_numpy(ak.flatten(arrays["hitTruePE"]))[hi].astype(np.float32)
    out = out.merge(mem[["cl", "chankey", "tk"]].assign(in_cluster=True), on=["cl", "chankey", "tk"], how="left")
    out["in_cluster"] = out.in_cluster.notna()
    mem["dt"] = (mem.tk.to_numpy() - ctf[mem.cl.to_numpy()]).astype(np.float32)
    near = np.abs(mem.dt.to_numpy(float)) <= half_ns - 1e-3
    if int(out.in_cluster.sum()) < int(near.sum()):
        raise SystemExit(f"[tune ambe] hits: {int(near.sum()) - int(out.in_cluster.sum())} cluster hits not found in hitT")
    far = mem[~mem.set_index(["cl", "chankey", "tk"]).index.isin(out[out.in_cluster].set_index(["cl", "chankey", "tk"]).index)]
    if len(far):
        far = far.assign(in_cluster=True)
        if mc:
            far = far.assign(dark=False, true_pe=np.float32(np.nan))
        out = pd.concat([out, far[out.columns]], ignore_index=True)
    out.insert(0, "entry", ev_of_cl[out.cl.to_numpy()].astype(np.int64))
    out.insert(2, "clusterTime", ctf[out.cl.to_numpy()])
    return out.drop(columns="tk")


def _read(path, wanted_entries=None, step=20000, branches=None):
    import uproot
    parts = []
    with uproot.open(path) as f:
        t = f["Event"]
        for start in range(0, t.num_entries, step):
            stop = min(start + step, t.num_entries)
            if wanted_entries is not None and not np.any((wanted_entries >= start) & (wanted_entries < stop)):
                continue
            parts.append((start, t.arrays(branches or BRANCHES, entry_start=start, entry_stop=stop)))
    return parts


# ------------------------------------------------------------------------------------------------ data
def factors(blk: dict) -> pd.DataFrame:
    p = Path(blk["factors_csv"])
    got = _md5(p)
    if got != blk["factors_md5"]:
        raise SystemExit(f"[tune ambe] {p} md5 {got} is not the frozen {blk['factors_md5']}")
    return pd.read_csv(p)


def extract_data(blk: dict, lookup: dict, window: tuple, hits_half_ns: Optional[float] = None):
    dctx = load_context(blk["data_config"])
    fac = factors(blk)
    bkg = int(blk["background_run"])
    ei = pd.read_parquet(dctx.parquet_path(f"{dctx.run_name}__eventindex_{blk.get('gate', 'ic')}_{blk['data_method']}"),
                         columns=["run", "trigger", "is_cosmic", "n_accepted_clusters"])
    ei = ei[~ei.is_cosmic & ei.run.isin(list(fac.run) + [bkg])]
    files = {int(Path(p).stem.split("_")[-1]): p for p in dctx.inputs["root_files"]}
    out, hout = [], []
    br = BRANCHES + HIT_BRANCHES if hits_half_ns else None
    for run, trig in ei.groupby("run"):
        rt = pd.read_parquet(dctx.parquet_path(f"{dctx.run_name}__random_triggers_{run}"),
                             columns=["trigger", "event_tank_time"])
        e2t = entry_to_trigger(files[run], rt)
        want_t = set(trig.trigger)
        want = np.sort(np.flatnonzero(np.isin(e2t, list(want_t))))
        rows = []
        for start, arr in _read(files[run], want, branches=br):
            c = cluster_table(arr, lookup, window)
            c["entry"] += start
            c = c[c.entry.isin(want)]
            rows.append(c.assign(entry=e2t[c.entry.to_numpy()]))
            if hits_half_ns:
                h = hit_table(arr, window, hits_half_ns, entries=want[(want >= start) & (want < start + len(arr))] - start)
                h["entry"] += start
                h = h[h.entry.isin(want)]
                hout.append(h.assign(entry=e2t[h.entry.to_numpy()], run=np.int32(run)).drop(columns="cl"))
        c = pd.concat(rows, ignore_index=True).rename(columns={"entry": "trigger"})
        n_tree = c.groupby("trigger").size().reindex(trig.trigger).fillna(0).astype(int).to_numpy()
        bad = int((n_tree != trig.n_accepted_clusters.to_numpy()).sum())
        if bad:
            raise SystemExit(f"[tune ambe] run {run}: {bad} triggers whose cluster count differs from the event index")
        c.insert(0, "run", run)
        out.append(c)
        print(f"  data run {run}: {len(trig)} veto-passing gated triggers, {len(c)} clusters", flush=True)
    d = pd.concat(out, ignore_index=True)
    d = d.merge(fac[["run", "port", "x", "y", "z", "F_rsb_g"]], on="run", how="left")
    if not hits_half_ns:
        return d
    return d, pd.concat(hout, ignore_index=True).rename(columns={"entry": "trigger"})


# -------------------------------------------------------------------------------------------------- MC
def extract_mc(mc_config: str, method: str, lookup: dict, window: tuple, max_files: Optional[int] = None,
               hits_half_ns: Optional[float] = None):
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
    out, hout = [], []
    br = BRANCHES + HIT_BRANCHES + HIT_BRANCHES_MC if hits_half_ns else None
    for i, p in enumerate(paths):
        name = Path(p).name
        good = ok[ok._source_file == name]
        parts = _read(p, branches=br)
        rows = [cluster_table(arr, lookup, window) for _, arr in parts]
        c = pd.concat(rows, ignore_index=True).drop(columns="entry")
        c = c.merge(good[["eventNumber", "label", "sourceX", "sourceY", "sourceZ"]], on="eventNumber", how="inner")
        c.insert(0, "_source_file", name)
        out.append(c)
        if hits_half_ns:
            for start, arr in parts:
                h = hit_table(arr, window, hits_half_ns, mc=True)
                evn = np.asarray(arr["eventNumber"]).astype(np.int64)
                h = h.assign(eventNumber=evn[h.entry.to_numpy()]).drop(columns=["entry", "cl"])
                hout.append(h[h.eventNumber.isin(set(good.eventNumber))].assign(_source_file=name))
        if i % 50 == 0:
            print(f"  mc {i + 1}/{len(paths)} {name}: {len(c)} clusters", flush=True)
    m = pd.concat(out, ignore_index=True)
    if not hits_half_ns:
        return m
    h = pd.concat(hout, ignore_index=True)
    h["_source_file"] = h["_source_file"].astype("category")
    return m, h


TRUTH_CLASSES = ("gd", "h", "capture_other", "overlay", "darknoise", "other", "unmatched")


def mc_truth_labels(mc_config: str, clusters: pd.DataFrame, tol_ns: float = 5.0) -> pd.DataFrame:
    """Truth class per tune cluster (row-aligned): nearest capture_truth cluster (method clusterfinder) of the same
    event within tol_ns; classes as mc-tuning/phaseD/truth/composition.py, with H split from other media."""
    mctx = load_context(mc_config)
    c = pd.read_parquet(mctx.parquet_path(f"{mctx.run_name}__capture_truth_clusters"),
                        columns=["_source_file", "eventNumber", "method", "t_med", "n_hits", "n_overlay",
                                 "comp_darknoise", "is_truth_neutron", "cap_medium"])
    c = c[c.method == "clusterfinder"].copy()
    med, tn = c.cap_medium.astype(str), c.is_truth_neutron == 1
    c["truth"] = np.select([tn & (med == "Gd"), tn & (med == "H"), tn, c.n_overlay / c.n_hits > 0.5,
                            c.comp_darknoise / c.n_hits > 0.5],
                           ["gd", "h", "capture_other", "overlay", "darknoise"], "other")
    c["_source_file"] = c["_source_file"].astype(str)
    a = clusters[["_source_file", "eventNumber", "clusterTime"]].copy()
    a["_source_file"] = a["_source_file"].astype(str)
    a["row"] = np.arange(len(a))
    j = pd.merge_asof(a.sort_values("clusterTime"), c[["_source_file", "eventNumber", "t_med", "truth"]].sort_values("t_med"),
                      left_on="clusterTime", right_on="t_med", by=["_source_file", "eventNumber"],
                      direction="nearest", tolerance=tol_ns).sort_values("row")
    j["truth"] = j.truth.fillna("unmatched")
    j["dt_truth"] = (j.clusterTime - j.t_med).astype(np.float32)
    return j.drop(columns=["row", "t_med"]).reset_index(drop=True)


def _same_clusters(new: pd.DataFrame, path: Path, what: str):
    if not path.exists():
        print(f"  [check] {path.name} absent: cluster table not compared", flush=True)
        return
    old = pd.read_parquet(path, columns=["clusterTime", "q_total", "n_total"])
    ok = len(old) == len(new) and np.allclose(old.q_total, new.q_total) and np.array_equal(old.n_total, new.n_total)
    if not ok:
        raise SystemExit(f"[tune ambe] {what}: re-extracted clusters differ from {path.name}")
    print(f"  [check] {what}: {len(new)} clusters identical to {path.name}", flush=True)


def cli_extract(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune ambeextract")
    p.add_argument("--parts", default="data,mc")
    p.add_argument("--points", nargs="+", help="scan points to extract (default: all in tune_ambe.mc_configs)")
    p.add_argument("--max-files", type=int, help="MC: first N files per point (pilot)")
    p.add_argument("--hits", type=float, metavar="HALF_NS",
                   help="write per-hit tables __tune_hits_{data,mc_<point>} (event hits within +-HALF_NS of each "
                        "cluster, in_cluster flag) instead of the cluster tables; clusters must equal the existing ones")
    p.add_argument("--truth", action="store_true",
                   help="MC only: write __tune_truth_mc_<point> (capture-truth class per tune cluster) from the "
                        "existing cluster table and the point's capture_truth_clusters; no ROOT reading")
    a = p.parse_args(list(argv or []))
    blk = _blk(ctx)
    lookup = _lookup(blk)
    window = tuple(float(v) for v in blk["window_ns"])
    ctx.parquet_dir.mkdir(parents=True, exist_ok=True)
    if a.truth:
        for point, cfg in blk["mc_configs"].items():
            if a.points and point not in a.points:
                continue
            m = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{point}"),
                                columns=["_source_file", "eventNumber", "clusterTime"])
            t = mc_truth_labels(cfg, m)
            t.to_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_truth_mc_{point}"))
            print(f"  {point}: {len(t)} clusters, " +
                  ", ".join(f"{k} {v:.4f}" for k, v in t.truth.value_counts(normalize=True).items()), flush=True)
        return
    if "data" in a.parts.split(","):
        print("=== data ===", flush=True)
        if a.hits:
            d, h = extract_data(blk, lookup, window, a.hits)
            _same_clusters(d, ctx.parquet_path(f"{ctx.run_name}__tune_clusters_data"), "data")
            h.to_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_hits_data"))
            print(f"  wrote {len(h)} data hit rows", flush=True)
        else:
            d = extract_data(blk, lookup, window)
            d.to_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_data"))
            print(f"  wrote {len(d)} data clusters", flush=True)
    if "mc" in a.parts.split(","):
        for point, cfg in blk["mc_configs"].items():
            if a.points and point not in a.points:
                continue
            print(f"=== MC {point} ===", flush=True)
            if a.hits:
                m, h = extract_mc(cfg, blk.get("mc_method", "clusterfinder"), lookup, window, a.max_files, a.hits)
                if not a.max_files:
                    _same_clusters(m, ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{point}"), f"MC {point}")
                h.to_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_hits_mc_{point}"))
                print(f"  wrote {len(h)} MC hit rows", flush=True)
                continue
            m = extract_mc(cfg, blk.get("mc_method", "clusterfinder"), lookup, window, a.max_files)
            m.to_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{point}"))
            print(f"  wrote {len(m)} MC clusters", flush=True)


# ------------------------------------------------------------------------------------------------ chi2
def parse_treat_as(items) -> dict:
    """['6187:-50'] -> {6187: -50.0}: use this y (cm) for the run's MC position."""
    return {int(s.split(":")[0]): float(s.split(":")[1]) for s in (items or [])}


def assign_labels(data: pd.DataFrame, mc: pd.DataFrame, partial: bool = False, treat_as: Optional[dict] = None) -> pd.DataFrame:
    """MC label of each data run: same x and z, nearest y (must agree within 1 cm)."""
    pos = mc.drop_duplicates("label")[["label", "sourceX", "sourceY", "sourceZ"]]
    treat_as = treat_as or {}
    lab = {}
    for r in data.drop_duplicates("run").itertuples():
        if pd.isna(r.x):
            continue
        y = treat_as.get(r.run, r.y)
        if r.run in treat_as:
            print(f"[tune ambe] run {r.run}: y {r.y:g} treated as {y:g} cm (--treat-as)")
        q = pos[(np.abs(pos.sourceX - r.x) < 1) & (np.abs(pos.sourceZ - r.z) < 1)]
        i = int(np.argmin(np.abs(q.sourceY.to_numpy() - y))) if len(q) else -1
        if i < 0 or abs(q.sourceY.iloc[i] - y) > 1:
            if partial:
                print(f"[tune ambe] run {r.run}: no MC position, dropped (--partial)")
                continue
            raise SystemExit(f"[tune ambe] run {r.run}: no MC position at x={r.x:g} y={r.y:g} z={r.z:g}")
        lab[r.run] = q.label.iloc[i]
    return data.assign(label=data.run.map(lab))


def position_inputs(data: pd.DataFrame, mc: pd.DataFrame, bkg_run: int, field: str, require_hit: bool,
                    mc_keep: Optional[str] = None) -> dict:
    """{label: (data values, MC values, false-start values, false-start weights[, MC keep probability])} for one
    charge field; mc_keep = MC column with the per-cluster keep probability of the thinning reweight."""
    fs = data[data.run == bkg_run]
    src = data[(data.run != bkg_run) & data.label.notna()]
    if require_hit:
        n = "n_" + field[2:]
        src, fs, mc = src[src[n] > 0], fs[fs[n] > 0], mc[mc[n] > 0]
    fsv = fs[field].to_numpy()
    out = {}
    for label, d in src.groupby("label"):
        ml = mc[mc.label == label]
        F = float(d.drop_duplicates("run").F_rsb_g.sum())
        out[label] = (d[field].to_numpy(), ml[field].to_numpy(), fsv, F)
        if mc_keep:
            out[label] += (ml[mc_keep].to_numpy(float),)
    return out


def chi2_subtracted(d_vals, m_vals, fs_hist_fn, bins, min_counts=10, detail=False, sys_frac=0.0):
    cd, _ = np.histogram(d_vals, bins=bins)
    cm, _ = np.histogram(m_vals, bins=bins)
    fb = generate_merged_bins(bins, cd, cm, min_counts)
    cd, _ = np.histogram(d_vals, bins=fb)
    cm, _ = np.histogram(m_vals, bins=fb)
    fs, fs_var = fs_hist_fn(fb)
    d = cd - fs
    var = cd + cm + fs_var + (sys_frac * cm) ** 2
    ok = var > 0
    chi2, ndf = float(np.sum((d[ok] - cm[ok]) ** 2 / var[ok])), int(ok.sum()) - 1
    if not detail:
        return chi2, ndf
    contrib = np.zeros(len(var))
    contrib[ok] = (d[ok] - cm[ok]) ** 2 / var[ok]
    return chi2, ndf, np.asarray(fb, dtype=float), contrib


def band_sums(fb, contrib, band_edges):
    """chi2 of the merged bins summed per band; a bin belongs to the band holding its centre."""
    centres = 0.5 * (fb[:-1] + fb[1:])
    idx = np.clip(np.searchsorted(band_edges, centres, side="right") - 1, 0, len(band_edges) - 2)
    return np.bincount(idx, weights=contrib, minlength=len(band_edges) - 1)


def fs_histogram(inputs: dict, labels: list, fb, weight, shared: bool = False):
    """False-start histogram and variance on edges fb, summed over positions with weight(label).
    shared=True: positions that reuse one false-start array (same object, e.g. 6264 for all) get their weights summed
    before squaring, Var = (sum w)^2 c; shared=False keeps the historical sum w^2 c."""
    h, v = np.zeros(len(fb) - 1), np.zeros(len(fb) - 1)
    groups = {}
    for l in labels:
        arr = inputs[l][2]
        key = id(arr) if shared else l
        groups.setdefault(key, [arr, 0.0, 0.0])
        w = weight(l)
        groups[key][1] += w
        groups[key][2] += w * w
    for arr, w, w2 in groups.values():
        c, _ = np.histogram(arr, bins=fb)
        h += w * c
        v += (w * w if shared else w2) * c
    return h, v


F_NEEDED_MAX = 4.0


def shape_metrics(dv, mv, fs_hist_fn, bins, min_counts, fine=0.05):
    """Binning-free comparison of one trial: KS distance and earth-mover distance (p.e.) of the false-start-subtracted
    data vs MC CDFs on a fine grid; mean MC - data (p.e.); f_needed = per-bin fractional MC error that brings
    chi2/dof to 1 on the merged bins (0 if already <= 1)."""
    fe = np.arange(bins[0], bins[-1] + 1e-9, fine)
    cd, _ = np.histogram(dv, bins=fe)
    cm, _ = np.histogram(mv, bins=fe)
    d = np.clip(cd - fs_hist_fn(fe)[0], 0, None)
    Fd, Fm = np.cumsum(d) / d.sum(), np.cumsum(cm) / cm.sum()
    x = 0.5 * (fe[:-1] + fe[1:])
    out = dict(ks_d=float(np.abs(Fd - Fm).max()), emd_pe=float(np.abs(Fd - Fm).sum() * fine),
               mean_mc_minus_data_pe=float((x * cm).sum() / cm.sum() - (x * d).sum() / d.sum()))
    c0, n = chi2_subtracted(dv, mv, fs_hist_fn, bins, min_counts)
    if c0 <= n:
        out["f_needed"] = 0.0
        return out
    lo, hi = 0.0, F_NEEDED_MAX
    out["f_needed_at_max"] = chi2_subtracted(dv, mv, fs_hist_fn, bins, min_counts, sys_frac=hi)[0] > n
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if chi2_subtracted(dv, mv, fs_hist_fn, bins, min_counts, sys_frac=mid)[0] > n else (lo, mid)
    out["f_needed"] = hi
    return out


def trials(inputs: dict, labels: list, bins, n_trials: int, seed: int, min_counts=10, k_total=None,
           band_edges=None, sys_frac=0.0, metrics_out=None, shared_fs=False):
    """k_total: fixed draw size per side over all positions (k = k_total // positions, capped by the
    smallest sample). band_edges: also return the per-trial chi2 summed per band (n_trials x bands).
    A 5th input element (MC keep probability) thins the MC pool per trial before the draw (reweight)."""
    rng = np.random.default_rng(seed)
    labels = [l for l in labels if l in inputs and len(inputs[l][0]) and len(inputs[l][1])]
    thin = all(len(inputs[l]) > 4 for l in labels)
    k = min(min(len(inputs[l][0]), len(inputs[l][1])) for l in labels)
    if thin:
        k = min(k, min(int(min(0.95 * p.sum(), p.sum() - 5 * np.sqrt((p * (1 - p)).sum())))
                       for p in (inputs[l][4] for l in labels)))
    if k_total:
        k = min(k, int(k_total) // len(labels))

    def mc_pool(l):
        if not thin:
            return inputs[l][1]
        return inputs[l][1][rng.random(len(inputs[l][1])) < inputs[l][4]]
    scale = {l: k / len(inputs[l][0]) for l in labels}

    def fs_hist(fb):
        return fs_histogram(inputs, labels, fb, lambda l: scale[l] * inputs[l][3], shared_fs)

    chi2s, dofs, bands = [], [], []
    for _ in range(n_trials):
        dv = np.concatenate([rng.choice(inputs[l][0], k, replace=False) for l in labels])
        mv = np.concatenate([rng.choice(mc_pool(l), k, replace=False) for l in labels])
        if band_edges is None:
            c, n = chi2_subtracted(dv, mv, fs_hist, bins, min_counts, sys_frac=sys_frac)
        else:
            c, n, fb, contrib = chi2_subtracted(dv, mv, fs_hist, bins, min_counts, detail=True, sys_frac=sys_frac)
            bands.append(band_sums(fb, contrib, band_edges))
        if metrics_out is not None and len(metrics_out) < METRICS_TRIALS:
            metrics_out.append(shape_metrics(dv, mv, fs_hist, bins, min_counts))
        chi2s.append(c)
        dofs.append(n)
    n_fs = sum(scale[l] * inputs[l][3] * len(inputs[l][2]) for l in labels)
    if band_edges is None:
        return chi2s, dofs, k * len(labels), n_fs
    return chi2s, dofs, k * len(labels), n_fs, np.array(bands)


BAND_QUANTILES = (0.0, 0.10, 0.50, 0.90, 0.99, 1.0)
METRICS_TRIALS = 20


def _row(task):
    """task = (point, row, group, inputs, labels, bins, n_trials, seed[, R[, opts]]); R None = unscaled.
    opts (ambechi2 only): min_counts, k_total, decompose (band chi2 at data quantiles BAND_QUANTILES)."""
    point, row, group, inputs, labels, bins, n_trials, seed = task[:8]
    R = task[8] if len(task) > 8 else None
    opts = task[9] if len(task) > 9 else {}
    band_edges = None
    if opts.get("decompose"):
        vals = np.concatenate([inputs[l][0] for l in labels if l in inputs])
        vals = vals[(vals >= bins[0]) & (vals < bins[-1])]
        band_edges = np.quantile(vals, BAND_QUANTILES)
        band_edges[0], band_edges[-1] = bins[0], bins[-1]
    met = [] if opts.get("shape_metrics") else None
    res = trials(inputs, labels, bins, n_trials, seed, opts.get("min_counts", 10), opts.get("k_total"), band_edges,
                 opts.get("sys_frac", 0.0), met, opts.get("fs_shared_variance", False))
    c, d, n, nfs = res[:4]
    lo, hi = np.percentile(c, [16, 84])
    dof = int(np.median(d))
    out = dict(point=point, row=row, group=group, chi2=float(np.median(c)), dof=dof,
               chi2_dof=float(np.median(c)) / dof if dof > 0 else np.nan,
               chi2_dof_16=lo / dof if dof > 0 else np.nan, chi2_dof_84=hi / dof if dof > 0 else np.nan,
               n_per_side=n, n_false_start_subtracted=nfs, n_positions=len(labels))
    if R is not None:
        out["mc_scale"] = R
    if opts.get("sys_frac") or met:
        out["n_bins_fixed"] = len(bins) - 1
    if opts.get("sys_frac"):
        out["sys_frac"] = opts["sys_frac"]
    if met:
        n_cap = sum(bool(m.pop("f_needed_at_max", False)) for m in met)
        if n_cap:
            print(f"[tune ambe] {point} {row} {group}: f_needed hit its search ceiling {F_NEEDED_MAX:g} in {n_cap}/"
                  f"{len(met)} trials; there it is a lower bound, not a solution")
        for key in met[0]:
            out[key] = float(np.median([m[key] for m in met]))
        out["ks_d_crit95"] = 1.358 * np.sqrt(2.0 / n)
    if band_edges is not None:
        q = [f"{int(round(100 * v)):02d}" for v in BAND_QUANTILES]
        for b in range(len(band_edges) - 1):
            key = f"q{q[b]}_{q[b + 1]}"
            out[f"band_{key}_pe_lo"] = float(band_edges[b])
            out[f"band_{key}_pe_hi"] = float(band_edges[b + 1])
            out[f"band_{key}_chi2"] = float(np.median(res[4][:, b]))
            out[f"band_{key}_frac"] = float(np.median(res[4][:, b] / np.maximum(np.asarray(c), 1e-12)))
    return out


def _variant_path(ctx, part, variant):
    base = ctx.parquet_path(f"{ctx.run_name}__tune_clusters_{part}")
    if variant:
        v = ctx.parquet_path(f"{ctx.run_name}__tune_clusters_{part}_{variant}")
        print(f"[tune ambe] {part}: {'variant ' + variant if v.exists() else 'base (no variant file)'}")
        return v if v.exists() else base
    return base


def _write_means(ctx, blk, data, groups, bkg, partial, treat_as, suffix, cut=None, variant=None):
    """Per point and group: clusters with >= 1 hit on the group; hits per cluster, charge per hit (sum q / sum n),
    charge per cluster; data = source runs with an MC position (false starts not subtracted, < 1e-3 of the clusters)."""
    rows = []
    for point in blk["mc_configs"]:
        mc = apply_cut(pd.read_parquet(_variant_path(ctx, f"mc_{point}", variant)), cut)
        d = assign_labels(data, mc, partial, treat_as)
        d = d[(d.run != bkg) & d.label.notna()]
        for g in groups:
            r = dict(point=point, group=g)
            for side, x in (("data", d), ("mc", mc)):
                s = x[x["n_" + g] > 0]
                r[f"{side}_clusters"] = len(s)
                r[f"{side}_hits_per_cluster"] = s["n_" + g].mean()
                r[f"{side}_charge_per_hit"] = s["q_" + g].sum() / s["n_" + g].sum()
                r[f"{side}_charge_per_cluster"] = s["q_" + g].mean()
            for k in ("hits_per_cluster", "charge_per_hit", "charge_per_cluster"):
                r[f"data_over_mc_{k}"] = r[f"data_{k}"] / r[f"mc_{k}"]
            rows.append(r)
    df = pd.DataFrame(rows)
    out = ctx.csv_path(f"{ctx.run_name}__means{suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df[["point", "group", "data_over_mc_hits_per_cluster", "data_over_mc_charge_per_hit"]].round(3).to_string())
    print(f"[tune ambe] wrote {out}")


def cli_chi2(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune ambechi2")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--trials", type=int)
    p.add_argument("--tag", default="")
    p.add_argument("--partial", action="store_true", help="drop data runs without an MC position (pilots)")
    p.add_argument("--treat-as", nargs="+", metavar="RUN:Y", help="match RUN to the MC position at y=Y cm")
    p.add_argument("--mc-scale", nargs="+", type=float, metavar="R",
                   help="scalar-R proxy (Steven): scale every MC charge by R and repeat the chi2 per R; "
                        "writes <run>__chi2_mcscale_<tag>.csv with an mc_scale column")
    p.add_argument("--rows", nargs="+", help="only these rows (all, y+100, ...)")
    p.add_argument("--means", action="store_true",
                   help="write <run>__means_<tag>.csv (hits per cluster, charge per hit, charge; data vs each point) "
                        "and skip the chi2")
    p.add_argument("--cut", help="cluster pre-selection (pandas query) on source runs, false starts and MC alike, "
                                 "e.g. 'clusterCB < 0.45'; use with --tag")
    p.add_argument("--k-per-side", type=int, metavar="N",
                   help="fixed draw size per side over all positions (e.g. Doran's 28768); default = smallest sample")
    p.add_argument("--binning-mode", choices=["fixed", "quantile"],
                   help="override tune_ambe.binning_mode: quantile = equal-probability data bins (tune_ambe.quantile_bins, "
                        "default 40) inside the fixed range")
    p.add_argument("--min-counts", type=int, help="override tune_ambe.min_counts (raw counts per merged bin, default 10)")
    p.add_argument("--quantile-bins", type=int, help="override tune_ambe.quantile_bins (with --binning-mode quantile)")
    p.add_argument("--decompose", action="store_true",
                   help="add the median chi2 per charge band (data quantiles 0-10-50-90-99-100 %%) to every row")
    p.add_argument("--variant", help="read __tune_clusters_data_<V> / __tune_clusters_mc_<point>_<V> where they exist "
                                     "(ambehits --spe-variant); use with --tag")
    add_binning_args(p)
    p.add_argument("--sys-frac", type=float, metavar="F",
                   help="add a fractional MC error F per bin in quadrature (var += (F*MC)^2); use with --tag")
    p.add_argument("--shape-metrics", action="store_true",
                   help="add binning-free KS distance, earth-mover distance, mean shift and f_needed (per-bin MC error "
                        "for chi2/dof = 1), medians over the first 20 trials; use with --tag")
    p.add_argument("--points", nargs="+", help="only these MC points (default: all of tune_ambe.mc_configs)")
    p.add_argument("--h-weight", nargs="+", type=float, metavar="W",
                   help="H-capture reweight: per trial keep MC truth-H clusters and thin all others by 1/W "
                        "(H : rest x W; needs __tune_truth_mc_<point>); writes <run>__chi2_hweight_<tag>.csv (h_weight column)")
    a = p.parse_args(list(argv or []))
    blk = _blk(ctx)
    treat_as = parse_treat_as(a.treat_as)
    n_trials = int(a.trials or blk.get("n_trials", 1000))
    seed = int(blk.get("seed", 12345))
    groups = blk.get("groups", list(TYPE_GROUPS))
    bins_cfg = {**DEFAULT_BINS, **(blk.get("binning") or {})}
    bkg = int(blk["background_run"])
    if a.variant and not a.tag:
        raise SystemExit("--variant needs --tag")
    if (a.bins_preset or a.qmax is not None or a.data_range or a.bin_scale or a.sys_frac or a.shape_metrics) and not a.tag:
        raise SystemExit("--bins-preset/--qmax/--data-range/--bin-scale/--sys-frac/--shape-metrics need --tag")
    data = pd.read_parquet(_variant_path(ctx, "data", a.variant))
    suffix = ("_" + a.tag) if a.tag else ""
    if a.cut:
        if not a.tag:
            raise SystemExit("--cut needs --tag (the uncut tables keep their names)")
        n0 = len(data)
        data = apply_cut(data, a.cut)
        print(f"[tune ambe] --cut '{a.cut}': data + false-start clusters {n0} -> {len(data)}")
    opts = {"min_counts": int(a.min_counts or blk.get("min_counts", 10))}
    if a.k_per_side:
        opts["k_total"] = a.k_per_side
    if a.decompose:
        opts["decompose"] = True
    if a.sys_frac:
        opts["sys_frac"] = a.sys_frac
    if a.shape_metrics:
        opts["shape_metrics"] = True
    if blk.get("fs_shared_variance"):
        opts["fs_shared_variance"] = True
    mode = a.binning_mode or blk.get("binning_mode", "fixed")
    if a.means:
        return _write_means(ctx, blk, data, groups, bkg, a.partial, treat_as, suffix, a.cut, a.variant)
    mcs = {}
    for point in a.points or blk["mc_configs"]:
        mc0 = pd.read_parquet(_variant_path(ctx, f"mc_{point}", a.variant))
        if a.h_weight and "truth" in mc0:
            mc0["is_h"] = (mc0.truth == "h").to_numpy()
        elif a.h_weight:
            tr = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_truth_mc_{point}"))
            if len(tr) != len(mc0) or not (np.array_equal(tr.eventNumber, mc0.eventNumber)
                                           and np.allclose(tr.clusterTime, mc0.clusterTime)):
                raise SystemExit(f"[tune ambe] {point}: truth table not row-aligned with tune_clusters")
            mc0["is_h"] = (tr.truth == "h").to_numpy()
        mc0 = apply_cut(mc0, a.cut)
        mcs[point] = (mc0, assign_labels(data, mc0, a.partial, treat_as), mc0.drop_duplicates("label").set_index("label"))

    def run_batch(R, w_h=None):
        tasks = []
        for point, (mc0, d, pos) in mcs.items():
            mc = mc0 if R is None else mc0.assign(**{"q_" + g: mc0["q_" + g] * R for g in groups})
            if w_h is not None:
                mc = mc.assign(keep=np.where(mc.is_h, 1.0, 1.0 / w_h))
            for gi, group in enumerate(groups):
                inputs = position_inputs(d, mc, bkg, "q_" + group, require_hit=(group != "total"),
                                         mc_keep="keep" if w_h is not None else None)
                fixed = charge_bins(group, bins_cfg, a.bins_preset, a.qmax, a.bin_scale)
                rows = [("all", sorted(inputs))]
                rows += [(f"y{y:+d}", sorted(l for l in inputs if round(pos.sourceY[l]) == y)) for y in DEPTHS]
                for ri, (row, labels) in enumerate(rows):
                    if labels and (not a.rows or row in a.rows):
                        bins = fixed
                        if mode == "quantile":
                            vals = np.concatenate([inputs[l][0] for l in labels])
                            bins = generate_quantile_bins(vals, int(a.quantile_bins or blk.get("quantile_bins", 40)),
                                                          fixed[0], fixed[-1])
                        if a.data_range:
                            bins = range_bins(bins, np.concatenate([inputs[l][0] for l in labels]), a.data_range)
                        tasks.append((point, row, group, inputs, labels, bins, n_trials, seed + 1000 * gi + ri, R, opts))
        if a.jobs > 1:
            with ProcessPoolExecutor(a.jobs) as ex:
                return list(ex.map(_row, tasks))
        return [_row(t) for t in tasks]

    if a.h_weight:
        if a.mc_scale:
            raise SystemExit("--h-weight and --mc-scale are separate scans")
        out = ctx.csv_path(f"{ctx.run_name}__chi2_hweight{suffix}")
        out.parent.mkdir(parents=True, exist_ok=True)
        for i, w in enumerate(a.h_weight):
            df = pd.DataFrame(run_batch(None, w)).assign(h_weight=w)
            df.to_csv(out, index=False, mode="w" if i == 0 else "a", header=(i == 0))
            print(f"[tune ambe] h_weight {w:g} done")
        print(f"[tune ambe] wrote {out}")
        return
    if a.mc_scale:
        out = ctx.csv_path(f"{ctx.run_name}__chi2_mcscale{suffix}")
        out.parent.mkdir(parents=True, exist_ok=True)
        for i, R in enumerate(a.mc_scale):
            pd.DataFrame(run_batch(R)).to_csv(out, index=False, mode="w" if i == 0 else "a", header=(i == 0))
            print(f"[tune ambe] mc_scale {R:g} done")
        print(f"[tune ambe] wrote {out}")
        return
    df = pd.DataFrame(run_batch(None))
    out = ctx.csv_path(f"{ctx.run_name}__chi2_table{suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df[df.row == "all"].pivot(index="group", columns="point", values="chi2_dof").round(2).to_string())
    print(f"[tune ambe] wrote {out}")


# ------------------------------------------------------------------------------------------------ plots
GROUP_LABELS = {"total": "all PMTs", "hamamatsu": "Hamamatsu", "watchboy": "Watchboy", "watchman": "Watchman",
                "lux": "LUX", "etel": "ETEL", "lux_etel": "LUX + ETEL"}
GROUP_COLORS = {"total": "k", "hamamatsu": "tab:purple", "watchboy": "dodgerblue", "lux_etel": "tab:red",
                "lux": "tab:pink", "etel": "tab:brown", "watchman": "tab:green"}
STEVEN_RC = {"font.family": "serif", "font.size": 14, "mathtext.fontset": "cm", "legend.fontsize": 12,
             "axes.grid": False, "figure.facecolor": "white",
             "savefig.bbox": "tight", "savefig.dpi": 150}


POINT_LABELS: dict = {}


def point_label(point: str) -> str:
    import re
    if point in POINT_LABELS:
        return POINT_LABELS[point]
    m = re.match(r"qe(\d+)p(\d+)_ce(\d+)(?:p(\d+))?", point)
    if not m:
        return point
    qe = float(f"{m.group(1)}.{m.group(2)}")
    ce = float(f"{m.group(3)}.{m.group(4) or 0}")
    return rf"QE $\times$ {qe:.2f}" + ("" if ce == 1 else rf", $r_{{CE}}$ = {ce:g}")


def point_qe(point: str) -> float:
    import re
    m = re.match(r"qe(\d+)p(\d+)", point)
    return float(f"{m.group(1)}.{m.group(2)}") if m else np.nan


def one_trial(inputs: dict, labels: list, bins, seed: int, min_counts=10, k_pos=None, shared_fs=False):
    """The first trial of `trials` (same seed, same draws): merged bins, raw data, MC, false-start histogram and variance.
    k_pos: cap on the draw per position (= ambechi2 --k-per-side N // positions)."""
    rng = np.random.default_rng(seed)
    labels = [l for l in labels if l in inputs and len(inputs[l][0]) and len(inputs[l][1])]
    k = min(min(len(inputs[l][0]), len(inputs[l][1])) for l in labels)
    if k_pos:
        k = min(k, int(k_pos))
    dv = np.concatenate([rng.choice(inputs[l][0], k, replace=False) for l in labels])
    mv = np.concatenate([rng.choice(inputs[l][1], k, replace=False) for l in labels])
    cd, _ = np.histogram(dv, bins=bins)
    cm, _ = np.histogram(mv, bins=bins)
    fb = np.asarray(generate_merged_bins(bins, cd, cm, min_counts), dtype=float)
    cd, _ = np.histogram(dv, bins=fb)
    cm, _ = np.histogram(mv, bins=fb)
    fs, fs_var = fs_histogram(inputs, labels, fb, lambda l: k / len(inputs[l][0]) * inputs[l][3], shared_fs)
    return fb, cd.astype(float), cm.astype(float), fs, fs_var


def draw_datamc(ax1, ax2, fb, cd, cm, fs, fs_var, bins, color, title, median_txt=None, note=None,
                xlabel="Cluster charge [p.e.]", title_size=16, unit="p.e.", text_xy=(0.52, 0.55), headroom=None):
    """Counts drawn per nominal bin width (bins[1]-bins[0]) so merged bins keep the y unit 'clusters / width unit'."""
    from ..plotting import draw_ref_lines
    net, ed, em = cd - fs, np.sqrt(cd + fs_var), np.sqrt(cm)
    var = cd + cm + fs_var
    ok = var > 0
    chi2, ndf = float(np.sum((net[ok] - cm[ok]) ** 2 / var[ok])), int(ok.sum()) - 1
    base = float(bins[1] - bins[0])
    wr = (fb[1:] - fb[:-1]) / base
    net, ed, cm, em = net / wr, ed / wr, cm / wr, em / wr
    c = 0.5 * (fb[1:] + fb[:-1])
    xw = 0.5 * (fb[1:] - fb[:-1])
    ax1.hist(c, bins=fb, weights=cm, histtype="step", color=color, label="MC", linewidth=2)
    ax1.fill_between(fb, np.append(cm - em, cm[-1] - em[-1]), np.append(cm + em, cm[-1] + em[-1]),
                     step="post", color=color, alpha=0.3)
    ax1.errorbar(c, net, yerr=ed, fmt="o", color="k", label="Data")
    g = (net > 0) & (cm > 0)
    r = cm[g] / net[g]
    ax2.errorbar(c[g], r, xerr=xw[g], yerr=r * np.sqrt((em[g] / cm[g]) ** 2 + (ed[g] / net[g]) ** 2),
                 markersize=1, fmt="o", color=color)
    ax1.set_title(title, fontsize=title_size)
    ax1.set_ylabel(f"clusters / {base:g} {unit}".rstrip(), fontsize=14)
    ax2.set_xlabel(xlabel, fontsize=14)
    ax2.set_ylabel("MC / Data", fontsize=14)
    for ax in (ax1, ax2):
        ax.set_xlim(bins[0], bins[-1])
    ax1.tick_params(labelbottom=False)
    ax2.set_ylim(0, 2)
    draw_ref_lines(ax2)
    if headroom:
        ax1.set_ylim(0, headroom * max(float(np.max(net + ed)), float(np.max(cm + em))))
    x, y = text_xy
    ax1.text(x, y, rf"$\chi^2$/ndf = {round(chi2)} / {ndf}", transform=ax1.transAxes, fontsize=10, color=color)
    ax1.text(x, y - 0.09, f"events = {int(round((net * wr).sum()))}", transform=ax1.transAxes, fontsize=10)
    if median_txt:
        ax1.text(x, y - 0.18, median_txt, transform=ax1.transAxes, fontsize=10, color=color)
    if note:
        ax1.text(x, y - 0.27, note, transform=ax1.transAxes, fontsize=10, va="top")
    ax1.legend(fontsize=12, frameon=False, loc="upper right")
    return chi2, ndf


HITS_BINS = {"total": (4.5, 52.5, 1.0)}
HITS_BINS_TYPE = (0.5, 30.5, 1.0)
QPH_BINS = np.arange(0.0, 4.0, 0.05)
CB_BINS = np.arange(0.0, 1.0 + 1e-9, 0.02)
PORTS = [5, 1, 2, 4, 3]
PORT_COLORS = {5: "tab:orange", 1: "dodgerblue", 2: "tab:green", 4: "tab:purple", 3: "tab:red"}


def apply_cut(df: pd.DataFrame, cut: Optional[str]) -> pd.DataFrame:
    """Cluster pre-selection (pandas query on the tune_clusters columns), applied alike to source runs,
    the false-start run and MC."""
    return df.query(cut).copy() if cut else df


def _port_y(pos: pd.DataFrame, label: str):
    return int(label[4]), int(round(pos.sourceY[label]))


def _view_task(task):
    key, inputs, labels, bins, n, s = task[:6]
    kp = task[6] if len(task) > 6 else None
    sh = bool(task[7]) if len(task) > 7 else False
    c, d, k, _ = trials(inputs, labels, bins, n, s, k_total=kp * len(labels) if kp else None, shared_fs=sh)
    lo, hi = np.percentile(c, [16, 84])
    dof = int(np.median(d))
    ok = dof > 0
    return dict(**key, chi2=float(np.median(c)), dof=dof, chi2_dof=float(np.median(c)) / dof if ok else np.nan,
                chi2_dof_16=lo / dof if ok else np.nan, chi2_dof_84=hi / dof if ok else np.nan, n_per_side=k)


def extra_views(ctx, a, blk, data, points, views, groups, treat_as, n_trials, seed):
    """Steven's notebook views (tuning_MC_Data_agreement.ipynb 3b, 5a, 5b, 5c/6d) plus cluster-time slices.
    Same draws as ambechi2: depth rows reuse its seeds, so their medians equal the chi2 table's y rows."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from ..plotting import save_plot
    all_groups = blk.get("groups", list(TYPE_GROUPS))
    bins_cfg = {**DEFAULT_BINS, **(blk.get("binning") or {})}
    bkg = int(blk["background_run"])
    sub = f"phaseD_{a.name}"
    edges = [float(v) * 1000 for v in a.time_edges_us.split(",")]
    slices = list(zip(edges[:-1], edges[1:]))
    qbins = lambda g: charge_bins(g, bins_cfg, a.bins_preset, a.qmax, a.bin_scale)
    hits_cfg = STEVEN_HITS_BINS if a.bins_preset == "steven" else HITS_BINS
    hbins = lambda g: np.arange(*hits_cfg.get(g, HITS_BINS_TYPE))
    kp = a.k_per_side // N_POSITIONS if a.k_per_side else None
    sh = bool(blk.get("fs_shared_variance"))
    panels, tasks, fractions, posinfo = {}, [], [], {}
    for point in points:
        mc = apply_cut(pd.read_parquet(_variant_path(ctx, f"mc_{point}", a.variant)), a.cut)
        d = assign_labels(data, mc, partial=True, treat_as=treat_as)
        pos = mc.drop_duplicates("label").set_index("label")
        for group in groups:
            gi = all_groups.index(group) if group in all_groups else len(all_groups) + groups.index(group)
            s0 = seed + 1000 * gi
            hit = group != "total"
            qin = position_inputs(d, mc, bkg, "q_" + group, require_hit=hit)
            labels = sorted(qin)
            posinfo.update({l: _port_y(pos, l) for l in labels})
            if "qperhit" in views:
                for t in (d, mc):
                    t["r_" + group] = t["q_" + group] / t["n_" + group].where(t["n_" + group] > 0)
                rin = position_inputs(d, mc, bkg, "r_" + group, require_hit=True)
                panels["qph", point, group] = (one_trial(rin, labels, QPH_BINS, s0, k_pos=kp, shared_fs=sh), QPH_BINS)
                tasks.append((dict(view="qperhit", point=point, group=group, row="all"), rin, labels, QPH_BINS, n_trials, s0, kp, sh))
            if "cb" in views and group == "total":
                cin = position_inputs(d, mc, bkg, "clusterCB", require_hit=False)
                panels["cb", point, group] = (one_trial(cin, labels, CB_BINS, s0, k_pos=kp, shared_fs=sh), CB_BINS)
                tasks.append((dict(view="cb", point=point, group=group, row="all"), cin, labels, CB_BINS, n_trials, s0, kp, sh))
            if "hits" in views:
                hin = position_inputs(d, mc, bkg, "n_" + group, require_hit=hit)
                panels["hits", point, group] = (one_trial(hin, labels, hbins(group), s0, k_pos=kp, shared_fs=sh), hbins(group))
                tasks.append((dict(view="hits", point=point, group=group, row="all"), hin, labels, hbins(group), n_trials, s0, kp, sh))
            if views & {"positions", "posrows", "portchi2"}:
                for li, l in enumerate(labels):
                    port, y = posinfo[l]
                    s = s0 + 100 + li
                    if views & {"positions", "posrows"}:
                        panels["pos", point, group, l] = (one_trial(qin, [l], qbins(group), s, k_pos=kp, shared_fs=sh), qbins(group))
                    tasks.append((dict(view="position", point=point, group=group, row=l, port=port, y=y),
                                  qin, [l], qbins(group), a.pos_trials, s, kp, sh))
            if views & {"depths", "portchi2"}:
                for di, y in enumerate(DEPTHS):
                    ls = [l for l in labels if posinfo[l][1] == y]
                    if not ls:
                        continue
                    s = s0 + di + 1
                    if "depths" in views:
                        panels["depth", point, group, y] = (one_trial(qin, ls, qbins(group), s, k_pos=kp, shared_fs=sh), qbins(group))
                    tasks.append((dict(view="depth", point=point, group=group, row=f"y{y:+d}", y=y),
                                  qin, ls, qbins(group), n_trials, s, kp, sh))
            if "time" in views:
                tot_d = sum(len(v[0]) - v[3] * len(v[2]) for v in qin.values())
                tot_m = sum(len(v[1]) for v in qin.values())
                for si, (lo, hi) in enumerate(slices):
                    dt = d[(d.clusterTime >= lo) & (d.clusterTime < hi)]
                    mt = mc[(mc.clusterTime >= lo) & (mc.clusterTime < hi)]
                    tin = position_inputs(dt, mt, bkg, "q_" + group, require_hit=hit)
                    tl = sorted(tin)
                    row = f"t{lo / 1000:g}-{hi / 1000:g}us"
                    nd = sum(len(v[0]) - v[3] * len(v[2]) for v in tin.values())
                    nm = sum(len(v[1]) for v in tin.values())
                    fractions.append(dict(point=point, group=group, slice=row, data_net=nd, mc=nm,
                                          data_frac=nd / tot_d, mc_frac=nm / tot_m, mc_over_data_frac=(nm / tot_m) / (nd / tot_d)))
                    s = s0 + 50 + si
                    panels["time", point, group, row] = (one_trial(tin, tl, qbins(group), s, k_pos=kp, shared_fs=sh), qbins(group))
                    tasks.append((dict(view="time", point=point, group=group, row=row), tin, tl, qbins(group), a.pos_trials, s, kp, sh))
        del mc
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            res = pd.DataFrame(list(ex.map(_view_task, tasks)))
    else:
        res = pd.DataFrame([_view_task(t) for t in tasks])
    out = ctx.csv_path(f"{ctx.run_name}__{a.name}_views_chi2")
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    if fractions:
        pd.DataFrame(fractions).to_csv(ctx.csv_path(f"{ctx.run_name}__{a.name}_time_fractions"), index=False)
    med = res.set_index(["view", "point", "group", "row"])

    def cell(fig, spec, key, title, mkey, ntr, xlabel="Cluster charge [p.e.]", ts=12, unit="p.e."):
        (fb, cd, cm, fs, fv), bins = panels[key]
        r = med.loc[mkey]
        g = spec.subgridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
        draw_datamc(fig.add_subplot(g[0]), fig.add_subplot(g[1]), fb, cd, cm, fs, fv, bins, "dodgerblue", title,
                    f"median ({ntr}) = {r.chi2:.0f} / {r.dof}", None, xlabel, ts, unit)

    with mpl.rc_context(STEVEN_RC):
        for group in groups:
            gl = GROUP_LABELS.get(group, group)
            if "hits" in views:
                fig = plt.figure(figsize=(6 * len(points), 5))
                gs = fig.add_gridspec(1, len(points), wspace=0.3)
                for j, point in enumerate(points):
                    cell(fig, gs[0, j], ("hits", point, group), f"AmBe hits, {gl}, {point_label(point)}",
                         ("hits", point, group, "all"), n_trials, "Cluster hits", 16, "hits")
                save_plot(fig, ctx, f"{sub}_hits_{group}_allpoints", subdir=sub)
            if "cb" in views and group == "total":
                fig = plt.figure(figsize=(6 * len(points), 5))
                gs = fig.add_gridspec(1, len(points), wspace=0.3)
                for j, point in enumerate(points):
                    cell(fig, gs[0, j], ("cb", point, group), f"AmBe charge balance, {point_label(point)}",
                         ("cb", point, group, "all"), n_trials, "Cluster charge balance", 16, "")
                save_plot(fig, ctx, f"{sub}_cb_{group}_allpoints", subdir=sub)
            if "qperhit" in views:
                fig = plt.figure(figsize=(6 * len(points), 5))
                gs = fig.add_gridspec(1, len(points), wspace=0.3)
                for j, point in enumerate(points):
                    cell(fig, gs[0, j], ("qph", point, group), f"AmBe charge/hit, {gl}, {point_label(point)}",
                         ("qperhit", point, group, "all"), n_trials, "Cluster charge / hits [p.e.]", 16, "p.e./hit")
                save_plot(fig, ctx, f"{sub}_qperhit_{group}_allpoints", subdir=sub)
            for point in points:
                pl = point_label(point)
                if "positions" in views:
                    fig = plt.figure(figsize=(26, 24))
                    gs = fig.add_gridspec(len(PORTS), len(DEPTHS), hspace=0.45, wspace=0.3)
                    for l, (port, y) in posinfo.items():
                        if ("pos", point, group, l) in panels:
                            cell(fig, gs[PORTS.index(port), DEPTHS.index(y)], ("pos", point, group, l),
                                 f"Port {port}, Y = {y:+d} cm", ("position", point, group, l), a.pos_trials)
                    fig.suptitle(f"AmBe, {gl}, {pl}", fontsize=18, y=0.91)
                    save_plot(fig, ctx, f"{sub}_positions_{group}_{point}", subdir=sub)
                if "posrows" in views:
                    for port in PORTS:
                        fig = plt.figure(figsize=(6 * len(DEPTHS), 5))
                        gs = fig.add_gridspec(1, len(DEPTHS), wspace=0.3)
                        for l, (pp, y) in posinfo.items():
                            if pp == port and ("pos", point, group, l) in panels:
                                cell(fig, gs[0, DEPTHS.index(y)], ("pos", point, group, l),
                                     f"{gl}, {pl}, Port {port}, Y = {y:+d} cm", ("position", point, group, l), a.pos_trials, ts=13)
                        save_plot(fig, ctx, f"{sub}_posrow_{group}_{point}_port{port}", subdir=sub)
                if "depths" in views:
                    fig = plt.figure(figsize=(6 * len(DEPTHS), 5))
                    gs = fig.add_gridspec(1, len(DEPTHS), wspace=0.3)
                    for j, y in enumerate(DEPTHS):
                        if ("depth", point, group, y) in panels:
                            cell(fig, gs[0, j], ("depth", point, group, y), f"{gl}, {pl}, Y = {y:+d} cm",
                                 ("depth", point, group, f"y{y:+d}"), n_trials, ts=14)
                    save_plot(fig, ctx, f"{sub}_depths_{group}_{point}", subdir=sub)
            if "portchi2" in views:
                fig, axs = plt.subplots(1, len(points), figsize=(5 * len(points), 3.6), sharey=True)
                for ax, point in zip(np.atleast_1d(axs), points):
                    pr = res[(res.view == "position") & (res.point == point) & (res.group == group)]
                    for port in PORTS:
                        q = pr[pr.port == port].sort_values("y", ascending=False)
                        ax.errorbar(q.y, q.chi2_dof, yerr=[q.chi2_dof - q.chi2_dof_16, q.chi2_dof_84 - q.chi2_dof],
                                    fmt="o-", capsize=3, linewidth=1, color=PORT_COLORS[port], label=f"Port {port}")
                    dr = res[(res.view == "depth") & (res.point == point) & (res.group == group)].sort_values("y", ascending=False)
                    ax.plot(dr.y, dr.chi2_dof, color="k", marker="+", linestyle="dashed", zorder=20, label="Cumulative")
                    ax.set_xlabel("Source Depth [cm]")
                    ax.set_title(f"{gl}, {point_label(point)}", fontsize=14)
                    ax.invert_xaxis()
                np.atleast_1d(axs)[0].set_ylabel(r"$\chi^{2} / dof$")
                np.atleast_1d(axs)[-1].legend(fontsize=10, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
                save_plot(fig, ctx, f"{sub}_portchi2_{group}", subdir=sub)
            if "time" in views:
                fig = plt.figure(figsize=(6 * len(slices), 5 * len(points)))
                gs = fig.add_gridspec(len(points), len(slices), hspace=0.35, wspace=0.3)
                for i, point in enumerate(points):
                    for j, (lo, hi) in enumerate(slices):
                        row = f"t{lo / 1000:g}-{hi / 1000:g}us"
                        cell(fig, gs[i, j], ("time", point, group, row),
                             f"{gl}, {point_label(point)}, {lo / 1000:g}-{hi / 1000:g} $\\mu$s",
                             ("time", point, group, row), a.pos_trials, ts=14)
                save_plot(fig, ctx, f"{sub}_time_{group}", subdir=sub)
            plt.close("all")
    print(res[res.view != "position"].pivot_table(index=["view", "group", "row"], columns="point",
                                                  values="chi2_dof").round(2).to_string())
    print(f"[tune ambe] wrote {out} and plots under {ctx.plots_dir / sub}")


def cli_plot(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    """Steven-notebook-format Data/MC per PMT type for every scan point (single trial = trial 1 of ambechi2) and
    the chi2/dof scan (median and 16-84% of n_trials, same seeds as ambechi2 row 'all')."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from ..plotting import save_plot
    p = argparse.ArgumentParser(prog="ambe tune ambeplot")
    p.add_argument("--treat-as", nargs="+", metavar="RUN:Y", help="match RUN to the MC position at y=Y cm")
    p.add_argument("--runs", nargs="+", type=int, help="only these source runs (e.g. one run on its own)")
    p.add_argument("--note", help="text added to every Data/MC panel")
    p.add_argument("--name", default="pertype", help="plot/csv name prefix")
    p.add_argument("--trials", type=int)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--views", default="pertype",
                   help="comma list: pertype (default), hits, qperhit, cb, positions, posrows (one 1x5 figure per port), "
                        "depths, portchi2, time")
    p.add_argument("--groups", nargs="+", help="PMT groups for the extra views (default: all)")
    p.add_argument("--points", nargs="+", help="only these MC points (default: all of tune_ambe.mc_configs)")
    p.add_argument("--variant", help="read __tune_clusters_mc_<point>_<V> where it exists (e.g. thin_s2); use with --name")
    p.add_argument("--pos-trials", type=int, default=100, help="trials per source position (Steven: 100)")
    p.add_argument("--k-per-side", type=int, metavar="N",
                   help="draw N clusters per side over the 25 positions (N // 25 per position; Doran: 28768), "
                        "same draws as ambechi2 --k-per-side N")
    p.add_argument("--time-edges-us", default="2,10,30,67", help="cluster-time slice edges for the time view")
    p.add_argument("--cut", help="cluster pre-selection as a pandas query on data, false starts and MC alike, "
                                 "e.g. 'n_total >= 6 and clusterCB < 0.45'")
    add_binning_args(p)
    a = p.parse_args(list(argv or []))
    blk = _blk(ctx)
    sh = bool(blk.get("fs_shared_variance"))
    POINT_LABELS.update(blk.get("point_labels") or {})
    treat_as = parse_treat_as(a.treat_as)
    n_trials = int(a.trials or blk.get("n_trials", 1000))
    seed = int(blk.get("seed", 12345))
    groups = blk.get("groups", list(TYPE_GROUPS))
    bins_cfg = {**DEFAULT_BINS, **(blk.get("binning") or {})}
    bkg = int(blk["background_run"])
    data = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_data"))
    if a.runs:
        data = data[data.run.isin(list(a.runs) + [bkg])]
    if a.cut:
        n0 = len(data)
        data = apply_cut(data, a.cut)
        print(f"[tune ambe] --cut '{a.cut}': data + false-start clusters {n0} -> {len(data)}")
    points = list(a.points or blk["mc_configs"])
    views = set(a.views.split(","))
    if views - {"pertype"}:
        extra_views(ctx, a, blk, data, points, views - {"pertype"}, a.groups or groups, treat_as, n_trials, seed)
    if "pertype" not in views:
        return
    panels, tasks = {}, []
    for point in points:
        mc = apply_cut(pd.read_parquet(_variant_path(ctx, f"mc_{point}", a.variant)), a.cut)
        d = assign_labels(data, mc, partial=True, treat_as=treat_as)
        for gi, group in enumerate(groups):
            inputs = position_inputs(d, mc, bkg, "q_" + group, require_hit=(group != "total"))
            bins = charge_bins(group, bins_cfg, a.bins_preset, a.qmax, a.bin_scale)
            labels = sorted(inputs)
            if a.data_range:
                bins = range_bins(bins, np.concatenate([inputs[l][0] for l in labels]), a.data_range)
            s = seed + 1000 * gi
            kp = a.k_per_side // N_POSITIONS if a.k_per_side else None
            panels[point, group] = (one_trial(inputs, labels, bins, s, k_pos=kp, shared_fs=sh), bins)
            tasks.append((point, "all", group, inputs, labels, bins, n_trials, s, None,
                          {**({"k_total": kp * len(labels)} if kp else {}),
                           **({"fs_shared_variance": True} if sh else {})}))
        del mc
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            res = pd.DataFrame(list(ex.map(_row, tasks)))
    else:
        res = pd.DataFrame([_row(t) for t in tasks])
    res["tag"] = a.name
    out = ctx.csv_path(f"{ctx.run_name}__{a.name}_chi2")
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    med = res.set_index(["point", "group"])
    sub = f"phaseD_{a.name}"
    with mpl.rc_context(STEVEN_RC):
        for group in groups:
            fig = plt.figure(figsize=(6 * len(points), 5))
            gs = fig.add_gridspec(2, len(points), height_ratios=[3, 1], hspace=0.05, wspace=0.3)
            for j, point in enumerate(points):
                (fb, cd, cm, fs, fv), bins = panels[point, group]
                r = med.loc[(point, group)]
                mtxt = f"median ({n_trials}) = {r.chi2:.0f} / {r.dof}"
                title = f"AmBe, {GROUP_LABELS.get(group, group)}, {point_label(point)}"
                draw_datamc(fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j]), fb, cd, cm, fs, fv, bins,
                            "dodgerblue", title, mtxt, a.note)
                f1 = plt.figure(figsize=(6, 5))
                g1 = f1.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
                draw_datamc(f1.add_subplot(g1[0]), f1.add_subplot(g1[1]), fb, cd, cm, fs, fv, bins,
                            "dodgerblue", title, mtxt, a.note)
                save_plot(f1, ctx, f"{sub}_{group}_{point}", subdir=sub)
            save_plot(fig, ctx, f"{sub}_{group}_allpoints", subdir=sub)
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.array([point_qe(pt) for pt in points])
        for group in groups:
            r = med.xs(group, level="group").reindex(points)
            y = r.chi2_dof.to_numpy()
            ax.errorbar(x, y, yerr=[y - r.chi2_dof_16.to_numpy(), r.chi2_dof_84.to_numpy() - y], fmt="o-",
                        capsize=3, color=GROUP_COLORS.get(group), label=GROUP_LABELS.get(group, group))
        ax.set_xlabel("QE scale")
        ax.set_ylabel(r"$\chi^{2} / dof$")
        ax.set_xticks(x)
        ax.set_title("AmBe Phase D", fontsize=16)
        ax.legend(fontsize=10, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
        save_plot(fig, ctx, f"{sub}_chi2_scan", subdir=sub)
    print(res.pivot(index="group", columns="point", values="chi2_dof").round(2).to_string())
    print(f"[tune ambe] wrote {out} and plots under {ctx.plots_dir / sub}")
