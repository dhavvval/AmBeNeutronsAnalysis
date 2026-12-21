"""
Resampled shape chi2 of Doran thesis ch.3 / appendix C, ported from
MC-tuning-recreation/prd_table (tuning_common.py, chi2_table.py).

    chi2 = sum (d - m)^2 / (d + m) over bins merged until both hold >= 10,
    ndf = merged bins - 1, median over N trials of equal-count subsamples.

rng mode "shared" consumes one random.Random in prd_table's order, so a run on
the same cache reproduces prd_table/results_seed12345.txt exactly. rng mode
"per_row" seeds every table row separately, so `--jobs` gives the same numbers
as a serial run. Merged bins empty in both samples (d = m = 0) are skipped and
not counted in ndf; Doran's code returned NaN there (never hit in his tables).
"""

from __future__ import annotations

import argparse
import hashlib
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..context import RunContext

CHANNEL_OFFSET = 332
DEFAULT_DEAD_MASK = (416, 343, 358, 359, 408, 366)

TYPE_GROUPS = {
    "total": None,
    "hamamatsu": ("Hamamatsu",),
    "watchboy": ("Watchboy",),
    "lux_etel": ("LUX", "ETEL"),
    "lux": ("LUX",),
    "etel": ("ETEL",),
    "watchman": ("Watchman",),
}

TABLE_GROUPS = ["total", "hamamatsu", "watchboy", "lux_etel"]
DEPTHS = [100, 50, 0, -50, -100]

BINNING = {
    ("ambe_total", "total"):     (5, 70, 1.0),
    ("ambe_total", "hamamatsu"): (0, 30, 0.5),
    ("ambe_total", "watchboy"):  (0, 25, 0.5),
    ("ambe_total", "lux_etel"):  (0, 25, 0.5),
    ("ambe_total", "lux"):       (0, 25, 0.5),
    ("ambe_total", "etel"):      (0, 25, 0.5),
    ("ambe_total", "watchman"):  (0, 25, 0.5),
    ("ambe_depth", "total"):     (5, 71, 2.0),
    ("ambe_depth", "hamamatsu"): (0, 31, 1.0),
    ("ambe_depth", "watchboy"):  (0, 31, 1.0),
    ("ambe_depth", "lux_etel"):  (0, 31, 1.0),
    ("ambe_depth", "lux"):       (0, 21, 1.0),
    ("ambe_depth", "etel"):      (0, 21, 1.0),
    ("ambe_depth", "watchman"):  (0, 21, 1.0),
    ("michel", "total"):         (40, 590, 25.0),
    ("michel", "hamamatsu"):     (20, 240, 10.0),
    ("michel", "watchboy"):      (10, 190, 10.0),
    ("michel", "lux_etel"):      (10, 210, 10.0),
    ("michel", "lux"):           (10, 210, 10.0),
    ("michel", "etel"):          (10, 210, 10.0),
    ("michel", "watchman"):      (10, 210, 10.0),
    ("thru", "total"):           (500, 6500, 100.0),
}


def binning(scheme: str, group: str, overrides: Optional[dict] = None) -> np.ndarray:
    key = f"{scheme}.{group}"
    if key not in (overrides or {}) and (scheme, group) not in BINNING:
        raise ValueError(f"no binning for {key}: set fit_params.binning['{key}'] = [lo, hi, step]")
    lo, hi, step = (overrides or {}).get(key, BINNING.get((scheme, group)))
    return np.arange(lo, hi, float(step))


# --------------------------------------------------------------------------- #
# PMT bookkeeping
# --------------------------------------------------------------------------- #
def load_pmt_types(geometry_csv: str | Path) -> np.ndarray:
    df = pd.read_csv(geometry_csv)
    channels = df["channel_num"].to_numpy()
    assert channels.min() == CHANNEL_OFFSET and np.all(np.diff(channels) == 1), \
        "geometry CSV is no longer a contiguous channel block starting at 332"
    return df["PMT_type"].to_numpy().astype(str)


def build_group_lookup(pmt_types: np.ndarray, dead_mask: Iterable[int] = (),
                       groups: dict = TYPE_GROUPS) -> dict:
    n = len(pmt_types)
    alive = np.ones(n, dtype=bool)
    for ch in dead_mask:
        alive[int(ch) - CHANNEL_OFFSET] = False
    out = {}
    for group, members in groups.items():
        sel = np.ones(n, dtype=bool) if members is None else np.isin(pmt_types, members)
        out[group] = sel & alive
    return out


def build_all_lookups(pmt_types: np.ndarray, dead_mask: Iterable[int]) -> dict:
    return {"masked": build_group_lookup(pmt_types, dead_mask),
            "nomask": build_group_lookup(pmt_types, ())}


def summarise_cluster(hit_ids, hit_pes, lookups) -> dict:
    idx = np.asarray(hit_ids, dtype=np.int64) - CHANNEL_OFFSET
    pe = np.asarray(hit_pes, dtype=np.float64)
    out = {}
    for mask_label, lookup in lookups.items():
        for group, member in lookup.items():
            sel = member[idx]
            out[f"{mask_label}_{group}"] = (float(pe[sel].sum()), int(sel.sum()))
    return out


# --------------------------------------------------------------------------- #
# chi2 machinery
# --------------------------------------------------------------------------- #
def generate_merged_bins(bins, counts_data, counts_mc, min_counts=10):
    assert len(bins) == len(counts_data) + 1, "Bin edge mismatch"
    new_bins = [bins[0]]
    i = 0
    while i < len(counts_data):
        sum_d = counts_data[i]
        sum_mc = counts_mc[i]
        j = i + 1
        while (sum_d < min_counts or sum_mc < min_counts) and j < len(counts_data):
            sum_d += counts_data[j]
            sum_mc += counts_mc[j]
            j += 1
        new_bins.append(bins[j])
        i = j
    return new_bins


def generate_quantile_bins(values, n_bins, lo, hi):
    """Edges at equal-probability quantiles of `values` inside [lo, hi): wide bins where the data are sparse
    (the high-charge tail). Duplicate edges (discrete values) are dropped."""
    v = np.asarray(values, dtype=float)
    v = v[(v >= lo) & (v < hi)]
    edges = np.unique(np.quantile(v, np.linspace(0.0, 1.0, int(n_bins) + 1)))
    edges[0], edges[-1] = lo, hi
    return edges


def chi2_once(data_vals, mc_vals, bins, min_counts=10):
    counts_data, _ = np.histogram(data_vals, bins=bins)
    counts_mc, _ = np.histogram(mc_vals, bins=bins)
    fill_bins = generate_merged_bins(bins, counts_data, counts_mc, min_counts)
    counts_data, _ = np.histogram(data_vals, bins=fill_bins)
    counts_mc, _ = np.histogram(mc_vals, bins=fill_bins)
    var = counts_data.astype(float) + counts_mc.astype(float)
    filled = var > 0
    chi2 = np.sum((counts_data[filled] - counts_mc[filled]) ** 2 / var[filled])
    return chi2, int(filled.sum()) - 1


def trials_ambe_total(data, mc, bins, n_trials, rng, min_counts=10):
    keys = sorted(set(data) & set(mc))
    n_per_pos = min(min(len(data[k]) for k in keys), min(len(mc[k]) for k in keys))
    chi2s, dofs = [], []
    for _ in range(n_trials):
        da, mo = [], []
        for k in keys:
            da.extend(rng.sample(data[k], n_per_pos))
            mo.extend(rng.sample(mc[k], n_per_pos))
        c, n = chi2_once(da, mo, bins, min_counts)
        chi2s.append(c); dofs.append(n)
    return chi2s, dofs, len(keys) * n_per_pos


def trials_ambe_depth(data, mc, depth, bins, n_trials, rng, min_counts=10):
    keys = sorted(k for k in set(data) & set(mc) if k[1] == depth)
    chi2s, dofs = [], []
    n_events = sum(min(len(data[k]), len(mc[k])) for k in keys)
    for _ in range(n_trials):
        da, mo = [], []
        for k in keys:
            nmin = min(len(data[k]), len(mc[k]))
            da.extend(rng.sample(data[k], nmin))
            mo.extend(rng.sample(mc[k], nmin))
        c, n = chi2_once(da, mo, bins, min_counts)
        chi2s.append(c); dofs.append(n)
    return chi2s, dofs, n_events


def trials_pooled(dv, mv, bins, n_trials, rng, min_counts=10):
    dv, mv = list(dv), list(mv)
    n = min(len(dv), len(mv))
    chi2s, dofs = [], []
    for _ in range(n_trials):
        c, d = chi2_once(rng.sample(dv, n), rng.sample(mv, n), bins, min_counts)
        chi2s.append(c); dofs.append(d)
    return chi2s, dofs, n


def summarise(chi2s, dofs):
    dof = int(np.median(dofs))
    lo, hi = np.percentile(chi2s, [16, 84])
    return float(np.median(chi2s)), dof, float(lo), float(hi)


# --------------------------------------------------------------------------- #
# Table driver
# --------------------------------------------------------------------------- #
def ambe_by_position(rec, field, require_hit, scale=1.0, drop_x=()):
    out = defaultdict(list)
    for x, y, z, q, n in zip(rec["x"], rec["y"], rec["z"], rec["q_" + field], rec["n_" + field]):
        if require_hit and n == 0:
            continue
        if int(x) in drop_x:
            continue
        out[(int(x), int(y), int(z))].append(float(q) * scale)
    return out


def _row_seed(seed: int, label: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{label}".encode()).digest()[:8], "little")


def _run_row(task):
    kind, label, group, payload, bins, n_trials, seed, min_counts = task
    rng = random.Random(_row_seed(seed, f"{label}|{group}"))
    if kind == "ambe_total":
        c, d, n = trials_ambe_total(*payload, bins, n_trials, rng, min_counts)
    elif kind == "ambe_depth":
        c, d, n = trials_ambe_depth(*payload, bins, n_trials, rng, min_counts)
    else:
        c, d, n = trials_pooled(*payload, bins, n_trials, rng, min_counts)
    return (label, group) + summarise(c, d) + (n,)


def michel_thru_tasks(group, michel_data=None, michel_mc=None, thru_data=None, thru_mc=None, *, mask="masked",
                      require_hit=True, michel_ccb_max=0.18, michel_mc_samples=None, michel_muon_pe=None,
                      mc_scale=None, bin_overrides=None, thru_mc_samples=None, michel_pe_max=None):
    """(kind, label, group, (data values, MC values), bins) of the Michel and thru rows of one PMT group:
    the selection shared by build_table and the Data/MC plots."""
    field = f"{mask}_{group}"
    req = require_hit and group != "total"
    r = (mc_scale or {}).get(group, (mc_scale or {}).get("all", 1.0))
    tasks = []
    if michel_data is not None:
        md_cut = michel_data["ccb"] < michel_ccb_max
        mm_cut = michel_mc["ccb"] < michel_ccb_max
        if michel_pe_max is not None:
            md_cut &= michel_data["q_nomask_total"] < michel_pe_max
            mm_cut &= michel_mc["q_nomask_total"] < michel_pe_max
        if michel_mc_samples is not None:
            mm_cut &= np.isin(michel_mc["sample"], list(michel_mc_samples))
        if michel_muon_pe is not None and "muon_pe" in michel_mc:
            lo, hi = michel_muon_pe
            mm_cut &= (michel_mc["muon_pe"] >= lo) & (michel_mc["muon_pe"] <= hi)
        dv = michel_data["q_" + field][md_cut]
        mv = michel_mc["q_" + field][mm_cut] * r
        if req:
            dv = dv[michel_data["n_" + field][md_cut] > 0]
            mv = mv[michel_mc["n_" + field][mm_cut] > 0]
        tasks.append(("michel", "Michel", group, (dv, mv), binning("michel", group, bin_overrides)))
    if thru_data is not None:
        tm_cut = np.ones(len(thru_mc["ccb"]), dtype=bool)
        if thru_mc_samples is not None and "sample" in thru_mc:
            tm_cut &= np.isin(thru_mc["sample"], list(thru_mc_samples))
        dv = thru_data["q_" + field]
        mv = thru_mc["q_" + field][tm_cut] * r
        if req:
            dv = dv[thru_data["n_" + field] > 0]
            mv = mv[thru_mc["n_" + field][tm_cut] > 0]
        tasks.append(("thru", "Thru-mu", group, (dv, mv), binning("thru", group, bin_overrides)))
    return tasks


def build_table(ambe_data, ambe_mc, michel_data=None, michel_mc=None, *,
                groups=TABLE_GROUPS, depths=DEPTHS, mask="masked", trials=1000,
                seed=12345, rng_mode="shared", jobs=1, require_hit=True,
                michel_ccb_max=0.18, michel_mc_samples=None, michel_muon_pe=None, mc_scale=None,
                min_counts=10, bin_overrides=None, drop_x=(), michel_only=False,
                thru_data=None, thru_mc=None, thru_mc_samples=None, michel_pe_max=None):
    """
    Rows in prd_table order: for each group, AmBe total, AmBe per depth, Michel.
    mc_scale: optional {group: factor} applied to MC cluster charge (scalar-R proxy).
    michel_mc_samples: optional list of MC sample indices to keep (0 = first dir).
    """
    mc_scale = mc_scale or {}
    tasks = []
    mt_kw = dict(mask=mask, require_hit=require_hit, michel_ccb_max=michel_ccb_max,
                 michel_mc_samples=michel_mc_samples, michel_muon_pe=michel_muon_pe, mc_scale=mc_scale,
                 bin_overrides=bin_overrides, thru_mc_samples=thru_mc_samples, michel_pe_max=michel_pe_max)

    for group in groups:
        field = f"{mask}_{group}"
        req = require_hit and group != "total"
        r = mc_scale.get(group, mc_scale.get("all", 1.0))
        if not michel_only:
            dpos = ambe_by_position(ambe_data, field, req, drop_x=drop_x)
            mpos = ambe_by_position(ambe_mc, field, req, r, drop_x=drop_x)
            tasks.append(("ambe_total", "AmBe total", group, (dpos, mpos),
                          binning("ambe_total", group, bin_overrides)))
            for depth in depths:
                tasks.append(("ambe_depth", f"AmBe {depth:+d} cm", group, (dpos, mpos, depth),
                              binning("ambe_depth", group, bin_overrides)))
        tasks += michel_thru_tasks(group, michel_data, michel_mc, thru_data, thru_mc, **mt_kw)

    rows = []
    if rng_mode == "shared":
        rng = random.Random(seed)
        for kind, label, group, payload, bins in tasks:
            if kind == "ambe_total":
                c, d, n = trials_ambe_total(*payload, bins, trials, rng, min_counts)
            elif kind == "ambe_depth":
                c, d, n = trials_ambe_depth(*payload, bins, trials, rng, min_counts)
            else:
                c, d, n = trials_pooled(*payload, bins, trials, rng, min_counts)
            rows.append((label, group) + summarise(c, d) + (n,))
    elif rng_mode == "per_row":
        full = [t + (trials, seed, min_counts) for t in tasks]
        if jobs > 1:
            with ProcessPoolExecutor(max_workers=jobs) as ex:
                rows = list(ex.map(_run_row, full))
        else:
            rows = [_run_row(t) for t in full]
    else:
        raise ValueError(f"unknown rng mode {rng_mode!r}")

    df = pd.DataFrame(rows, columns=["row", "column", "chi2", "dof", "chi2_lo16", "chi2_hi84", "events"])
    df["chi2_per_dof"] = df["chi2"] / df["dof"]
    return df


def format_table(df: pd.DataFrame, trials: int, seed: int, mask: str) -> str:
    out = [f"\n{trials} trials, seed {seed}, dead mask: {mask}\n"]
    hdr = (f"{'row':14s} {'column':11s} {'chi2':>7s} {'dof':>4s} {'chi2/dof':>9s} "
           f"{'16-84% chi2/dof':>18s} {'events':>8s}")
    out += [hdr, "-" * len(hdr)]
    for r in df.itertuples(index=False):
        out.append(f"{r.row:14s} {r.column:11s} {r.chi2:7.0f} {r.dof:4d} {r.chi2 / r.dof:9.2f} "
                   f"{r.chi2_lo16 / r.dof:8.2f} - {r.chi2_hi84 / r.dof:<7.2f} {r.events:8d}")
    out.append("\n% --- table body ---")
    lookup = {(r.row, r.column): r for r in df.itertuples(index=False)}
    names = list(dict.fromkeys(df["row"]))
    groups = list(dict.fromkeys(df["column"]))
    for name in names:
        cells = [f"{lookup[(name, g)].chi2:.0f}/{lookup[(name, g)].dof}" for g in groups if (name, g) in lookup]
        out.append(f"{name:14s} & " + " & ".join(cells) + r" \\")
    return "\n".join(out) + "\n"


def _load_npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def pseudo_split(mc, sample):
    """Even-indexed candidates of MC sample `sample` become pseudo-data; the rest stays MC (thru closure)."""
    idx = np.flatnonzero(mc["sample"] == sample)[::2]
    rest = np.ones(len(mc["sample"]), dtype=bool)
    rest[idx] = False
    return {k: v[idx] for k, v in mc.items()}, {k: v[rest] for k, v in mc.items()}


def pseudo_michel_split(mc, sample, muon_pe=None):
    """Even-indexed candidates of MC sample `sample` become pseudo-data (muon-PE cut applied as for MC); the rest stays MC."""
    idx = np.flatnonzero(mc["sample"] == sample)[::2]
    data = {k: v[idx] for k, v in mc.items()}
    if muon_pe is not None and "muon_pe" in data:
        keep = (data["muon_pe"] >= muon_pe[0]) & (data["muon_pe"] <= muon_pe[1])
        data = {k: v[keep] for k, v in data.items()}
    rest = np.ones(len(mc["sample"]), dtype=bool)
    rest[idx] = False
    return data, {k: v[rest] for k, v in mc.items()}


def cli(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune chi2")
    p.add_argument("--cache-dir", help="folder with ambe_data/ambe_mc[/michel_data/michel_mc].npz "
                                       "(default: <run_dir>/parquet from `ambe tune extract`)")
    p.add_argument("--trials", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--mask", choices=["masked", "nomask"])
    p.add_argument("--rng", choices=["shared", "per_row"])
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--groups", help="comma list of PMT groups (default total,hamamatsu,watchboy,lux_etel)")
    p.add_argument("--michel-samples", help="comma list of Michel MC dir indices to keep (default all)")
    p.add_argument("--michel-muon-pe", help="lo,hi muon cluster PE kept on the MC side (needs muon_pe in the cache)")
    p.add_argument("--bin", action="append", default=[],
                   help="binning override scheme.group=lo,hi,step (e.g. michel.total=65,590,25); repeatable")
    p.add_argument("--drop-x", help="comma list of source x [cm] to leave out of the AmBe rows (75 = port 4)")
    p.add_argument("--no-michel", action="store_true")
    p.add_argument("--michel-only", action="store_true", help="Michel rows only; the AmBe npz are not read")
    p.add_argument("--michel-pseudo-data", type=int, metavar="SAMPLE",
                   help="MC-only closure: the even-indexed candidates of Michel MC sample SAMPLE replace the Michel data "
                        "(muon-PE cut applied); its odd half stays in the MC")
    p.add_argument("--thru", action="store_true",
                   help="add through-going muon rows (thru_data.npz / thru_mc.npz in the cache)")
    p.add_argument("--thru-samples", help="comma list of thru MC dir indices to keep (default all)")
    p.add_argument("--thru-pseudo-data", type=int, metavar="SAMPLE",
                   help="MC-only closure: the even-indexed thru candidates of MC sample SAMPLE replace the thru data")
    p.add_argument("--tag", default="", help="suffix of the output file names")
    p.add_argument("--plots", action="store_true",
                   help="also draw the Michel/thru Data/MC charge plots (Doran format, MC / Data panel) per PMT group")
    a = p.parse_args(list(argv or []))

    fp = ctx.fit_params or {}
    trials = a.trials or fp.get("trials", 1000)
    seed = a.seed if a.seed is not None else fp.get("seed", 12345)
    mask = a.mask or fp.get("mask", "masked")
    rng_mode = a.rng or fp.get("rng", "shared")
    if a.jobs > 1 and rng_mode == "shared":
        raise SystemExit("--jobs > 1 needs --rng per_row (shared rng is serial by construction)")
    groups = a.groups.split(",") if a.groups else fp.get("groups", TABLE_GROUPS)
    samples = ([int(s) for s in a.michel_samples.split(",")] if a.michel_samples
               else fp.get("michel_mc_samples"))

    muon_pe = ([float(v) for v in a.michel_muon_pe.split(",")] if a.michel_muon_pe
               else (ctx.cuts or {}).get("michel_muon_pe"))
    pe_max = (ctx.cuts or {}).get("michel_pe_max")
    bins = dict(fp.get("binning") or {})
    for b in a.bin:
        k, v = b.split("=")
        bins[k] = tuple(float(x) for x in v.split(","))
    cache = Path(a.cache_dir) if a.cache_dir else ctx.parquet_dir
    ad = am = None
    if not a.michel_only:
        ad, am = _load_npz(cache / "ambe_data.npz"), _load_npz(cache / "ambe_mc.npz")
    md = mm = None
    if a.michel_pseudo_data is not None:
        md, mm = pseudo_michel_split(_load_npz(cache / "michel_mc.npz"), a.michel_pseudo_data, muon_pe)
    elif not a.no_michel and (cache / "michel_data.npz").exists() and (cache / "michel_mc.npz").exists():
        md, mm = _load_npz(cache / "michel_data.npz"), _load_npz(cache / "michel_mc.npz")

    td = tm = None
    t_samples = [int(s) for s in a.thru_samples.split(",")] if a.thru_samples else fp.get("thru_mc_samples")
    if a.thru or a.thru_pseudo_data is not None:
        tm = _load_npz(cache / "thru_mc.npz")
        td, tm = pseudo_split(tm, a.thru_pseudo_data) if a.thru_pseudo_data is not None else (
            _load_npz(cache / "thru_data.npz"), tm)
    df = build_table(ad, am, md, mm, groups=groups, mask=mask, trials=trials, seed=seed,
                     rng_mode=rng_mode, jobs=a.jobs,
                     michel_ccb_max=(ctx.cuts or {}).get("michel_ccb_max", 0.18),
                     michel_mc_samples=samples, michel_muon_pe=muon_pe, mc_scale=fp.get("mc_scale"),
                     bin_overrides=bins,
                     drop_x=tuple(int(v) for v in a.drop_x.split(",")) if a.drop_x else (),
                     michel_only=a.michel_only, thru_data=td, thru_mc=tm, thru_mc_samples=t_samples,
                     michel_pe_max=pe_max)

    tag = f"_{a.tag}" if a.tag else ""
    ctx.csv_dir.mkdir(parents=True, exist_ok=True)
    csv = ctx.csv_path(f"chi2_table{tag}")
    df.assign(trials=trials, seed=seed, mask=mask, rng=rng_mode, cache=str(cache),
              michel_pseudo_data=str(a.michel_pseudo_data),
              michel_mc_samples=str(samples), michel_muon_pe=str(muon_pe), michel_pe_max=str(pe_max),
              thru=str(td is not None), thru_pseudo_data=str(a.thru_pseudo_data), thru_mc_samples=str(t_samples),
              bin_overrides=str(bins or ""), drop_x=str(a.drop_x or "")).to_csv(csv, index=False)
    text = format_table(df, trials, seed, mask)
    txt = csv.with_suffix(".txt")
    txt.write_text(text)
    print(text)
    print(f"[tune chi2] wrote {csv}\n[tune chi2] wrote {txt}")
    if a.plots and (md is not None or td is not None):
        note = {"michel": None if a.michel_pseudo_data is None else f"pseudo-data: MC sample {a.michel_pseudo_data}",
                "thru": None if a.thru_pseudo_data is None else f"pseudo-data: MC sample {a.thru_pseudo_data}"}
        plot_michel_thru(ctx, df, groups, md, mm, td, tm, trials, seed, tag, note,
                         mask=mask, michel_ccb_max=(ctx.cuts or {}).get("michel_ccb_max", 0.18),
                         michel_mc_samples=samples, michel_muon_pe=muon_pe, mc_scale=fp.get("mc_scale"),
                         bin_overrides=bins, thru_mc_samples=t_samples, michel_pe_max=pe_max)


MT_COLORS = {"michel": "tab:orange", "thru": "tab:red"}
MT_TITLES = {"michel": "Michel electrons", "thru": "Through-going muons"}


def plot_michel_thru(ctx, df, groups, md, mm, td, tm, trials, seed, tag, note, **kw):
    """One balanced draw per (sample, PMT group), as one chi2 trial: equal-count random subsamples, bins merged to
    >= 10 counts. The median chi2 / ndf over all trials comes from the chi2 table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from .ambe_ours import GROUP_LABELS, STEVEN_RC, draw_datamc

    med = df.set_index(["row", "column"])
    ctx.plots_dir.mkdir(parents=True, exist_ok=True)
    panels = {}
    for group in groups:
        for kind, label, g, (dv, mv), bins in michel_thru_tasks(group, md, mm, td, tm, **kw):
            rng = random.Random(_row_seed(seed, f"{label}|{g}|plot"))
            n = min(len(dv), len(mv))
            d = np.asarray(rng.sample(list(dv), n)); m = np.asarray(rng.sample(list(mv), n))
            cd, _ = np.histogram(d, bins=bins); cm, _ = np.histogram(m, bins=bins)
            fb = np.asarray(generate_merged_bins(bins, cd, cm))
            cd, _ = np.histogram(d, bins=fb); cm, _ = np.histogram(m, bins=fb)
            r = med.loc[(label, g)]
            panels.setdefault(kind, []).append(
                (g, fb, cd.astype(float), cm.astype(float), bins, f"median ({trials}) = {r.chi2:.0f} / {int(r.dof)}"))
    with mpl.rc_context(STEVEN_RC):
        for kind, rows in panels.items():
            big = plt.figure(figsize=(6 * len(rows), 5))
            gs = big.add_gridspec(1, len(rows), wspace=0.3)
            for j, (g, fb, cd, cm, bins, mtxt) in enumerate(rows):
                title = f"{MT_TITLES[kind]}, {GROUP_LABELS.get(g, g)}"
                z = np.zeros_like(cd)
                for fig, spec in ((big, gs[0, j]), (None, None)):
                    if fig is None:
                        fig = plt.figure(figsize=(6, 5))
                        spec = fig.add_gridspec(1, 1)[0, 0]
                    sg = spec.subgridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
                    draw_datamc(fig.add_subplot(sg[0]), fig.add_subplot(sg[1]), fb, cd, cm, z, z, bins,
                                MT_COLORS[kind], title, mtxt, note.get(kind), text_xy=(0.04, 0.9), headroom=1.75)
                    if fig is not big:
                        out = ctx.plot_path(f"datamc_{kind}_{g}{tag}")
                        fig.savefig(out); plt.close(fig)
            out = ctx.plot_path(f"datamc_{kind}_groups{tag}")
            big.savefig(out); plt.close(big)
            print(f"[tune chi2] wrote {out} (+ one file per group)")


def mean_ratio_table(data, mc, groups=("total", "hamamatsu", "watchboy", "lux", "etel"),
                     depths=DEPTHS, mask="masked", drop_x=()):
    """Plain mean cluster charge per PMT group, MC/data, per depth and pooled (no resampling)."""
    sd = ~np.isin(data["x"], list(drop_x))
    sm = ~np.isin(mc["x"], list(drop_x))
    rows = []
    for y in list(depths) + [None]:
        d_sel = sd if y is None else sd & (data["y"] == y)
        m_sel = sm if y is None else sm & (mc["y"] == y)
        for g in groups:
            qd, qm = data[f"q_{mask}_{g}"][d_sel], mc[f"q_{mask}_{g}"][m_sel]
            rows.append(dict(depth="all" if y is None else int(y), group=g,
                             n_data=int(d_sel.sum()), n_mc=int(m_sel.sum()),
                             mean_data=float(qd.mean()), mean_mc=float(qm.mean()),
                             ratio_mc_data=float(qm.mean() / qd.mean())))
    return pd.DataFrame(rows)


def cli_meanratio(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune meanratio")
    p.add_argument("--cache-dir")
    p.add_argument("--data-cache", help="folder holding ambe_data.npz if not the run's own")
    p.add_argument("--drop-x", help="comma list of source x [cm] to leave out (75 = port 4)")
    p.add_argument("--mask", default="masked", choices=["masked", "nomask"])
    p.add_argument("--tag", default="")
    a = p.parse_args(list(argv or []))
    cache = Path(a.cache_dir) if a.cache_dir else ctx.parquet_dir
    dcache = Path(a.data_cache) if a.data_cache else cache
    drop = tuple(int(v) for v in a.drop_x.split(",")) if a.drop_x else ()
    df = mean_ratio_table(_load_npz(dcache / "ambe_data.npz"), _load_npz(cache / "ambe_mc.npz"),
                          mask=a.mask, drop_x=drop)
    ctx.csv_dir.mkdir(parents=True, exist_ok=True)
    out = ctx.csv_path(f"mean_ratio{'_' + a.tag if a.tag else ''}")
    df.assign(mask=a.mask, drop_x=a.drop_x or "").to_csv(out, index=False)
    print(df.pivot(index="depth", columns="group", values="ratio_mc_data").round(3).to_string())
    print(f"[tune meanratio] wrote {out}")


def compare_caches(test, ref, groups=("total", "hamamatsu", "watchboy", "lux", "etel"), mask="masked",
                   trials=200, seed=12345):
    """Per source position present in both: mean charge ratio test/ref and resampled shape chi2 (ambe_total binning)."""
    pos_t = set(zip(test["x"].astype(int), test["y"].astype(int), test["z"].astype(int)))
    pos_r = set(zip(ref["x"].astype(int), ref["y"].astype(int), ref["z"].astype(int)))
    rows = []
    for (x, y, z) in sorted(pos_t & pos_r):
        st = (test["x"] == x) & (test["y"] == y) & (test["z"] == z)
        sr = (ref["x"] == x) & (ref["y"] == y) & (ref["z"] == z)
        for g in groups:
            qt = test[f"q_{mask}_{g}"][st]
            qr = ref[f"q_{mask}_{g}"][sr]
            if g != "total":
                qt = qt[test[f"n_{mask}_{g}"][st] > 0]
                qr = qr[ref[f"n_{mask}_{g}"][sr] > 0]
            rng = random.Random(_row_seed(seed, f"{x},{y},{z}|{g}"))
            c, d, n = trials_pooled(qt, qr, binning("ambe_total", g), trials, rng)
            chi2, dof, lo, hi = summarise(c, d)
            rows.append(dict(x=x, y=y, z=z, group=g, n_test=int(st.sum()), n_ref=int(sr.sum()),
                             mean_test=float(test[f"q_{mask}_{g}"][st].mean()),
                             mean_ref=float(ref[f"q_{mask}_{g}"][sr].mean()),
                             ratio=float(test[f"q_{mask}_{g}"][st].mean() / ref[f"q_{mask}_{g}"][sr].mean()),
                             chi2=chi2, dof=dof, chi2_per_dof=chi2 / dof, n_compared=n))
    return pd.DataFrame(rows)


def cli_compare(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune compare")
    p.add_argument("--ref", required=True, help="reference ambe_mc.npz (e.g. Doran's sample)")
    p.add_argument("--test", help="test ambe_mc.npz (default: this run's parquet/ambe_mc.npz)")
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--tag", default="")
    a = p.parse_args(list(argv or []))
    test = _load_npz(a.test or ctx.parquet_dir / "ambe_mc.npz")
    df = compare_caches(test, _load_npz(a.ref), trials=a.trials)
    ctx.csv_dir.mkdir(parents=True, exist_ok=True)
    out = ctx.csv_path(f"compare{'_' + a.tag if a.tag else ''}")
    df.assign(ref=a.ref).to_csv(out, index=False)
    print(df[["x", "y", "z", "group", "n_test", "n_ref", "ratio", "chi2_per_dof", "dof"]].round(3).to_string(index=False))
    print(f"[tune compare] wrote {out}")
