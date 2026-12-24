"""
MC-tuning Phase D.1: per-hit studies on the `ambe tune ambeextract --hits` tables
(__tune_hits_data, __tune_hits_mc_<point>: event hits within +-HALF_NS of every tune cluster, in_cluster flag).
Data side = source runs with an MC position (false starts not subtracted, < 1e-3 of the clusters).

    ambe tune ambehits --config configs/mctune_ambe_phaseD_prod1208_ndh.yaml --treat-as 6187:-50 --timing
    ambe tune ambehits ... --reintegrate [--widths 20 30 40 60 100]
    ambe tune ambehits ... --occupancy
    ambe tune ambehits ... --spe-variant {jdata,jmcnorm,jmcdatalike,jboth}

--timing: hit time - cluster time (mean of the cluster hits) per PMT group, per cluster, flat level from the
  sideband -200 < dt <= -120 ns (early side; the late side holds data late-pulse structure) subtracted. --reintegrate: hits and charge within |dt| <= W/2 around the existing
  clusters (finding 20 ns, >= 5 hits and the 50 ns merge unchanged), sideband subtracted. --occupancy: fraction of
  clusters with a given PMT among the cluster hits, data vs the scan points, interpolated in QE (per PMT, per type,
  per incidence-angle bin) + an odd/even-file MC closure. --spe-variant: Johann Martyn's 2025 SPE files (side study)
  applied to the cluster hits; writes __tune_clusters_data_<v> / __tune_clusters_mc_<point>_<v> for
  `ambe tune ambechi2 --variant <v>`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..context import RunContext
from .ambe_ours import GROUP_LABELS, STEVEN_RC, _blk, _lookup, assign_labels, parse_treat_as, point_qe
from .chi2 import CHANNEL_OFFSET, TYPE_GROUPS

SIDEBAND = (-200.0, -120.0)
JOHANN_DIR = "/exp/annie/data/users/dajana/mc-tuning/johann_2025"
GAINS_2023 = "/exp/annie/app/users/dajana/EB_BC_TA_pr/full/configfiles/LoadGeometry/ChannelSPEGains2023.csv"
TANK_CENTRE_M = (0.0, -0.1446, 1.681)
D_KEY = ["run", "trigger", "clusterTime"]
M_KEY = ["_source_file", "eventNumber", "clusterTime"]


def _mc_clusters(ctx, point, cols=None):
    t = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{point}"), columns=cols)
    return t.assign(_source_file=t._source_file.astype(str))


def _load(ctx, blk, treat_as, points=None, members_only=False):
    """{side: (hits joined to their cluster's label, cluster table)}; data = source runs with an MC position."""
    pts = [p for p in blk["mc_configs"] if not points or p in points]
    mcl = {p: _mc_clusters(ctx, p, M_KEY + ["label", "sourceX", "sourceY", "sourceZ", "n_total"]) for p in pts}
    dc = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_data"),
                         columns=D_KEY + ["x", "y", "z", "F_rsb_g", "n_total"])
    dc = assign_labels(dc, mcl[pts[0]], False, treat_as)
    dc = dc[(dc.run != int(blk["background_run"])) & dc.label.notna()][D_KEY + ["label", "n_total"]]
    flt = [("in_cluster", "==", True)] if members_only else None
    dcols = D_KEY + ["chankey", "in_cluster"] if members_only else None
    mcols = M_KEY + ["chankey", "in_cluster"] if members_only else None
    hd = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_hits_data"), columns=dcols, filters=flt)
    hd = hd.merge(dc[D_KEY + ["label"]], on=D_KEY)
    out = {"data": (hd, dc)}
    for p in pts:
        hm = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_hits_mc_{p}"), columns=mcols, filters=flt)
        hm["_source_file"] = hm["_source_file"].astype(str)
        out[p] = (hm.merge(mcl[p][M_KEY + ["label"]], on=M_KEY), mcl[p])
    return out


def _member(lookup, g, chankey):
    return lookup[g][np.asarray(chankey).astype(np.int64) - CHANNEL_OFFSET]


def _fig_ratio(title, detail):
    import matplotlib.pyplot as plt
    from ..plotting import two_titles
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    two_titles(fig, title, detail)
    return fig, a1, a2


def _ratio_panel(a2, x, mc, data, color):
    from ..plotting import draw_ref_lines
    ok = data > 0
    a2.plot(x[ok], mc[ok] / data[ok], "o", ms=2, color=color)
    a2.set_ylabel("MC / Data")
    a2.set_ylim(0, 2)
    draw_ref_lines(a2)


# ------------------------------------------------------------------------------------------- timing
def timing(ctx, lookup, sets, groups, plot_point, include_zero=False):
    edges = np.arange(-200.0, 200.0 + 1e-9, 2.0)
    centres = 0.5 * (edges[1:] + edges[:-1])
    rows, curves = [], {}
    for side, (h, cl) in sets.items():
        n_cl = len(cl)
        for g in groups:
            hg = h[_member(lookup, g, h.chankey)]
            dt = hg.dt.to_numpy(float)
            mem = hg.in_cluster.to_numpy()
            sb = (dt > SIDEBAND[0]) & (dt <= SIDEBAND[1])
            dens = sb.sum() / (SIDEBAND[1] - SIDEBAND[0]) / n_cl

            def band(lo, hi):
                inner = (np.abs(dt) >= lo) if (include_zero and lo == 0) else (np.abs(dt) > lo)
                return (inner & (np.abs(dt) <= hi)).sum() / n_cl - dens * 2 * (hi - lo)
            md = dt[mem]
            q25, q75 = np.percentile(md, [25, 75])
            rows.append(dict(side=side, group=g, clusters=n_cl, members_per_cluster=mem.sum() / n_cl,
                             member_sigma_iqr_ns=(q75 - q25) / 1.349, member_rms_ns=float(np.sqrt(np.mean(md ** 2))),
                             member_frac_absdt_gt5=float(np.mean(np.abs(md) > 5)),
                             sideband_hits_per_ns_per_cluster=dens,
                             hits_0_10=band(0, 10), hits_10_20=band(10, 20), hits_20_50=band(20, 50),
                             hits_50_120=band(50, 120),
                             late_20_100=((dt > 20) & (dt <= 100)).sum() / n_cl - dens * 80,
                             early_20_100=((dt < -20) & (dt >= -100)).sum() / n_cl - dens * 80,
                             late_140_170=((dt > 140) & (dt <= 170)).sum() / n_cl - dens * 30,
                             nonmember_0_10=(((np.abs(dt) <= 10) & ~mem).sum() / n_cl) - dens * 20))
            c, _ = np.histogram(dt, bins=edges)
            curves[(side, g)] = c / n_cl - dens * 2.0
    df = pd.DataFrame(rows)
    d = df[df.side == "data"].set_index("group")
    for k in ("members_per_cluster", "member_sigma_iqr_ns", "hits_0_10", "hits_10_20", "hits_20_50", "hits_50_120",
              "nonmember_0_10", "late_20_100", "early_20_100", "late_140_170"):
        df[f"mc_over_data_{k}"] = df[k].to_numpy() / d[k].reindex(df.group).to_numpy()
    out = ctx.csv_path(f"{ctx.run_name}__hits_timing")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df[["side", "group", "members_per_cluster", "member_sigma_iqr_ns", "hits_0_10", "early_20_100", "late_20_100",
              "late_140_170", "sideband_hits_per_ns_per_cluster"]].round(4).to_string())
    print(f"[ambehits] wrote {out}")
    import matplotlib.pyplot as plt
    pdir = ctx.plots_dir / "phaseD1_hits"
    pdir.mkdir(parents=True, exist_ok=True)
    for g in groups:
        fig, a1, a2 = _fig_ratio(f"{GROUP_LABELS[g]}: hit time around the cluster",
                                 f"{ctx.run_name}; hits within 200 ns of each 2-67 us cluster, per cluster, flat "
                                 f"level from {SIDEBAND[0]:g} to {SIDEBAND[1]:g} ns subtracted; MC {plot_point}")
        dd, mm = curves[("data", g)], curves[(plot_point, g)]
        a1.errorbar(centres, dd, fmt="o", ms=3, color="k", label="Data")
        a1.step(centres, mm, where="mid", color="tab:blue", label="MC")
        a1.set_yscale("log")
        a1.set_ylim(1e-5, None)
        a1.set_ylabel("hits / cluster / 2 ns")
        a1.legend(frameon=False)
        _ratio_panel(a2, centres, mm, dd, "tab:blue")
        a2.set_xlabel("hit time - cluster time [ns]")
        fig.savefig(pdir / f"hits_timing_{g}.png")
        plt.close(fig)
    print(f"[ambehits] plots in {pdir}")


# -------------------------------------------------------------------------------------- reintegrate
def reintegrate(ctx, lookup, sets, groups, widths):
    rows, chk = [], []
    for side, (h, cl) in sets.items():
        n_cl = len(cl)
        dt = h.dt.to_numpy(float)
        pe = h.pe.to_numpy(float)
        sb = (dt > SIDEBAND[0]) & (dt <= SIDEBAND[1])
        for g in groups:
            mg = _member(lookup, g, h.chankey)
            dens_n = (sb & mg).sum() / (SIDEBAND[1] - SIDEBAND[0]) / n_cl
            dens_q = pe[sb & mg].sum() / (SIDEBAND[1] - SIDEBAND[0]) / n_cl
            for W in widths:
                s = mg & (np.abs(dt) <= W / 2)
                rows.append(dict(side=side, group=g, width_ns=W, clusters=n_cl,
                                 hits_per_cluster=s.sum() / n_cl - dens_n * W,
                                 charge_per_cluster=pe[s].sum() / n_cl - dens_q * W, sideband_hits=dens_n * W))
        key = D_KEY if side == "data" else M_KEY
        n20 = h[(np.abs(dt) <= 10) & _member(lookup, "total", h.chankey)].groupby(key, observed=True).size()
        both = cl.set_index(key)[["n_total"]].join(n20.rename("n20"), how="left").fillna(0)
        chk.append(dict(side=side, clusters=len(both), frac_equal_n_total=float((both.n20 == both.n_total).mean()),
                        frac_n20_gt_n_total=float((both.n20 > both.n_total).mean()),
                        frac_n20_lt_n_total=float((both.n20 < both.n_total).mean())))
    df = pd.DataFrame(rows)
    idx = pd.MultiIndex.from_frame(df[["group", "width_ns"]])
    d = df[df.side == "data"].set_index(["group", "width_ns"])
    for k in ("hits_per_cluster", "charge_per_cluster"):
        df[f"mc_over_data_{k}"] = df[k].to_numpy() / d[k].reindex(idx).to_numpy()
        base = df[df.width_ns == 20].set_index(["side", "group"])[f"mc_over_data_{k}"]
        df[f"mc_over_data_{k}_rel20"] = df[f"mc_over_data_{k}"].to_numpy() / \
            base.reindex(pd.MultiIndex.from_frame(df[["side", "group"]])).to_numpy()
    out = ctx.csv_path(f"{ctx.run_name}__hits_reintegrate")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.DataFrame(chk).to_csv(ctx.csv_path(f"{ctx.run_name}__hits_reintegrate_check20"), index=False)
    print(pd.DataFrame(chk).round(4).to_string())
    for k in ("hits_per_cluster", "charge_per_cluster"):
        print(df[df.side != "data"].pivot_table(index=["side", "group"], columns="width_ns",
                                               values=f"mc_over_data_{k}").round(3).to_string())
    print(f"[ambehits] wrote {out}")


# ---------------------------------------------------------------------------------------- occupancy
def _normals(geo: pd.DataFrame) -> np.ndarray:
    pos = geo[["x_pos", "y_pos", "z_pos"]].to_numpy(float)
    n = np.zeros_like(pos)
    loc = geo.detector_tank_location.to_numpy()
    n[loc == "Bottom"] = (0, 1, 0)
    n[loc == "Top"] = (0, -1, 0)
    b = loc == "Barrel"
    n[b, 0] = -(pos[b, 0] - TANK_CENTRE_M[0])
    n[b, 2] = -(pos[b, 2] - TANK_CENTRE_M[2])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def _qe_equiv(od, om, qes):
    """Piecewise-linear inverse of occupancy(QE) through the scan points, linear extrapolation outside."""
    om = np.asarray(om, float)
    if not np.all(np.isfinite(om)) or not np.all(np.diff(om) > 0):
        return np.nan
    j = int(np.clip(np.searchsorted(om, od) - 1, 0, len(qes) - 2))
    return float(qes[j] + (od - om[j]) * (qes[j + 1] - qes[j]) / (om[j + 1] - om[j]))


def _pmt_counts(h, key):
    u = h[h.in_cluster].drop_duplicates(key + ["chankey"])
    return u.groupby(["label", "chankey"], observed=True).size()


def occupancy(ctx, blk, lookup, sets, groups, qe_ref=1.40):
    geo = pd.read_csv(blk["geometry_csv"])
    geo["chankey"] = geo.channel_num.astype(int)
    pts = sorted([p for p in sets if p != "data"], key=point_qe)
    qes = np.array([point_qe(p) for p in pts])
    alive_ch = geo.chankey[lookup["total"]].to_numpy()
    labs = sorted(set(sets["data"][1].label))
    grid = pd.MultiIndex.from_product([labs, alive_ch], names=["label", "chankey"]).to_frame(index=False)
    gidx = pd.MultiIndex.from_frame(grid)
    for side in ["data"] + pts:
        h, cl = sets[side]
        key = D_KEY if side == "data" else M_KEY
        grid[f"n_{side}"] = _pmt_counts(h, key).reindex(gidx).fillna(0).to_numpy()
        grid[f"N_{side}"] = cl.groupby("label").size().reindex(grid.label).to_numpy()
    src = sets[pts[0]][1].drop_duplicates("label").set_index("label").reindex(grid.label)
    sp = np.c_[src.sourceX / 100 + TANK_CENTRE_M[0], src.sourceY / 100 + TANK_CENTRE_M[1],
               src.sourceZ / 100 + TANK_CENTRE_M[2]]
    pp = geo.set_index("chankey").loc[grid.chankey, ["x_pos", "y_pos", "z_pos"]].to_numpy(float)
    nn = _normals(geo)[grid.chankey.to_numpy() - CHANNEL_OFFSET]
    v = sp - pp
    grid["dist_m"] = np.linalg.norm(v, axis=1)
    grid["cos_inc"] = np.sum(v * nn, axis=1) / grid.dist_m
    grid["type"] = geo.set_index("chankey").loc[grid.chankey, "PMT_type"].to_numpy()
    grid.to_csv(ctx.csv_path(f"{ctx.run_name}__hits_occupancy_grid"), index=False)

    def row(level, key, typ, df, **extra):
        od = df.n_data.sum() / df.N_data.sum()
        om = [df[f"n_{p}"].sum() / df[f"N_{p}"].sum() for p in pts]
        q = _qe_equiv(od, om, qes)
        return dict(level=level, key=key, type=typ, occ_data=od, **{f"occ_{p}": o for p, o in zip(pts, om)},
                    qe_equiv=q, qe_equiv_over_ref=q / qe_ref, n_data_hits=int(df.n_data.sum()), **extra)

    rows = [row("pmt", str(ch), df.type.iloc[0], df) for ch, df in grid.groupby("chankey")]
    cb = np.array([-1.0, 0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
    for g in groups:
        df = grid[_member(lookup, g, grid.chankey)]
        rows.append(row("group", g, g, df))
        for i in range(len(cb) - 1):
            sel = df[(df.cos_inc > cb[i]) & (df.cos_inc <= cb[i + 1])]
            if sel.n_data.sum() >= 50:
                rows.append(row("angle", f"{g}:{cb[i]:g}..{cb[i + 1]:g}", g, sel, cos_lo=cb[i], cos_hi=cb[i + 1]))
    out_df = pd.DataFrame(rows)
    out = ctx.csv_path(f"{ctx.run_name}__hits_occupancy")
    out_df.to_csv(out, index=False)
    print(out_df[out_df.level == "group"][["key", "occ_data"] + [f"occ_{p}" for p in pts] + ["qe_equiv"]].round(4).to_string())
    print(out_df[out_df.level == "angle"][["key", "n_data_hits", "qe_equiv"]].round(3).to_string())
    print(f"[ambehits] wrote {out}")
    closure(ctx, sets, pts, qes, lookup, groups)


def closure(ctx, sets, pts, qes, lookup, groups):
    """Model = odd-numbered MC files of every point; pseudo-data = even-numbered files of the middle point."""
    mid = pts[len(pts) // 2]

    def occ(h, files, member_fn):
        h = h[h._source_file.isin(files)]
        n_cl = h.drop_duplicates(M_KEY).shape[0]
        u = h[h.in_cluster].drop_duplicates(M_KEY + ["chankey"])
        return int(member_fn(u.chankey).sum()) / n_cl

    split = {}
    for p in pts:
        files = sorted(set(sets[p][0]._source_file))
        split[p] = (files[1::2], files[0::2])
    rows = []
    for g in groups:
        f = lambda ch, g=g: _member(lookup, g, ch)  # noqa: E731
        om = [occ(sets[p][0], split[p][0], f) for p in pts]
        od = occ(sets[mid][0], split[mid][1], f)
        rows.append(dict(group=g, truth_qe=point_qe(mid), qe_equiv=_qe_equiv(od, om, qes)))
    df = pd.DataFrame(rows)
    out = ctx.csv_path(f"{ctx.run_name}__hits_occupancy_closure")
    df.to_csv(out, index=False)
    print(df.round(4).to_string())
    print(f"[ambehits] wrote {out}")


# -------------------------------------------------------------------------------------- SPE variants
def _read_johann(name, cols):
    return pd.read_csv(Path(JOHANN_DIR) / name, comment="#", header=None, skipinitialspace=True, names=cols)


def _recluster(h, key, base, pe, lookup):
    m = h.assign(pe2=pe)[h.in_cluster.to_numpy()]
    idx = m.chankey.to_numpy(int) - CHANNEL_OFFSET
    agg = {"q_" + g: m.pe2 * lookup[g][idx] for g in lookup}
    agg["clusterPE"] = m.pe2
    new = pd.DataFrame(agg).assign(**{k: m[k].to_numpy() for k in key}).groupby(key, observed=True).sum()
    b = base.assign(_k=np.arange(len(base)))
    if "_source_file" in key:
        b["_source_file"] = b["_source_file"].astype(str)
    j = b[key + ["_k"]].merge(new.reset_index(), on=key, how="left").sort_values("_k")
    if j[list(agg)].isna().any(axis=1).sum():
        raise SystemExit(f"[ambehits] {int(j[list(agg)].isna().any(axis=1).sum())} clusters without hits")
    out = base.copy()
    for c in agg:
        out[c] = j[c].to_numpy()
    return out


def spe_variant(ctx, blk, lookup, variant, seed=6417):
    """jdata: data PE x G2023/G2025. jmcnorm / jmcdatalike: MC PE -> spe_norm x (PE + Gaus(0, baseline_sigma)),
    Normalized / Datalike file. jboth = jdata + jmcnorm (Johann's option B). Only q_* and clusterPE change;
    n_* and clusterCB are kept."""
    if variant in ("jdata", "jboth"):
        g23 = pd.read_csv(GAINS_2023, comment="#", header=None, names=["chankey", "g"]).set_index("chankey").g
        g25 = _read_johann("AmBeChannelSPEGains2025.csv", ["chankey", "g"]).set_index("chankey").g
        h = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_hits_data"), columns=D_KEY + ["chankey", "pe", "in_cluster"])
        r = (g23 / g25).reindex(h.chankey.to_numpy(int)).fillna(1.0).to_numpy()
        print(f"[ambehits] {variant}: data G2023/G2025 over cluster hits: median {np.median(r[h.in_cluster]):.4f}; "
              f"{int((~h.chankey.isin(g25.index) & h.in_cluster).sum())} cluster hits on PMTs without a 2025 gain (unchanged)")
        base = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_data"))
        out = ctx.parquet_path(f"{ctx.run_name}__tune_clusters_data_{variant}")
        _recluster(h, D_KEY, base, h.pe.to_numpy(float) * r, lookup).to_parquet(out)
        print(f"[ambehits] wrote {out}")
    mcfile = {"jmcnorm": "AmBeWaveformNormalizedCharge2025.csv", "jboth": "AmBeWaveformNormalizedCharge2025.csv",
              "jmcdatalike": "AmBeWaveformDatalikeCharge2025.csv"}.get(variant)
    if not mcfile:
        return
    tab = _read_johann(mcfile, ["chankey", "norm", "sigma"]).set_index("chankey")
    for i, p in enumerate(blk["mc_configs"]):
        h = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_hits_mc_{p}"), columns=M_KEY + ["chankey", "pe", "in_cluster"])
        h["_source_file"] = h["_source_file"].astype(str)
        ch = h.chankey.to_numpy(int)
        norm = tab.norm.reindex(ch).fillna(1.0).to_numpy()
        sig = tab.sigma.reindex(ch).fillna(0.0).to_numpy()
        pe = norm * (h.pe.to_numpy(float) + np.random.default_rng(seed + i).normal(0.0, 1.0, len(h)) * sig)
        base = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{p}"))
        out = ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{p}_{variant}")
        _recluster(h, M_KEY, base, pe, lookup).to_parquet(out)
        print(f"[ambehits] {variant} {p}: median spe_norm over cluster hits {np.median(norm[h.in_cluster]):.4f}; wrote {out}")


# ------------------------------------------------------------------------------- per-type QE emulation
BASE_TYPES = ["hamamatsu", "watchman", "watchboy", "lux", "etel"]
# target total QE per type (QEratio x factor), emulated by thinning the true p.e. of the qe1p60 hits
THIN_SETS = {
    "u160": dict.fromkeys(BASE_TYPES, 1.60),
    "u140": dict.fromkeys(BASE_TYPES, 1.40),
    "u120": dict.fromkeys(BASE_TYPES, 1.20),
    "s1": dict(hamamatsu=1.597, watchman=1.60, watchboy=1.271, lux=1.386, etel=1.304),
    "s2": dict(hamamatsu=1.39, watchman=1.362, watchboy=1.056, lux=0.931, etel=0.931),
    "stv125": dict(hamamatsu=1.60, watchman=1.60, watchboy=1.28, lux=1.28, etel=1.28),
    "stv113": dict(hamamatsu=1.58, watchman=1.58, watchboy=1.40, lux=1.40, etel=1.40),
}


def thin_variant(ctx, blk, lookup, name, base_point="qe1p60_ce1", base_qe=1.60, seed=8211, min_hits=5):
    """Emulate per-type QE from the base point: each cluster hit with true p.e. n keeps Binomial(n, QE_type/base_qe)
    p.e. (charge scaled by kept/n, dropped at 0); hits without true p.e. (6256 overlay) are kept. q_*, n_*,
    clusterPE and clusterCB (TA formula, per tube) are recomputed; clusters below min_hits hits are dropped.
    Writes __tune_clusters_mc_<base_point>_thin_<name> with the truth label carried (h-weight scans)."""
    tgt = THIN_SETS[name]
    if max(tgt.values()) > base_qe + 1e-9:
        raise SystemExit(f"thin set {name}: targets above the base QE {base_qe} cannot be emulated")
    base = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{base_point}"))
    tr = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_truth_mc_{base_point}"), columns=["truth"])
    base["truth"] = tr.truth.to_numpy()
    h = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_hits_mc_{base_point}"),
                        columns=M_KEY + ["chankey", "pe", "true_pe", "in_cluster"], filters=[("in_cluster", "==", True)])
    cats = pd.Index(base["_source_file"].astype(str).unique())
    fb = cats.get_indexer(base["_source_file"].astype(str))
    fh = cats.get_indexer(h["_source_file"].astype(str).to_numpy()) if not hasattr(h["_source_file"], "cat") else \
        cats.get_indexer(h["_source_file"].cat.categories.astype(str))[h["_source_file"].cat.codes.to_numpy()]
    mi = pd.MultiIndex.from_arrays([fb, base.eventNumber.to_numpy(), base.clusterTime.to_numpy()])
    cid = mi.get_indexer(pd.MultiIndex.from_arrays([fh, h.eventNumber.to_numpy(), h.clusterTime.to_numpy()]))
    if (cid < 0).any():
        raise SystemExit(f"[ambehits] {int((cid < 0).sum())} cluster hits without a cluster")
    ch = h.chankey.to_numpy(int)
    pe0 = h.pe.to_numpy(float)
    tp = h.true_pe.to_numpy(float)
    del h
    idx = ch - CHANNEL_OFFSET
    f = np.ones(len(ch))
    for g in BASE_TYPES:
        f[lookup[g][idx] > 0] = tgt[g] / base_qe
    n = np.where(tp > 0, np.maximum(np.rint(tp), 1), 0).astype(np.int64)
    k = np.random.default_rng(seed).binomial(n, np.clip(f, 0, 1))
    keep = (n == 0) | (k > 0)
    pe = (pe0 * np.where(n > 0, k / np.maximum(n, 1), 1.0))[keep]
    cid, ch, idx = cid[keep], ch[keep], idx[keep]
    nc = len(base)
    out = base.copy()
    for g in lookup:
        w = lookup[g][idx]
        out["q_" + g] = np.bincount(cid, weights=pe * w, minlength=nc)
        out["n_" + g] = np.bincount(cid, weights=(w > 0).astype(float), minlength=nc).astype(np.int64)
    out["clusterPE"] = np.bincount(cid, weights=pe, minlength=nc)
    nh = np.bincount(cid, minlength=nc)
    tk, inv = np.unique(cid.astype(np.int64) * 10000 + ch, return_inverse=True)
    qt = np.bincount(inv, weights=pe)
    tc = (tk // 10000).astype(np.int64)
    q2 = np.bincount(tc, weights=qt ** 2, minlength=nc)
    q1 = np.bincount(tc, weights=qt, minlength=nc)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["clusterCB"] = np.sqrt(np.clip(q2 / q1 ** 2 - 1.0 / 121.0, 0, None))
    lost = nh < min_hits
    out = out[~lost].reset_index(drop=True)
    path = ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{base_point}_thin_{name}")
    out.to_parquet(path)
    print(f"[ambehits] thin {name}: {nc} -> {len(out)} clusters ({lost.mean():.3%} below {min_hits} hits); "
          f"kept p.e. fraction {k.sum() / max(n.sum(), 1):.4f}; wrote {path}")
    return out


def file_subsets(ctx, blk, n_files, seeds, points=None):
    """Keep n_files MC files per source position (random, per seed): __tune_clusters_mc_<p>_f<n>s<seed>."""
    for p in points or blk["mc_configs"]:
        base = pd.read_parquet(ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{p}"))
        files = base[["label", "_source_file"]].astype({"_source_file": str}).drop_duplicates()
        for sd in seeds:
            rng = np.random.default_rng(sd)
            pick = files.groupby("label", group_keys=False).apply(
                lambda x: x.iloc[rng.choice(len(x), min(n_files, len(x)), replace=False)])
            sub = base[base["_source_file"].astype(str).isin(set(pick["_source_file"]))]
            path = ctx.parquet_path(f"{ctx.run_name}__tune_clusters_mc_{p}_f{n_files}s{sd}")
            sub.to_parquet(path)
            print(f"[ambehits] {p} f{n_files}s{sd}: {len(sub)} clusters, "
                  f"min per position {sub.groupby('label').size().min()}; wrote {path}")


# ----------------------------------------------------------------------------------- Steven comparison
DORAN_REL = {"hamamatsu": 1.25, "watchman": 1.25, "watchboy": 1.0, "lux": 1.0, "etel": 1.0}
DORAN_CLOSURE = ("/exp/annie/app/users/dajana/AmBeNeutronsAnalysis/ambe_output/mctune_closure_b6_uncapped/csv/"
                 "closure_b6_mean_ratios_with_errors.csv")


def _vertex(x, y, reach=0.3):
    """Parabola minimum; NaN when it lies more than `reach` outside the scanned range (monotonic chi2)."""
    x = np.asarray(x, float)
    a, b, _ = np.polyfit(x, np.asarray(y, float), 2)
    v = -b / (2 * a) if a > 0 else np.nan
    return v if x.min() - reach <= v <= x.max() + reach else np.nan


def steven_table(ctx, tag="6187asy-50", qe_ref=1.40, ref_point="qe1p40_ce1"):
    """Per type: Doran's relative factor r_CE / 1.50 (nominal; HM effective = 1.25 / closure uncapped/exact pooled)
    next to ours: charge / hits chi2-parabola optimum, scalar-R at ref_point, occupancy QE; each / qe_ref and
    relative to the mean of watchboy, lux, etel (Doran's 1.0 types)."""
    csv = lambda b: ctx.csv_path(f"{ctx.run_name}__{b}")  # noqa: E731
    ch = pd.read_csv(csv(f"chi2_table_{tag}")).query("row == 'all'")
    vw = pd.read_csv(csv(f"views_{tag}_views_chi2")).query("view == 'hits' and row == 'all'")
    sc = pd.read_csv(csv(f"chi2_mcscale_{tag}")).query("row == 'all' and point == @ref_point")
    occ_p = csv("hits_occupancy")
    occ = pd.read_csv(occ_p).query("level == 'group'").set_index("key").qe_equiv if occ_p.exists() else pd.Series(dtype=float)
    clo = pd.read_csv(DORAN_CLOSURE)
    pooled = clo[clo.comparison == "uncapped/exact"].set_index(["group", "var"])["3 pos pooled"]
    rows = []
    for g in DORAN_REL:
        c = ch[ch.group == g].assign(q=lambda d: d.point.map(point_qe)).sort_values("q")
        h = vw[vw.group == g].assign(q=lambda d: d.point.map(point_qe)).sort_values("q")
        s = sc[sc.group == g].sort_values("mc_scale")
        i = int(np.argmin(s.chi2.to_numpy()))
        j = slice(max(i - 2, 0), min(i + 3, len(s)))
        r = dict(group=g, doran_rel_nominal=DORAN_REL[g],
                 charge_qe_opt=_vertex(c.q, c.chi2), hits_qe_opt=_vertex(h.q, h.chi2),
                 scalar_r_at_ref=_vertex(s.mc_scale.to_numpy()[j], s.chi2.to_numpy()[j]),
                 occupancy_qe=float(occ.get(g, np.nan)))
        if (g, "charge") in pooled.index:
            r["doran_rel_eff_charge"] = DORAN_REL[g] / float(str(pooled[(g, "charge")]).split("±")[0])
            r["doran_rel_eff_hits"] = DORAN_REL[g] / float(str(pooled[(g, "hits")]).split("±")[0])
        rows.append(r)
    df = pd.DataFrame(rows).set_index("group")
    base = ["watchboy", "lux", "etel"]
    for k in ("charge_qe_opt", "hits_qe_opt", "occupancy_qe"):
        df[f"{k}_over_ref"] = df[k] / qe_ref
        df[f"{k}_rel_wb_lux_etel"] = df[k] / df.loc[base, k].mean(skipna=False)
    df["scalar_r_rel_wb_lux_etel"] = df.scalar_r_at_ref / df.loc[base, "scalar_r_at_ref"].mean()
    out = csv("steven_comparison")
    df.reset_index().to_csv(out, index=False)
    print(df.round(3).T.to_string())
    print(f"[ambehits] wrote {out}")


# ---------------------------------------------------------------------------------------------- cli
def cli(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    import matplotlib as mpl
    with mpl.rc_context(STEVEN_RC):
        return _cli(ctx, argv)


def _cli(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune ambehits")
    p.add_argument("--treat-as", nargs="+", metavar="RUN:Y")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--reintegrate", action="store_true")
    p.add_argument("--widths", nargs="+", type=float, default=[20, 30, 40, 60, 100])
    p.add_argument("--occupancy", action="store_true")
    p.add_argument("--spe-variant", choices=["jdata", "jmcnorm", "jmcdatalike", "jboth"])
    p.add_argument("--points", nargs="+", help="MC points (default: all)")
    p.add_argument("--plot-point", default="qe1p40_ce1")
    p.add_argument("--steven-table", action="store_true", help="per-type comparison with Doran's r_CE (CSV inputs only)")
    p.add_argument("--thin", nargs="+", choices=sorted(THIN_SETS),
                   help="per-type QE emulation from qe1p60 hits (true p.e. thinning) -> __tune_clusters_mc_qe1p60_ce1_thin_<set>")
    p.add_argument("--file-subset", type=int, metavar="N", help="keep N MC files per position -> _f<N>s<seed> variants")
    p.add_argument("--subset-seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    a = p.parse_args(list(argv or []))
    blk = _blk(ctx)
    lookup = _lookup(blk)
    groups = blk.get("groups", list(TYPE_GROUPS))
    if a.spe_variant:
        return spe_variant(ctx, blk, lookup, a.spe_variant)
    if a.thin:
        for name in a.thin:
            thin_variant(ctx, blk, lookup, name)
        return
    if a.file_subset:
        return file_subsets(ctx, blk, a.file_subset, a.subset_seeds, a.points)
    if a.steven_table:
        return steven_table(ctx)
    if a.occupancy and not (a.timing or a.reintegrate):
        sets = _load(ctx, blk, parse_treat_as(a.treat_as), a.points, members_only=True)
        return occupancy(ctx, blk, lookup, sets, groups)
    sets = _load(ctx, blk, parse_treat_as(a.treat_as), a.points)
    if a.timing:
        timing(ctx, lookup, sets, groups, a.plot_point, bool(blk.get("dt_band_include_zero")))
    if a.reintegrate:
        reintegrate(ctx, lookup, sets, groups, a.widths)
    if a.occupancy:
        occupancy(ctx, blk, lookup, sets, groups)
