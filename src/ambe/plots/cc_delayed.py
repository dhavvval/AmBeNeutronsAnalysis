"""
CCinc delayed window on the waveform-model MC: the true sources of the delayed hits and the delayed
ToolAnalysis ClusterFinder clusters by truth owner, MC only and (optional) with 6256 dummy-trigger hits
overlaid in ToolAnalysis. Reads the `mc capture --truth-unit particle` outputs of each run.

    ambe plots ccdelayed --config configs/cc_neutrino_v3fixnuwf_truthtag.yaml \
        --world-config configs/cc_neutrino_v3fixnuwfworld_truthtag.yaml \
        --ov-config configs/cc_neutrino_v3fixnuwfov_truthtag.yaml \
        --ov-world-config configs/cc_neutrino_v3fixnuwfovworld_truthtag.yaml \
        --tag nuwf_all --windows 2000,10000 --out PRESENTATION_PLOTS/ccinc_wf_delayed

The overlay variant keeps the MC-only CCinc selection (cc_pass of the MC run, same events): its own nhits counts
the overlay hits, so the nhits >= 4 cut would let in dirt events whose interaction puts no light in the tank.

Truth uses [lo, 70 us] (true particles by their median hit time; hits without a true particle by hit time),
clusters use [lo, 67 us] with >= 5 hits (the ClusterFinder MC window ends at 66.5 us).

  ccd_truth.csv         per CCinc event: true particles (>= 1, >= 5 hits) and hits by source class, plus
                        hits with no true particle (MC dark noise, 6256 overlay, untraced)
  ccd_clusters.csv      delayed clusters per CCinc event by truth owner: share, owner hit fraction, hits, overlay hits
  ccd_multiplicity.csv  per CCinc event: true captures (all, >= 5 hits) vs delayed clusters
  ccd_features.csv      delayed clusters by truth owner: hits, PE, charge balance, time (median, 16/84 %) and the
                        fraction passing each neutron definition (late = t >= 10 us; box = AmBe BoxSelection
                        PE <= 100, 0 < CB < 0.45, 2-67 us, >= 5 hits)
  d01-d05 .pdf/.png
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..context import RunContext, load_context
from ..data.selection import BoxSelection
from ..plotting import set_style, two_titles
from .window_compare import KEY, MULT, OWNER_COL, OWNER_LABEL, _inwin, _load, _sel

METHOD = "clusterfinder"
CL_HI = 67000.0
VARIANTS = {"mc": ("MC", "#2a78d6", "o"), "ov": ("MC + 6256 overlay", "#eb6834", "s")}
NOISE = {"mc_darknoise": "MC dark noise", "overlay": "6256 overlay hits", "untraced": "no truth (untraced)"}
SOURCE_ORDER = ["n_capture", "michel", "muon", "n_other", "pion_charged", "pi0", "proton", "em", "other"]
CONTEXT = ("waveform-model MC: PMTWaveformSim -> PhaseIIADCHitFinder -> ClusterFinder 20 ns, >= 5 hits, "
           "time merge 50 ns (EB_BC_TA_pr/full 13cf277); productionv3fix {files}; "
           "CCinc = truth-tag cuts (FV, p_mu 600-1200 MeV/c, cos > 0.8, CC, FSL mu, nhits >= 4 on MC hits; "
           "the overlay variant uses the same events)")


def _noise_hits(ctx: RunContext, ev: pd.DataFrame, lo_min: float) -> pd.DataFrame:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(str(ctx.parquet_path(f"{ctx.run_name}__pulses")))
    cols = [c for c in KEY + ["t", "truth_class", "is_untraced", "is_overlay"] if c in pf.schema_arrow.names]
    parts = []
    for i in range(pf.num_row_groups):
        d = pf.read_row_group(i, columns=cols).to_pandas()
        d = d[d.t >= lo_min]
        ov = d["is_overlay"].to_numpy(int) == 1 if "is_overlay" in d else np.zeros(len(d), bool)
        un = d.is_untraced.to_numpy(int) == 1
        dn = (d.truth_class.to_numpy(int) == 0) & ~un & ~ov
        d = d.assign(cat=np.select([ov, un, dn], ["overlay", "untraced", "mc_darknoise"], "physics"))
        parts.append(d[d.cat != "physics"][KEY + ["t", "cat"]])
    h = pd.concat(parts, ignore_index=True)
    return h.merge(ev[KEY + ["cc_pass", "origin_in_tank"]], on=KEY, how="inner")


def load_variant(ctx: RunContext, world: RunContext, tag: str, lo_min: float, cc_from: Optional[dict] = None) -> dict:
    out = {}
    for smp, c in (("tank", ctx), ("world", world)):
        cl, ob, _ = _load(c, tag, [METHOD])
        ev = pd.read_parquet(c.parquet_path(f"{c.run_name}__truth_event_multiplicity__{tag}_plurality"))
        if cc_from is not None:
            ref = cc_from[smp][2][KEY + ["cc_pass"]]
            cl, ob, ev = (d.drop(columns="cc_pass").merge(ref, on=KEY, how="left").fillna({"cc_pass": 0})
                          for d in (cl, ob, ev))
        out[smp] = (cl, ob, ev, _noise_hits(c, ev, lo_min))
    return out


def truth_table(data: dict, windows: list) -> pd.DataFrame:
    rows = []
    for var, d in data.items():
        for smp, which, slab in MULT:
            cl, ob, ev, nh = d[smp]
            o, h, n_ev = _sel(ob, which), _sel(nh, which), len(_sel(ev, which))
            for lo in windows:
                w = o[_inwin(o.t_med, lo)]
                for oc in [k for k in SOURCE_ORDER if (w.obj_class == k).any()]:
                    g = w[w.obj_class == oc]
                    rows.append(dict(variant=var, selection=which, sample=slab, window_lo_ns=lo, source=oc,
                                     events=n_ev, particles_per_event=len(g) / max(n_ev, 1),
                                     particles5_per_event=int((g.n_hits >= 5).sum()) / max(n_ev, 1),
                                     hits_per_event=g.n_hits.sum() / max(n_ev, 1)))
                hw = h[_inwin(h.t, lo)]
                for cat in NOISE:
                    k = int((hw.cat == cat).sum())
                    if k:
                        rows.append(dict(variant=var, selection=which, sample=slab, window_lo_ns=lo, source=cat,
                                         events=n_ev, particles_per_event=np.nan, particles5_per_event=np.nan,
                                         hits_per_event=k / max(n_ev, 1)))
    return pd.DataFrame(rows)


def cluster_table(data: dict, windows: list) -> pd.DataFrame:
    rows = []
    for var, d in data.items():
        for smp, which, slab in MULT:
            cl, ob, ev, nh = d[smp]
            c, n_ev = _sel(cl, which), len(_sel(ev, which))
            c = c[(c.method == METHOD) & (c.n_hits >= 5)]
            for lo in windows:
                w = c[_inwin(c.t_med, lo, CL_HI)]
                for oc, g in w.groupby("owner_class"):
                    rows.append(dict(variant=var, selection=which, sample=slab, window_lo_ns=lo, owner_class=oc,
                                     events=n_ev, n_clusters=len(g), clusters_per_event=len(g) / max(n_ev, 1),
                                     share=len(g) / max(len(w), 1), owner_hit_frac=g.owner_frac.mean(),
                                     mean_hits=g.n_hits.mean(),
                                     overlay_hit_frac=g.comp_overlay.sum() / max(g.n_hits.sum(), 1)
                                     if "comp_overlay" in g else 0.0))
    return pd.DataFrame(rows)


def multiplicity_table(data: dict) -> pd.DataFrame:
    rows = []
    col = f"n_reco_delayed_{METHOD}"
    for var, d in data.items():
        for smp, which, slab in MULT:
            e = _sel(d[smp][2], which)
            if not len(e):
                continue
            rows.append(dict(variant=var, selection=which, sample=slab, events=len(e),
                             true_captures=e.n_true_captures.mean(), visible_captures_5=e.n_visible_captures_5.mean(),
                             delayed_clusters=e[col].mean(),
                             frac_equal_visible=(e[col] == e.n_visible_captures_5).mean()))
    return pd.DataFrame(rows)


FEATURES = (("n_hits", "hits", np.arange(5, 151, 5)), ("f_pe_total", "cluster PE", np.arange(0, 301, 10)),
            ("f_charge_bal_legacy", "charge balance", np.arange(0, 1.001, 0.04)),
            ("t_med", "median time [µs]", np.arange(2, 67.01, 2.5)))


def _delayed(cl: pd.DataFrame, which: str) -> pd.DataFrame:
    c = _sel(cl, which)
    return c[(c.method == METHOD) & (c.n_hits >= 5) & _inwin(c.t_med, 2000.0, CL_HI)]


def _passes(g: pd.DataFrame) -> dict:
    box = BoxSelection()
    tm = g.t_med.to_numpy(float)
    late = tm >= 10000.0
    inbox = (np.logical_and.reduce(box.cut_masks(g.f_pe_total.to_numpy(float), g.f_charge_bal_legacy.to_numpy(float),
                                                 tm, g.n_hits.to_numpy(int)))
             if "f_pe_total" in g else np.zeros(len(g), bool))
    return dict(pass_late10=late.mean(), pass_box=inbox.mean(), pass_box_late10=(inbox & late).mean())


def feature_table(data: dict) -> pd.DataFrame:
    rows = []
    for var, d in data.items():
        for smp, which, slab in MULT:
            cl, _, ev, _ = d[smp]
            n_ev = len(_sel(ev, which))
            c = _delayed(cl, which)
            for oc in [k for k in SOURCE_ORDER + ["noise"] if (c.owner_class == k).any()]:
                g = c[c.owner_class == oc]
                r = dict(variant=var, selection=which, sample=slab, owner_class=oc, events=n_ev, n_clusters=len(g),
                         clusters_per_event=len(g) / max(n_ev, 1))
                for col, _, _ in FEATURES:
                    if col in g:
                        x = g[col].to_numpy(float) / (1000.0 if col == "t_med" else 1.0)
                        x = x[np.isfinite(x)]
                        q = np.percentile(x, [16, 50, 84]) if len(x) else [np.nan] * 3
                        r.update({f"{col}_p16": q[0], f"{col}_median": q[1], f"{col}_p84": q[2]})
                r.update(_passes(g))
                rows.append(r)
    return pd.DataFrame(rows)


def fig_features(data: dict, out: Path, context: str):
    var = "ov" if "ov" in data else "mc"
    fig, axes = plt.subplots(len(MULT), len(FEATURES), figsize=(4.0 * len(FEATURES), 3.2 * len(MULT)))
    for i, (smp, which, slab) in enumerate(MULT):
        c = _delayed(data[var][smp][0], which)
        for j, (col, xlab, bins) in enumerate(FEATURES):
            ax = axes[i, j]
            if col not in c:
                continue
            for oc in [k for k in SOURCE_ORDER + ["noise"] if (c.owner_class == k).sum() >= 5]:
                x = c[c.owner_class == oc][col].to_numpy(float) / (1000.0 if col == "t_med" else 1.0)
                x = np.clip(x[np.isfinite(x)], bins[0], bins[-1] - 1e-9)
                ax.hist(x, bins, histtype="step", lw=1.5, color=OWNER_COL[oc], density=True,
                        label=f"{OWNER_LABEL[oc]} ({(c.owner_class == oc).sum()})")
            ax.set_xlabel(xlab)
            if j == 0:
                ax.set_ylabel(f"{slab}\nunit area")
                ax.legend(frameon=False, fontsize=7)
    two_titles(fig, f"Delayed ClusterFinder clusters (≥ 5 hits, 2–67 µs) in CCinc events by truth owner, "
               f"{VARIANTS[var][0]}; box = PE ≤ 100, 0 < CB < 0.45", context + "; last bin holds the overflow")
    _save(fig, out, "d05_cluster_features_owner")


def _save(fig, out: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _dot_panels(tab: pd.DataFrame, key: str, val: str, order: list, labels: dict, lo: float, xlabel: str):
    from matplotlib.ticker import NullFormatter
    sels = [m for m in MULT if (tab.selection == m[1]).any()]
    fig, axes = plt.subplots(1, len(sels), figsize=(4.6 * len(sels), 0.42 * len(order) + 1.8), sharey=True,
                             sharex=True)
    y = np.arange(len(order))
    v_all = tab[(tab.window_lo_ns == lo) & (tab[val] > 0)][val]
    x_lo, x_hi = (10 ** np.floor(np.log10(v_all.min())), 10 ** np.ceil(np.log10(v_all.max()))) if len(v_all) else (0.1, 1)
    for ax, (smp, which, slab) in zip(np.atleast_1d(axes), sels):
        d = tab[(tab.selection == which) & (tab.window_lo_ns == lo)]
        for k, (var, (vlab, col, mk)) in enumerate(VARIANTS.items()):
            v = d[d.variant == var].set_index(key)[val]
            x = np.array([v.get(o, np.nan) for o in order], float)
            ok = np.isfinite(x) & (x > 0)
            ax.plot(x[ok], y[ok] + (k - 0.5) * 0.2, mk, color=col, ms=6, ls="none", label=vlab)
        n_ev = int(d.events.max()) if len(d) else 0
        ax.set_xscale("log")
        ax.set_xlim(x_lo, x_hi)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(xlabel)
        ax.set_title(f"{slab} ({n_ev:,} events)", fontsize=10)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(y, [labels.get(o, o) for o in order])
    ax0.invert_yaxis()
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=8, loc="best")
    return fig


def fig_truth(tt: pd.DataFrame, lo: float, out: Path, context: str):
    order = [k for k in SOURCE_ORDER + list(NOISE) if (tt.source == k).any()]
    fig = _dot_panels(tt, "source", "hits_per_event", order, {**OWNER_LABEL, **NOISE}, lo, "hits per CCinc event")
    two_titles(fig, f"Delayed hits ({lo / 1000:g}–70 µs) in CCinc events by true source",
               context + "; a true particle's hits are counted when its median hit time is in the window")
    _save(fig, out, f"d01_truth_sources_{lo / 1000:g}us")


def fig_clusters(ct: pd.DataFrame, lo: float, out: Path, context: str):
    order = [k for k in SOURCE_ORDER + ["noise"] if (ct.owner_class == k).any()]
    fig = _dot_panels(ct, "owner_class", "clusters_per_event", order, OWNER_LABEL, lo, "clusters per CCinc event")
    two_titles(fig, f"Delayed ClusterFinder clusters (≥ 5 hits, {lo / 1000:g}–67 µs) in CCinc events by truth owner",
               context + "; owner = true particle with the most hits in the cluster (exact ToolAnalysis membership); "
               "'noise only' = no hit from a true particle")
    _save(fig, out, f"d02_cluster_owners_{lo / 1000:g}us")


def fig_time(data: dict, out: Path, context: str):
    vars_ = [v for v in VARIANTS if v in data]
    fig, axes = plt.subplots(1, len(vars_), figsize=(5.6 * len(vars_), 4.6), sharey=True)
    tb = np.arange(2.0, 67.01, 1.0)
    for ax, var in zip(np.atleast_1d(axes), vars_):
        cl, ev = data[var]["tank"][0], data[var]["tank"][2]
        c = _sel(cl, "cc")
        n_ev = len(_sel(ev, "cc"))
        c = c[(c.method == METHOD) & (c.n_hits >= 5) & _inwin(c.t_med, 2000.0, CL_HI)]
        for oc in [k for k in SOURCE_ORDER + ["noise"] if (c.owner_class == k).sum() >= 5]:
            h, _ = np.histogram(c[c.owner_class == oc].t_med / 1000, tb)
            k = h > 0
            ax.plot((0.5 * (tb[1:] + tb[:-1]))[k], h[k] / max(n_ev, 1), "o-", ms=2.5, lw=1.1, color=OWNER_COL[oc],
                    label=OWNER_LABEL[oc])
        ax.set_yscale("log")
        ax.set_xlabel("cluster median time [µs]")
        ax.set_title(f"{VARIANTS[var][0]}, tank CCinc ({n_ev:,} events)", fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("clusters per event per µs")
    for ax in np.atleast_1d(axes):
        ax.legend(frameon=False, fontsize=8)
    two_titles(fig, "Delayed ClusterFinder clusters (≥ 5 hits) in tank CCinc events by truth owner", context)
    _save(fig, out, "d03_cluster_time_owner")


def fig_multiplicity(data: dict, out: Path, context: str):
    sels = list(MULT)
    fig, axes = plt.subplots(1, len(sels), figsize=(4.8 * len(sels), 4.2))
    bins = np.arange(-0.5, 8.5, 1.0)
    col = f"n_reco_delayed_{METHOD}"
    for ax, (smp, which, slab) in zip(np.atleast_1d(axes), sels):
        e0 = _sel(data["mc"][smp][2], which)
        ax.hist(e0.n_visible_captures_5.clip(upper=7), bins, histtype="step", lw=1.8, color="black",
                label="true captures, ≥ 5 hits")
        ax.hist(e0.n_true_captures.clip(upper=7), bins, histtype="step", lw=1.2, color="0.55", ls="--",
                label="true captures, all")
        for var, (vlab, c, _) in VARIANTS.items():
            if var in data:
                e = _sel(data[var][smp][2], which)
                ax.hist(e[col].clip(upper=7), bins, histtype="step", lw=1.6, color=c, label=f"clusters, {vlab}")
        ax.set_xticks(range(8), [str(k) for k in range(7)] + ["7+"])
        ax.set_xlabel("per event")
        ax.set_title(f"{slab} ({len(e0):,} events)", fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("events")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    two_titles(fig, "Neutron multiplicity in CCinc events: true captures (2–70 µs) vs delayed clusters (≥ 5 hits, 2–67 µs)",
               context)
    _save(fig, out, "d04_multiplicity")


def run(ctx: RunContext, a) -> Path:
    set_style()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    windows = [float(x) for x in a.windows.split(",")]
    world = load_context(a.world_config)
    nf = lambda c: len(c.inputs.get("root_files", []))  # noqa: E731
    context = CONTEXT.format(files=f"tank {nf(ctx)} files, world {nf(world)} files")
    data = {"mc": load_variant(ctx, world, a.tag, min(windows))}
    if a.ov_config:
        data["ov"] = load_variant(load_context(a.ov_config), load_context(a.ov_world_config), a.tag, min(windows),
                                  cc_from=data["mc"])
        n_mc = {smp: int(_sel(data["mc"][smp][2], "cc").shape[0]) for smp in ("tank", "world")}
        n_ov = {smp: int(_sel(data["ov"][smp][2], "cc").shape[0]) for smp in ("tank", "world")}
        if n_mc != n_ov:
            raise SystemExit(f"[ccdelayed] CCinc events differ between variants after the MC selection: {n_mc} vs {n_ov}")
    tt, ct, mt = truth_table(data, windows), cluster_table(data, windows), multiplicity_table(data)
    tt.to_csv(out / "ccd_truth.csv", index=False)
    ct.to_csv(out / "ccd_clusters.csv", index=False)
    mt.to_csv(out / "ccd_multiplicity.csv", index=False)
    ft = feature_table(data)
    ft.to_csv(out / "ccd_features.csv", index=False)
    for lo in windows:
        fig_truth(tt, lo, out, context)
        fig_clusters(ct, lo, out, context)
    fig_time(data, out, context)
    fig_multiplicity(data, out, context)
    fig_features(data, out, context)
    pd.set_option("display.width", 220)
    print(mt.round(3).to_string(index=False))
    print(f"[ccdelayed] figures and tables in {out}")
    return out


def cli(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe plots ccdelayed")
    p.add_argument("--world-config", required=True)
    p.add_argument("--ov-config", help="tank config of the run with 6256 hits overlaid in ToolAnalysis")
    p.add_argument("--ov-world-config", help="world config of that run")
    p.add_argument("--tag", required=True, help="particle-mode `mc capture` tag, e.g. nuwf_all")
    p.add_argument("--windows", default="2000,10000", help="delayed-window starts in ns")
    p.add_argument("--out", required=True)
    a = p.parse_args(list(argv) if argv else [])
    if bool(a.ov_config) != bool(a.ov_world_config):
        p.error("--ov-config and --ov-world-config go together")
    run(ctx, a)
