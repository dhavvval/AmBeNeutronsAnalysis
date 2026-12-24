"""
Before/after figures of the MC build-up at one source position (opt-in; reads the step-3 fold inputs and outputs):

    ambe plots overlaysteps --config configs/step3_ambe2v4_bkgnorm.yaml [--focus 5,0]

- clusters per veto-passing MC event: capture clusters only, + the 6256 overlay clusters, + Poisson(mu_ind) with
  mu_ind from forwardfold_params.csv (nominal, the port of the focus position);
- cluster time, charge and hits per MC event: capture clusters only vs all clusters, against the 6256 dummy clusters
  per veto-passing random trigger; lower panel (MC all - MC captures) / 6256.

- the same steps against data (gated veto-passing triggers of the focus runs, false starts F_r x 6264 subtracted):
  shapes normalised to the data in a fixed range, clusters per trigger per trigger / per event;
- BGO charge of the focus port at --ic-heights: source run vs 6264 x alpha_live and vs 6264 x F (forwardfold_dm_icspec).
- clusters per trigger as n = k + j: 6256 random triggers (j), MC true-capture clusters (k), MC with the 6256 hits
  added, + Poisson(mu_ind), data (--accidentals alone redraws only this, from the csv of an earlier run).

- --onoff-off/--onoff-on: data vs the same MC events processed without and with the 6256 hit overlay (ANNIEEvent
  trees): cluster time, charge, hits, charge balance and clusters per trigger (onoff_* figures and csv).

Writes plots/overlay_steps/{mult,time,pe,hits}_steps, datamc_{mult,time,pe,hits}_steps_mcoverdata, icspec_alpha_vs_F
(.png, .pdf) and csv/overlaysteps_{mult,moves,clusters,datamc,datamc_stats,icspec_alpha_vs_F}.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..context import RunContext
from ..efficiency_extraction import forward_fold as ff
from ..efficiency_extraction import forward_fold_datamc as fd

MC_SAMPLE = "setup-A MC (PMTWaveformSim, TimeShift 1074, 6256 hit overlay), veto-passing events"
CLUSTERS = "ToolAnalysis ClusterFinder + merge clusters, 2–67 µs"


def _save(d: Path, fig, name: str, simple: str, detail: str, rect=(0, 0, 1, 1)):
    import matplotlib.pyplot as plt
    from ..plotting import two_titles
    two_titles(fig, simple, detail, rect=rect)
    for ext, kw in (("png", dict(dpi=150)), ("pdf", {})):
        fig.savefig(d / f"{name}.{ext}", **kw)
    plt.close(fig)


def _focus(su: ff.Setup, ctx: RunContext, spec: str) -> dict:
    port, y0 = (float(v) for v in spec.split(","))
    fac = su.fac.assign(group=ff.group_of(su.fac, "port"))
    r = fac[(fac.port == port) & np.isclose(fac.y, y0)]
    if r.empty:
        raise SystemExit(f"[overlaysteps] no source run at port {port:g}, y {y0:g}")
    prm = pd.read_csv(ctx.csv_path("forwardfold_params"))
    nom = prm[prm.variant == "nominal"].set_index("group")
    g = r.group.iloc[0]
    return dict(port=int(port), y=y0, label=su.labels[int(r.run.iloc[0])], group=g,
                runs=" ".join(str(int(v)) for v in r.run), mu=float(nom.mu_ind[g]), mu_err=float(nom.mu_ind_err[g]),
                where=f"Port {int(port)}, y = {y0:+g} cm")


def _fac(su: ff.Setup, f: dict) -> pd.DataFrame:
    if "run_list" in f:
        return su.fac[su.fac.run.isin(f["run_list"])]
    return su.fac[(su.fac.port == f["port"]) & np.isclose(su.fac.y, f["y"])]


def _fs(f: dict) -> tuple:
    """(symbol, file suffix) of the false-start weight: F_rsb_g (default) or alpha (--fs-weight alpha)."""
    return ("α", "_alpha") if f.get("fs_col") == "alpha" else ("F", "")


def multiplicity(su: ff.Setup, f: dict, D: fd.Data) -> tuple:
    q = su.sig[su.sig.label == f["label"]].groupby(["m", "ko"]).w.sum().reset_index()
    w = q.w.to_numpy(float)
    W = w.sum()
    ncap = np.array([int(sum(m)) for m in q.m])
    ko = q.ko.to_numpy(int)
    K = su.K
    h_cap = np.bincount(np.minimum(ncap, K), weights=w, minlength=K + 1) / W
    h_ov = np.bincount(np.minimum(ncap + ko, K), weights=w, minlength=K + 1) / W
    h_mu = ff.fold_poisson(h_ov, f["mu"])
    mult = pd.DataFrame(dict(n=np.arange(K + 1), captures_only=h_cap, plus_overlay=h_ov, plus_overlay_mu=h_mu,
                             events_captures_only=h_cap * W, events_plus_overlay=h_ov * W))
    t, c = D.run(int(su.blk["dummy_run"]))
    t, c = t[~t.is_cosmic], c[~c.is_cosmic]
    nd = np.bincount(np.minimum(t.n.to_numpy(int), K), minlength=K + 1).astype(float)
    p1 = f["mu"] * np.exp(-f["mu"])
    nocap, cap = ncap == 0, ncap > 0
    moves = dict(port=f["port"], y=f["y"], label=f["label"], runs=f["runs"], mc_events=W,
                 events_no_capture_cluster=w[nocap].sum(),
                 no_capture_with_overlay_cluster=w[nocap & (ko > 0)].sum(),
                 events_with_capture_cluster=w[cap].sum(),
                 capture_with_overlay_cluster=w[cap & (ko > 0)].sum(),
                 overlay_clusters_per_event=float((w * ko).sum() / W),
                 frac_events_with_overlay_cluster=float(w[ko > 0].sum() / W),
                 dummy_run=int(su.blk["dummy_run"]), dummy_triggers=int(len(t)),
                 dummy_clusters_per_trigger=float(len(c) / len(t)), dummy_p0=float(nd[0] / nd.sum()),
                 mu_ind=f["mu"], mu_ind_err=f["mu_err"], mu_group=f["group"],
                 mu_moves_0_to_1=float(h_ov[0] * p1), mu_moves_1_to_2=float(h_ov[1] * p1),
                 mu_share_of_n2=float(h_ov[1] * p1 / h_mu[2]),
                 mean_captures_only=float((np.arange(K + 1) * h_cap).sum()),
                 mean_plus_overlay=float((w * (ncap + ko)).sum() / W),
                 mean_plus_overlay_mu=float((w * (ncap + ko)).sum() / W + f["mu"]))
    return mult, moves


def clusters(su: ff.Setup, f: dict, D: fd.Data, M: fd.MC) -> pd.DataFrame:
    mc = M.cf[M.cf.label == f["label"]]
    N = float(M.N[f["label"]])
    t, c = D.run(int(su.blk["dummy_run"]))
    t, c = t[~t.is_cosmic], c[~c.is_cosmic]
    Nd = float(len(t))
    rows = []
    for var in ("time", "pe", "hits"):
        e = fd.EDGES[var]
        hc = fd._hist(fd._vals(mc[mc.cap], var), var)
        ha = fd._hist(fd._vals(mc, var), var)
        hd = fd._hist(fd._vals(c, var), var)
        for i in range(len(e) - 1):
            rows.append(dict(var=var, lo=e[i], hi=e[i + 1], mc_events=N, mc_captures=hc[i], mc_all=ha[i],
                             dummy_triggers=Nd, dummy=hd[i]))
    return pd.DataFrame(rows)


def _mult_axes(ax, x, xlab: str, ylab: str):
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 2.0)
    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.set_xticks(x, ["0", "1", "2", "3", "≥4"][:len(x)], fontsize=13)
    ax.tick_params(labelsize=12)
    ax.set_xlabel(xlab, fontsize=13)
    ax.set_ylabel(ylab, fontsize=13)
    ax.legend(frameon=False, fontsize=12, loc="upper right")


MULT_STYLE = {"captures_only": (fd.PRED_C, "--", 1.8), "plus_overlay": (fd.THIRD_C, "-", 1.4),
              "plus_overlay_mu": (fd.PRED_C, "-", 1.8)}


def figures(d: Path, f: dict, mult: pd.DataFrame, mv: dict, cl: pd.DataFrame):
    import matplotlib.pyplot as plt
    from ..plotting import draw_ratio, main_resid_axes
    ctx_line = f"waveform MC with the 6256 hit overlay, {CLUSTERS}"
    x = mult.n.to_numpy(float)
    e = fd._edges_of(x)
    fig, ax = plt.subplots(figsize=(9.0, 7.0))
    for col, lab in (("captures_only", "true-capture clusters only"), ("plus_overlay", "all clusters (6256 hits added)"),
                     ("plus_overlay_mu", f"+ Poisson(μ_ind = {f['mu']:.4f})")):
        c, ls, lw = MULT_STYLE[col]
        fd._hstep(ax, e, mult[col], None, c, lab, ls=ls, lw=lw)
    _mult_axes(ax, x, "clusters per MC event", "fraction of MC events")
    ax.set_ylim(1e-5, 20.0)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    _save(d, fig, "mult_steps", f"{f['where']}: clusters per MC event, step by step",
          f"{ctx_line}; {int(mv['mc_events'])} veto-passing events")
    for var in ("time", "pe", "hits"):
        q = cl[cl["var"] == var]
        ed = np.concatenate([q.lo.to_numpy(float), [q.hi.iloc[-1]]])
        xc = 0.5 * (ed[1:] + ed[:-1])
        N, Nd = float(q.mc_events.iloc[0]), float(q.dummy_triggers.iloc[0])
        hc, ha, hd = (q[k].to_numpy(float) for k in ("mc_captures", "mc_all", "dummy"))
        fig, am, ar = main_resid_axes(figsize=(9.0, 7.0))
        am, ar = am[0, 0], ar[0, 0]
        fd._hstep(am, ed, hc / N, None, fd.VAR_C, "MC: true-capture clusters only", ls=":")
        fd._hstep(am, ed, ha / N, None, fd.PRED_C, "MC: all clusters (6256 hits added)")
        m = hd > 0
        fd._pts(am, xc[m], hd[m] / Nd, np.sqrt(hd[m]) / Nd, "6256 random triggers")
        am.set_yscale("log")
        am.set_ylabel("clusters per event / trigger")
        am.legend(frameon=False, fontsize=9)
        diff, sdiff = (ha - hc) / N, np.sqrt(np.clip(ha - hc, 0, None)) / N
        draw_ratio(ar, xc, diff, sdiff, hd / Nd, np.sqrt(hd) / Nd, label="added / 6256", color=fd.DATA_C)
        ar.set_xlabel(fd.XLAB[var])
        name = {"time": "cluster time", "pe": "cluster charge", "hits": "hits per cluster"}[var]
        _save(d, fig, f"{var}_steps", f"{f['where']}: what the 6256 overlay adds to the MC, {name}",
              f"{ctx_line}; per MC event ({int(N)}) and per veto-passing 6256 trigger ({int(Nd)})")


SHAPE_RANGE = {"time": (2.0, 66.0), "pe": (5.0, 65.0), "hits": (5.0, 35.0)}


def datamc(su: ff.Setup, f: dict, D: fd.Data, M: fd.MC, mult: pd.DataFrame) -> tuple:
    """Data (gated veto-passing triggers of the focus runs, false starts F_r x 6264 subtracted) against the MC before
    (capture clusters only) and after the overlay (all clusters); clusters per trigger also with Poisson(mu_ind)."""
    fac = _fac(su, f)
    tb, cb = D.gv(su.bkg_run)
    K = su.K
    mc = M.cf[M.cf.label == f["label"]]
    N = float(M.N[f["label"]])
    NA, rows = 0.0, []
    hd, vd = {}, {}
    for var in ("time", "pe", "hits", "mult"):
        hd[var], vd[var] = 0.0, 0.0
    for r in fac.itertuples():
        t, c = D.gv(int(r.run))
        w = float(getattr(r, f.get("fs_col", "F_rsb_g")))
        NA += len(t) - w * len(tb)
        for var in ("time", "pe", "hits"):
            hs, hb = fd._hist(fd._vals(c, var), var), fd._hist(fd._vals(cb, var), var)
            hd[var] = hd[var] + hs - w * hb
            vd[var] = vd[var] + hs + w ** 2 * hb
        ms = np.bincount(np.minimum(t.n.to_numpy(int), K), minlength=K + 1).astype(float)
        mb = np.bincount(np.minimum(tb.n.to_numpy(int), K), minlength=K + 1).astype(float)
        hd["mult"] = hd["mult"] + ms - w * mb
        vd["mult"] = vd["mult"] + ms + w ** 2 * mb
    for var in ("time", "pe", "hits"):
        e = fd.EDGES[var]
        hc = fd._hist(fd._vals(mc[mc.cap], var), var)
        ha = fd._hist(fd._vals(mc, var), var)
        for i in range(len(e) - 1):
            rows.append(dict(var=var, lo=e[i], hi=e[i + 1], data=hd[var][i], data_var=vd[var][i], N_A=NA,
                             mc_captures=hc[i], mc_all=ha[i], mc_events=N))
    for k in range(K + 1):
        rows.append(dict(var="mult", lo=k - 0.5, hi=k + 0.5, data=hd["mult"][k], data_var=vd["mult"][k], N_A=NA,
                         mc_captures=mult.captures_only[k] * N, mc_all=mult.plus_overlay[k] * N,
                         mc_all_mu=mult.plus_overlay_mu[k] * N, mc_events=N))
    dm = pd.DataFrame(rows)
    stats = []
    for var, (lo, hi) in SHAPE_RANGE.items():
        q = dm[dm["var"] == var]
        x = 0.5 * (q.lo + q.hi).to_numpy(float)
        sel = (x >= lo) & (x <= hi)
        d, sd2 = q.data.to_numpy(float)[sel], q.data_var.to_numpy(float)[sel]
        for name in ("mc_captures", "mc_all"):
            m = q[name].to_numpy(float)[sel]
            sc = d.sum() / m.sum()
            chi = float(((d - m * sc) ** 2 / np.where(sd2 + m * sc ** 2 > 0, sd2 + m * sc ** 2, 1.0)).sum())
            stats.append(dict(var=var, lo=lo, hi=hi, sample=name, mean=float((x[sel] * m).sum() / m.sum()),
                              data_mean=float((x[sel] * d).sum() / d.sum()), chi2=chi, ndf=int(sel.sum()) - 1,
                              scale=sc))
    q = dm[dm["var"] == "mult"]
    d, sd2 = q.data.to_numpy(float) / NA, q.data_var.to_numpy(float) / NA ** 2
    for name in ("mc_captures", "mc_all", "mc_all_mu"):
        m = q[name].to_numpy(float) / N
        chi = float(((d - m) ** 2 / np.where(sd2 + m / N > 0, sd2 + m / N, 1.0)).sum())
        stats.append(dict(var="mult", lo=0, hi=K, sample=name, mean=float((np.arange(K + 1) * m).sum()),
                          data_mean=float((np.arange(K + 1) * d).sum()), chi2=chi, ndf=K, scale=1.0))
    return dm, pd.DataFrame(stats)


DM_STYLE = {"mc_captures": (fd.THIRD_C, "--", "MC before: true-capture clusters only"),
            "mc_all": (fd.PRED_C, "-", "MC after: all clusters (6256 hits added)"),
            "mc_all_mu": (fd.PRED_C, "-", "MC after: + overlay + Poisson(μ_ind)")}


def datamc_figures(d: Path, f: dict, dm: pd.DataFrame, st: pd.DataFrame):
    import matplotlib.pyplot as plt
    from ..plotting import draw_ratio, draw_ref_lines, main_resid_axes, ratio_half_width, ratio_values
    sym, sfx = _fs(f)
    data_line = f"data: runs {f['runs']}, AmBe triggers, {sym} × 6264 subtracted; MC: waveform MC with the 6256 hit overlay"
    for var in ("time", "pe", "hits"):
        q = dm[dm["var"] == var]
        lo, hi = SHAPE_RANGE[var]
        ed = np.concatenate([q.lo.to_numpy(float), [q.hi.iloc[-1]]])
        xc = 0.5 * (ed[1:] + ed[:-1])
        sel = (xc >= lo) & (xc <= hi)
        dd, sd = q.data.to_numpy(float), np.sqrt(np.clip(q.data_var.to_numpy(float), 0, None))
        fig, am, ar = main_resid_axes(figsize=(9.0, 7.0))
        am, ar = am[0, 0], ar[0, 0]
        series = []
        for name in ("mc_captures", "mc_all"):
            s = st[(st["var"] == var) & (st["sample"] == name)].iloc[0]
            m = q[name].to_numpy(float) * s.scale
            c, ls, lab = DM_STYLE[name]
            i0, i1 = np.where(sel)[0][[0, -1]]
            fd._hstep(am, ed[i0:i1 + 2], m[i0:i1 + 1], None, c,
                      f"{lab}: mean {s['mean']:.2f}, χ²/ndf {s.chi2:.0f}/{s.ndf}", ls=ls)
            series.append((m[sel], np.sqrt(m[sel] * s.scale), c))
        hw = ratio_half_width([ratio_values(mm, sm, dd[sel], sd[sel]) for mm, sm, _ in series])
        for mm, sm, c in series:
            draw_ratio(ar, xc[sel], mm, sm, dd[sel], sd[sel], label="MC / Data", color=c, half_width=hw)
        draw_ref_lines(ar)
        s0 = st[(st["var"] == var)].iloc[0]
        fd._pts(am, xc[sel], dd[sel], sd[sel], f"data: mean {s0.data_mean:.2f}")
        am.set_ylabel("clusters per bin")
        am.set_ylim(0, am.get_ylim()[1] * 1.25)
        am.legend(frameon=False, fontsize=9)
        ar.set_xlabel(fd.XLAB[var])
        name = {"time": "cluster time", "pe": "cluster charge", "hits": "hits per cluster"}[var]
        _save(d, fig, f"datamc_{var}_steps_mcoverdata{sfx}", f"{f['where']}: {name}, data vs MC before and after the overlay",
              f"{data_line}; MC shape-normalised to the data in {lo:g}–{hi:g}; lower panel = MC / Data")
    q = dm[dm["var"] == "mult"]
    x = 0.5 * (q.lo + q.hi).to_numpy(float)
    NA, N = float(q.N_A.iloc[0]), float(q.mc_events.iloc[0])
    dd, sd = q.data.to_numpy(float) / NA, np.sqrt(np.clip(q.data_var.to_numpy(float), 0, None)) / NA
    for out, lines, final, title, rlab in (
            ("datamc_mult_steps",
             (("mc_captures", "captures_only", "MC: true-capture clusters only"),
              ("mc_all", "plus_overlay", "MC: all clusters (6256 hits added)"),
              ("mc_all_mu", "plus_overlay_mu", "MC: + Poisson(μ_ind)")),
             "mc_all_mu", "clusters per trigger, data vs MC step by step", "MC + Poisson(μ_ind)"),
            ("datamc_mult_overlay",
             (("mc_captures", "captures_only", "MC: true-capture clusters only"),
              ("mc_all", "plus_overlay_mu", "MC: all clusters, 6256 hits added")),
             "mc_all", "clusters per trigger, data vs MC with the 6256 hit overlay", "MC with the 6256 hits")):
        fig, am, ar = main_resid_axes(figsize=(9.0, 7.0), ratio=(3, 1))
        am, ar = am[0, 0], ar[0, 0]
        e = fd._edges_of(x)
        for name, style, lab in lines:
            s = st[(st["var"] == "mult") & (st["sample"] == name)].iloc[0]
            c, ls, lw = MULT_STYLE[style]
            fd._hstep(am, e, q[name].to_numpy(float) / N, None, c, f"{lab} (mean {s['mean']:.3f})", ls=ls, lw=lw)
        m = q[final].to_numpy(float) / N
        draw_ratio(ar, x, m, np.sqrt(m / N), dd, sd, label="MC / Data", color=fd.DATA_C, ms=5, lw=1.0)
        draw_ref_lines(ar)
        am.errorbar(x, dd, sd, fmt="o", ms=5, lw=1.2, capsize=0, color=fd.DATA_C, zorder=3,
                    label=f"data (mean {st[st['var'] == 'mult'].data_mean.iloc[0]:.3f})")
        ar.set_ylabel("MC / Data", fontsize=13)
        ar.tick_params(labelsize=12)
        _mult_axes(am, x, "", "fraction of triggers / events")
        am.set_ylim(1e-5, 20.0)
        am.legend(frameon=False, fontsize=9, loc="upper right")
        am.tick_params(labelbottom=False)
        ar.set_xticks(x, ["0", "1", "2", "3", "≥4"][:len(x)], fontsize=12)
        ar.set_xlabel("clusters per trigger (data) or per event (MC)", fontsize=13)
        _save(d, fig, out + "_mcoverdata" + sfx, f"{f['where']}: {title}",
              f"{data_line}; no normalisation; lower panel = ({rlab}) / Data")


def accidentals(su: ff.Setup, f: dict, D: fd.Data, mult: pd.DataFrame, dm: pd.DataFrame) -> pd.DataFrame:
    """Clusters per trigger as n = k + j: 6256 random triggers (j), MC true-capture clusters (k), their sum, the MC with
    the 6256 hits added (hit overlay), + Poisson(mu_ind), and the data (F x 6264 subtracted)."""
    K = su.K
    t, _ = D.run(int(su.blk["dummy_run"]))
    t = t[~t.is_cosmic]
    j = np.bincount(np.minimum(t.n.to_numpy(int), K), minlength=K + 1).astype(float)
    pj, pk = j / j.sum(), mult.captures_only.to_numpy(float)
    full = np.convolve(pk, pj)
    kj = np.concatenate([full[:K], [full[K:].sum()]])
    q = dm[dm["var"] == "mult"]
    NA = float(q.N_A.iloc[0])
    return pd.DataFrame(dict(n=mult.n, dummy_triggers=j, dummy_frac=pj, dummy_err=np.sqrt(j) / j.sum(),
                             captures_only=pk, k_plus_j=kj, hit_overlay=mult.plus_overlay,
                             hit_overlay_mu=mult.plus_overlay_mu, diff_pp=(mult.plus_overlay - kj) * 100,
                             data_frac=q.data.to_numpy(float) / NA,
                             data_err=np.sqrt(np.clip(q.data_var.to_numpy(float), 0, None)) / NA,
                             mu_ind=f["mu"]))


def accidentals_figure(d: Path, f: dict, acc: pd.DataFrame, mv: dict):
    import matplotlib.pyplot as plt
    x = acc.n.to_numpy(float)
    e = fd._edges_of(x)
    j, pj, pk = acc.dummy_triggers.to_numpy(float), acc.dummy_frac.to_numpy(float), acc.captures_only.to_numpy(float)
    pn, pd_ = acc.hit_overlay_mu.to_numpy(float), acc.data_frac.to_numpy(float)
    ticks = ["0", "1", "2", "3", "≥4"][:len(x)]
    fig, ax = plt.subplots(1, 3, figsize=(16, 6.4), sharey=True)
    ax[0].stairs(pj, e, color="0.35", lw=1.8, baseline=None)
    ax[0].errorbar(x, pj, yerr=acc.dummy_err, fmt="none", color="0.35", lw=1)
    ax[0].set_title(f"6256 random triggers, {int(j.sum()):,}: " + " / ".join(f"{int(v):,}" for v in j), fontsize=11)
    ax[0].set_xlabel("6256 clusters per random trigger, j")
    ax[0].set_ylabel("fraction")
    ax[1].stairs(pk, e, color=fd.PRED_C, lw=1.8, ls="--", baseline=None)
    ax[1].set_title("MC true-capture clusters per event, k: " + " / ".join(f"{v:.3f}" for v in pk[:3]), fontsize=11)
    ax[1].set_xlabel("MC true-capture clusters per event, k")
    ax[2].stairs(acc.hit_overlay, e, color=fd.THIRD_C, lw=1.4, baseline=None, label="MC, 6256 hits added")
    ax[2].stairs(pn, e, color=fd.PRED_C, lw=1.8, baseline=None, label=f"+ Poisson(μ_ind = {f['mu']:.4f})")
    ax[2].errorbar(x, pd_, yerr=acc.data_err, fmt="o", color="k", ms=5, label=f"data, AmBe triggers − {_fs(f)[0]} × 6264")
    ax[2].set_title(f"n = k + j: no cluster {pn[0]:.3f} (data {pd_[0]:.3f}), one {pn[1]:.3f} ({pd_[1]:.3f})",
                    fontsize=11)
    ax[2].set_xlabel("clusters per trigger, n")
    ax[2].legend(frameon=False, fontsize=10, loc="lower left")
    for a in ax:
        a.set_yscale("log")
        a.set_ylim(5e-5, 1.5)
        a.set_xticks(x, ticks)
    _save(d, fig, "accidentals_k_plus_j" + _fs(f)[1], f"{f['where']}: adding the accidentals to the simulation",
          f"6256 (pulser, LAPPD off) veto-passing triggers; MC: waveform MC, {int(mv['mc_events'])} veto-passing "
          f"events; data: runs {f['runs']}; {CLUSTERS}")


def normalisation(su: ff.Setup, f: dict, D: fd.Data, dm: pd.DataFrame) -> pd.DataFrame:
    """Data of the focus runs before (as recorded) and after the false-start subtraction (F_r x 6264 gated veto-passing),
    per bin, with the MC (6256 hits added) rows of overlaysteps_datamc."""
    fac = _fac(su, f)
    tb, cb = D.gv(su.bkg_run)
    K = su.K
    acc = {v: [0.0, 0.0, 0.0] for v in ("time", "pe", "hits", "mult")}
    Nraw = NA = 0.0
    for r in fac.itertuples():
        t, c = D.gv(int(r.run))
        w = float(getattr(r, f.get("fs_col", "F_rsb_g")))
        Nraw += len(t)
        NA += len(t) - w * len(tb)
        for v in ("time", "pe", "hits", "mult"):
            if v == "mult":
                hs = np.bincount(np.minimum(t.n.to_numpy(int), K), minlength=K + 1).astype(float)
                hb = np.bincount(np.minimum(tb.n.to_numpy(int), K), minlength=K + 1).astype(float)
            else:
                hs, hb = fd._hist(fd._vals(c, v), v), fd._hist(fd._vals(cb, v), v)
            acc[v][0] = acc[v][0] + hs
            acc[v][1] = acc[v][1] + w * hb
            acc[v][2] = acc[v][2] + w ** 2 * hb
    rows = []
    for v, (hs, fb, fb2) in acc.items():
        q = dm[dm["var"] == v]
        for i, row in enumerate(q.itertuples()):
            rows.append(dict(var=v, lo=row.lo, hi=row.hi, data_raw=hs[i], bkg_F=fb[i], bkg_F2=fb2[i], N_raw=Nraw, N_A=NA,
                             mc_all=row.mc_all, mc_events=row.mc_events))
    return pd.DataFrame(rows)


def normalisation_figures(d: Path, f: dict, nm: pd.DataFrame):
    from ..plotting import main_resid_axes
    sym, sfx = _fs(f)
    data_line = (f"data: runs {f['runs']}, AmBe triggers, gate + veto; {sym} × 6264 = gated veto-passing 6264 triggers "
                 f"× {sym} per run")
    for v, title in (("mult", "clusters per trigger"), ("time", "cluster time")):
        q = nm[nm["var"] == v]
        ed = np.concatenate([q.lo.to_numpy(float), [q.hi.iloc[-1]]])
        x = 0.5 * (ed[1:] + ed[:-1])
        raw, fb, fb2 = (q[k].to_numpy(float) for k in ("data_raw", "bkg_F", "bkg_F2"))
        Nraw, NA = float(q.N_raw.iloc[0]), float(q.N_A.iloc[0])
        before, after = raw / Nraw, (raw - fb) / NA
        e_b, e_a = np.sqrt(raw) / Nraw, np.sqrt(raw + fb2) / NA
        mc = q.mc_all.to_numpy(float) / float(q.mc_events.iloc[0])
        fig, am, ar = main_resid_axes(figsize=(9.0, 7.0), ratio=(3, 1))
        am, ar = am[0, 0], ar[0, 0]
        if v == "time":
            lo, hi = SHAPE_RANGE["time"]
            sel = (x >= lo) & (x <= hi)
            mc = mc * after[sel].sum() / mc[sel].sum()
            i0, i1 = np.where(sel)[0][[0, -1]]
            fd._hstep(am, ed[i0:i1 + 2], mc[i0:i1 + 1], None, fd.PRED_C, "MC with the 6256 hits (area-normalised)", lw=1.8)
        else:
            sel = np.ones_like(x, bool)
            fd._hstep(am, ed, mc, None, fd.PRED_C, "MC with the 6256 hits (per event)", lw=1.8)
        i0, i1 = np.where(sel)[0][[0, -1]]
        am.stairs(before[i0:i1 + 1], ed[i0:i1 + 2], color="0.55", lw=1.6, baseline=None,
                  label=f"data before: as recorded, {int(Nraw):,} triggers")
        am.errorbar(x[sel], after[sel], e_a[sel], fmt="o", ms=3.5, color=fd.DATA_C, lw=1.0, capsize=0, zorder=3,
                    label=f"data after: − {sym} × 6264, {NA:,.1f} triggers")
        rm = fb / Nraw
        ok = sel & (fb > 0)
        what = "triggers" if v == "mult" else "clusters"
        am.errorbar(x[ok], rm[ok], np.sqrt(fb2[ok]) / Nraw, fmt="s", ms=4, color=fd.THIRD_C, lw=1.0, capsize=0,
                    label=f"removed: {sym} × 6264, {fb.sum():.1f} {what}")
        r = after[sel] / before[sel]
        er = np.sqrt(fb2[sel]) / NA / before[sel]
        ar.errorbar(x[sel], r, er, fmt="o", ms=3.5, color=fd.DATA_C, lw=1.0, capsize=0)
        m = max(0.002, 1.3 * float(np.nanmax(np.abs(r - 1) + er)))
        ar.set_ylim(1 - m, 1 + m)
        ar.set_ylabel("after / before", fontsize=12)
        if v == "mult":
            am.set_yscale("log")
            am.set_ylim(1e-5, 20.0)
            ar.set_xticks(x, ["0", "1", "2", "3", "≥4"][:len(x)])
            ar.set_xlabel("clusters per trigger (data) or per event (MC)", fontsize=13)
            am.set_ylabel("fraction of triggers / events", fontsize=13)
        else:
            am.set_yscale("log")
            am.set_ylim(1e-6, 0.5)
            ar.set_xlabel(fd.XLAB[v], fontsize=13)
            am.set_ylabel("clusters per trigger per bin", fontsize=13)
        am.legend(frameon=False, fontsize=9, loc="upper right")
        _save(d, fig, f"norm_{v}_before_after{sfx}", f"{f['where']}: {title}, data before and after the false-start subtraction",
              f"{data_line}; lower panel = data after / data before")


def convolution_figure(d: Path, f: dict, acc: pd.DataFrame, mv: dict):
    import matplotlib.pyplot as plt
    x = acc.n.to_numpy(float)
    e = fd._edges_of(x)
    j, pj, pk = acc.dummy_triggers.to_numpy(float), acc.dummy_frac.to_numpy(float), acc.captures_only.to_numpy(float)
    kj, pd_ = acc.k_plus_j.to_numpy(float), acc.data_frac.to_numpy(float)
    ticks = ["0", "1", "2", "3", "≥4"][:len(x)]
    fig, ax = plt.subplots(1, 3, figsize=(16, 6.4), sharey=True)
    ax[0].stairs(pj, e, color="0.35", lw=1.8, baseline=None)
    ax[0].errorbar(x, pj, yerr=acc.dummy_err, fmt="none", color="0.35", lw=1)
    ax[0].set_title(f"6256 random triggers, {int(j.sum()):,}: " + " / ".join(f"{int(v):,}" for v in j), fontsize=11)
    ax[0].set_xlabel("6256 clusters per random trigger, j")
    ax[0].set_ylabel("fraction")
    ax[1].stairs(pk, e, color=fd.PRED_C, lw=1.8, ls="--", baseline=None)
    ax[1].set_title("MC true-capture clusters per event, k: " + " / ".join(f"{v:.3f}" for v in pk[:3]), fontsize=11)
    ax[1].set_xlabel("MC true-capture clusters per event, k")
    ax[2].stairs(kj, e, color=fd.PRED_C, lw=1.8, baseline=None, label="P(n) = Σ_k P_MC(k) P_6256(n − k)")
    ax[2].stairs(acc.hit_overlay, e, color=fd.THIRD_C, lw=1.6, ls="--", baseline=None,
                 label="MC with the 6256 hits added")
    ax[2].errorbar(x, pd_, yerr=acc.data_err, fmt="o", color="k", ms=5, label=f"data, AmBe triggers − {_fs(f)[0]} × 6264")
    ax[2].set_title(f"n = k + j: no cluster {kj[0]:.3f} (data {pd_[0]:.3f}), one {kj[1]:.3f} ({pd_[1]:.3f})",
                    fontsize=11)
    ax[2].set_xlabel("clusters per trigger, n")
    ax[2].legend(frameon=False, fontsize=10, loc="lower left")
    for a in ax:
        a.set_yscale("log")
        a.set_ylim(5e-5, 1.5)
        a.set_xticks(x, ticks)
    _save(d, fig, "accidentals_convolution" + _fs(f)[1], f"{f['where']}: adding the detector accidentals to the simulation",
          f"6256 (pulser, LAPPD off) veto-passing triggers; MC: waveform MC, {int(mv['mc_events'])} veto-passing "
          f"events; data: runs {f['runs']}; {CLUSTERS}")


def icspec_figure(ctx: RunContext, d: Path, port: int, ys: tuple):
    from ..plotting import draw_ratio, main_resid_axes
    ic = pd.read_csv(ctx.csv_path("forwardfold_dm_icspec"))
    fig, AM, AR = main_resid_axes(1, len(ys), figsize=(6.4 * len(ys), 6.0))
    rows = []
    for j, y in enumerate(ys):
        q = ic[(ic.port == port) & np.isclose(ic.y, y)].sort_values("lo")
        am, ar = AM[0, j], AR[0, j]
        ed = np.concatenate([q.lo.to_numpy(float), [q.hi.iloc[-1]]])
        xc = 0.5 * (ed[1:] + ed[:-1])
        src = q.source.to_numpy(float)
        Fs, As = float(q.F_sum.iloc[0]), float(q.alpha_sum.iloc[0])
        fd._hstep(am, ed, q.bkg_alpha.to_numpy(float), None, fd.THIRD_C, f"before: 6264 × α_live ({As:.4f})", ls="--")
        fd._hstep(am, ed, q.bkg_F.to_numpy(float), None, fd.PRED_C, f"after: 6264 × F ({Fs:.4f}, gain-matched)")
        m = src > 0
        fd._pts(am, xc[m], src[m], np.sqrt(src[m]), f"source run {q.runs.iloc[0]}")
        am.set_yscale("log")
        am.set_title(f"Port {port}, y = {y:+g} cm, F / α_live = {Fs / As:.3f}", fontsize=10)
        if j == 0:
            am.set_ylabel("triggers per 250 IC")
        am.legend(frameon=False, fontsize=8)
        cos = xc > 3000
        for name, c in (("bkg_alpha", fd.THIRD_C), ("bkg_F", fd.PRED_C)):
            b = q[name].to_numpy(float)
            draw_ratio(ar, xc[cos], src[cos], np.sqrt(src[cos]), b[cos], q[name + "_err"].to_numpy(float)[cos],
                       label="source / 6264", color=c)
            rows.append(dict(port=port, y=y, runs=q.runs.iloc[0], scale=name, F=Fs, alpha=As,
                             source_ic3000=float(src[cos].sum()), pred_ic3000=float(b[cos].sum())))
        ar.set_xlabel("BGO trigger charge IC")
    pd.DataFrame(rows).to_csv(ctx.csv_path("overlaysteps_icspec_alpha_vs_F"), index=False)
    _save(d, fig, "icspec_alpha_vs_F", f"Port {port}: false starts scaled by α_live (before) and by F (after)",
          "every trigger, no cuts; black = source run, dashed = no-source run 6264 × α_live, blue = 6264 × F "
          "(6264 IC × g); lower panel = source / scaled 6264 for IC > 3000 (no source triggers there)")


def _positions(su: ff.Setup) -> list:
    """One entry per MC source position: (port, y of the MC template, runs pooled under it). 6187 (y = -60) shares
    the P3 y = -50 template with 6244, as in the forward fold."""
    by = {}
    for r in su.fac.itertuples():
        by.setdefault(su.labels[int(r.run)], []).append(r)
    out = []
    for rs in by.values():
        ys = [float(r.y) for r in rs if float(r.y) in fd.YS]
        out.append((int(rs[0].port), ys[0] if ys else float(rs[0].y), [int(r.run) for r in rs]))
    return sorted(out)


def allpos(su: ff.Setup, ctx: RunContext, D: fd.Data, M: fd.MC, fs_col: str) -> tuple:
    """datamc() at every source position (runs pooled per MC template), false starts weighted by fs_col."""
    rows, stats = [], []
    for port, y, runs in _positions(su):
        f = _focus(su, ctx, f"{port},{y:g}")
        f.update(run_list=runs, runs=" ".join(map(str, runs)), fs_col=fs_col)
        mult, _ = multiplicity(su, f, D)
        dm, st = datamc(su, f, D, M, mult)
        meta = dict(port=port, y=y, runs=f["runs"], label=f["label"])
        rows.append(dm.assign(**meta))
        stats.append(st.assign(**meta))
        print(f"[overlaysteps] all positions: P{port} y={y:+g} ({f['runs']}) done")
    return pd.concat(rows, ignore_index=True), pd.concat(stats, ignore_index=True)


def allpos_figures(d: Path, dm: pd.DataFrame, st: pd.DataFrame, fs_col: str):
    """5 x 5 grids (rows Port 5, 1, 4, 2, 3; columns y = +100 ... -100, as the datamcclust grids): clusters per
    trigger and cluster time / charge / hits, data minus the false starts against the MC with and without the
    6256 hit overlay. Colours of the datamcclust ClusterFinder + NMS pages."""
    import matplotlib.pyplot as plt
    from ..plotting import METHOD_COLORS
    from .datamc import HEIGHTS, PORTS
    col = METHOD_COLORS.get("clusterfinder_nms", "#4a3aa7")
    sym, sfx = _fs(dict(fs_col=fs_col))
    data_lab = f"data − {sym} × 6264"
    detail = (f"{CLUSTERS}; data: gated veto-passing AmBe triggers of the runs at each position, gated veto-passing "
              f"6264 triggers × {sym} per run subtracted; MC: {MC_SAMPLE}")

    def cells():
        fig, ax = plt.subplots(len(PORTS), len(HEIGHTS), figsize=(22, 16), sharey=False)
        for i, (port, _) in enumerate(PORTS):
            for j, y in enumerate(HEIGHTS):
                yield fig, ax, ax[i, j], port, y

    fig = first = None
    for fig_, ax, a, port, y in cells():
        fig = fig_
        q = dm[(dm["var"] == "mult") & (dm.port == port) & np.isclose(dm.y, y)].sort_values("lo")
        if q.empty:
            a.axis("off")
            continue
        first = a if first is None else first
        x = 0.5 * (q.lo + q.hi).to_numpy(float)
        e = fd._edges_of(x)
        NA, N = float(q.N_A.iloc[0]), float(q.mc_events.iloc[0])
        dd = q.data.to_numpy(float) / NA
        sd = np.sqrt(np.clip(q.data_var.to_numpy(float), 0, None)) / NA
        mc0, mc1 = q.mc_captures.to_numpy(float) / N, q.mc_all.to_numpy(float) / N
        a.stairs(mc0, e, color=col, lw=1.2, ls="--", baseline=None, label="MC: true-capture clusters only")
        a.stairs(mc1, e, color=col, lw=1.8, baseline=None, label="MC: all clusters, 6256 hits added")
        a.errorbar(x, dd, sd, fmt="o", color="k", ms=4, lw=1, capsize=0, label=data_lab)
        a.set_yscale("log")
        a.set_ylim(5e-5, 1.5)
        a.set_xticks(x, ["0", "1", "2", "3", "≥4"][:len(x)])
        a.set_title(f"Port {port}, Y = {y:+.0f} cm: no cluster {dd[0]:.3f} / {mc1[0]:.3f}", fontsize=10)
    h, lab = first.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=12)
    _save(d, fig, f"allpos_mult{sfx}", "Clusters per trigger by source position, data vs MC with the 6256 hit overlay",
          f"{detail}; panel titles: no-cluster fraction, data / MC with the overlay", rect=(0, 0.03, 1, 1))

    for var, logy in (("pe", False), ("time", True), ("hits", False)):
        lo, hi = SHAPE_RANGE[var]
        first = None
        for fig_, ax, a, port, y in cells():
            fig = fig_
            q = dm[(dm["var"] == var) & (dm.port == port) & np.isclose(dm.y, y)].sort_values("lo")
            if q.empty:
                a.axis("off")
                continue
            first = a if first is None else first
            ed = np.concatenate([q.lo.to_numpy(float), [q.hi.iloc[-1]]])
            xc = 0.5 * (ed[1:] + ed[:-1])
            sel = (xc >= lo) & (xc <= hi) if var == "time" else np.ones_like(xc, bool)
            i0, i1 = np.where(sel)[0][[0, -1]]
            s = st[(st["var"] == var) & (st.port == port) & np.isclose(st.y, y)].set_index("sample")
            for name, c, ls, lw, lab in (("mc_captures", "0.45", "--", 1.4, "MC: true-capture clusters only"),
                                         ("mc_all", col, "-", 1.6, "MC: all clusters, 6256 hits added")):
                m = q[name].to_numpy(float) * float(s.scale[name])
                a.stairs(m[i0:i1 + 1], ed[i0:i1 + 2], color=c, ls=ls, lw=lw, baseline=None, label=lab)
            dd = q.data.to_numpy(float)
            sd = np.sqrt(np.clip(q.data_var.to_numpy(float), 0, None))
            a.errorbar(xc[sel], dd[sel], sd[sel], fmt="o", color="k", ms=3, lw=1, capsize=0, label=data_lab)
            if logy:
                a.set_yscale("log")
            a.set_title(f"Port {port}, Y = {y:+.0f} cm: χ²/ndf {s.chi2['mc_captures']:.0f} → "
                        f"{s.chi2['mc_all']:.0f} /{int(s.ndf['mc_all'])}", fontsize=10)
            a.set_xlabel(fd.XLAB[var])
            a.set_ylabel(f"clusters / {ed[1] - ed[0]:g}" + {"pe": " p.e.", "time": " µs", "hits": " hits"}[var])
        h, lab = first.get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=12)
        name = {"time": "cluster time", "pe": "cluster charge", "hits": "hits per cluster"}[var]
        _save(d, fig, f"allpos_{var}{sfx}", f"{name.capitalize()} by source position, data vs MC with the 6256 hit overlay",
              f"{detail}; MC shape-normalised to the data in {lo:g}–{hi:g}; panel titles: χ²/ndf, MC captures only → "
              f"MC with the overlay", rect=(0, 0.03, 1, 1))


ONOFF_VARS = ("time", "pe", "hits", "cb")
CB_EDGES = np.arange(0.0, 1.0 + 0.02, 0.02)
ONOFF_RANGE = {**SHAPE_RANGE, "cb": (0.0, 1.0)}
ONOFF_NAME = {"time": "cluster time", "pe": "cluster charge", "hits": "hits per cluster",
              "cb": "cluster charge balance"}
ONOFF_STYLE = {"mc_off": (fd.THIRD_C, "--", "MC before: no hit overlay"),
               "mc_on": (fd.PRED_C, "-", "MC after: 6256 hit overlay")}


def _oedges(var: str) -> np.ndarray:
    return CB_EDGES if var == "cb" else fd.EDGES[var]


def _ohist(df: pd.DataFrame, var: str) -> np.ndarray:
    if var == "cb":
        return np.histogram(df.clusterCB.to_numpy(float), CB_EDGES)[0].astype(float)
    return fd._hist(fd._vals(df, var), var)


def _paths(specs) -> list:
    import glob
    out = []
    for s in specs:
        m = sorted(glob.glob(s))
        if not m:
            raise SystemExit(f"[overlaysteps onoff] no file matches {s}")
        out += m
    return out


def _mc_tree(paths: list, window: tuple, K: int) -> tuple:
    """Clusters in the window of the veto-passing events of ANNIEEvent trees (production MC veto as
    recluster_index._veto: no cluster before 2 us or above 100 p.e.), clusters per event, events passing, all events."""
    import awkward as ak
    import uproot
    from ..data.selection import CutCriteria
    cc = CutCriteria()
    br = {"clusterTime": "clusterTime", "clusterPE": "clusterPE", "clusterHits": "clusterHits",
          "clusterCB": "clusterChargeBalance"}
    frames, mult, nev, nall = [], np.zeros(K + 1), 0, 0
    for p in paths:
        a = uproot.open(p)["Event"].arrays(list(br.values()))
        keep = ~ak.any((a.clusterTime < cc.cosmic_ct_threshold) | (a.clusterPE > cc.cosmic_pe_threshold), axis=1)
        a = a[keep]
        w = (a.clusterTime >= window[0]) & (a.clusterTime <= window[1])
        mult += np.bincount(np.minimum(ak.to_numpy(ak.sum(w, axis=1)), K), minlength=K + 1)
        frames.append(pd.DataFrame({c: ak.to_numpy(ak.flatten(a[b][w])).astype(float) for c, b in br.items()}))
        nev += int(ak.sum(keep))
        nall += len(keep)
    return pd.concat(frames, ignore_index=True), mult, nev, nall


def _data_cb(su: ff.Setup, D: fd.Data, run: int) -> tuple:
    """Gated veto-passing triggers of a run and their window clusters with the charge balance (same clusters as D.gv)."""
    t, c = D.gv(run)
    lo, hi = su.window
    q = pd.read_parquet(su.dctx.parquet_path(f"{su.dctx.run_name}__random_cfclusters_{run}"),
                        columns=["trigger", "clusterTime", "clusterPE", "clusterHits", "clusterCB"])
    q = q[(q.clusterTime >= lo) & (q.clusterTime <= hi) & q.trigger.isin(t.trigger)]
    if len(q) != len(c) or not np.isclose(q.clusterPE.sum(), c.clusterPE.sum()):
        raise SystemExit(f"[overlaysteps onoff] run {run}: {len(q)} clusters with charge balance vs {len(c)} in the "
                         f"fold sample")
    return t, q


def onoff(su: ff.Setup, f: dict, D: fd.Data, off: list, on: list, label: str) -> tuple:
    """Data (as datamc) against the same MC events processed without and with the 6256 hit overlay."""
    K = su.K
    tb, cbk = _data_cb(su, D, su.bkg_run)
    hd = {v: 0.0 for v in ONOFF_VARS + ("mult",)}
    vd = dict(hd)
    NA = NC = 0.0
    for r in _fac(su, f).itertuples():
        t, c = _data_cb(su, D, int(r.run))
        w = float(getattr(r, f.get("fs_col", "F_rsb_g")))
        NA += len(t) - w * len(tb)
        NC += len(c) - w * len(cbk)
        for var in ONOFF_VARS:
            hs, hb = _ohist(c, var), _ohist(cbk, var)
            hd[var] = hd[var] + hs - w * hb
            vd[var] = vd[var] + hs + w ** 2 * hb
        ms = np.bincount(np.minimum(t.n.to_numpy(int), K), minlength=K + 1).astype(float)
        mb = np.bincount(np.minimum(tb.n.to_numpy(int), K), minlength=K + 1).astype(float)
        hd["mult"] = hd["mult"] + ms - w * mb
        vd["mult"] = vd["mult"] + ms + w ** 2 * mb
    mc = {"mc_off": _mc_tree(off, su.window, K), "mc_on": _mc_tree(on, su.window, K)}
    ev = {k: v[2] for k, v in mc.items()}
    rows = []
    for var in ONOFF_VARS:
        e = _oedges(var)
        h = {k: _ohist(v[0], var) for k, v in mc.items()}
        for i in range(len(e) - 1):
            rows.append(dict(var=var, lo=e[i], hi=e[i + 1], data=hd[var][i], data_var=vd[var][i], N_A=NA,
                             mc_off=h["mc_off"][i], mc_on=h["mc_on"][i], mc_off_events=ev["mc_off"],
                             mc_on_events=ev["mc_on"]))
    for k in range(K + 1):
        rows.append(dict(var="mult", lo=k - 0.5, hi=k + 0.5, data=hd["mult"][k], data_var=vd["mult"][k], N_A=NA,
                         mc_off=mc["mc_off"][1][k], mc_on=mc["mc_on"][1][k], mc_off_events=ev["mc_off"],
                         mc_on_events=ev["mc_on"]))
    dm = pd.DataFrame(rows)
    meta = dict(where=f["where"], runs=f["runs"], fs_col=f.get("fs_col", "F_rsb_g"), mc_label=label,
                mc_off_files=" ".join(Path(p).name for p in off), mc_on_files=" ".join(Path(p).name for p in on))
    stats = []
    for var in ONOFF_VARS:
        lo, hi = ONOFF_RANGE[var]
        q = dm[dm["var"] == var]
        x = 0.5 * (q.lo + q.hi).to_numpy(float)
        sel = (x >= lo) & (x <= hi)
        d, sd2 = q.data.to_numpy(float)[sel], q.data_var.to_numpy(float)[sel]
        for name in ("mc_off", "mc_on"):
            m = q[name].to_numpy(float)[sel]
            sc = d.sum() / m.sum()
            chi = float(((d - m * sc) ** 2 / np.where(sd2 + m * sc ** 2 > 0, sd2 + m * sc ** 2, 1.0)).sum())
            stats.append(dict(var=var, lo=lo, hi=hi, sample=name, mean=float((x[sel] * m).sum() / m.sum()),
                              data_mean=float((x[sel] * d).sum() / d.sum()), chi2=chi, ndf=int(sel.sum()) - 1,
                              scale=sc, clusters=float(len(mc[name][0])), events=ev[name], events_all=mc[name][3],
                              mc_frac_outside=float(1.0 - q[name].sum() / len(mc[name][0])),
                              data_clusters=NC, data_frac_outside=float(1.0 - q.data.sum() / NC), **meta))
    q = dm[dm["var"] == "mult"]
    d, sd2 = q.data.to_numpy(float) / NA, q.data_var.to_numpy(float) / NA ** 2
    for name in ("mc_off", "mc_on"):
        N = float(ev[name])
        m = q[name].to_numpy(float) / N
        chi = float(((d - m) ** 2 / np.where(sd2 + m / N > 0, sd2 + m / N, 1.0)).sum())
        stats.append(dict(var="mult", lo=0, hi=K, sample=name, mean=float((np.arange(K + 1) * m).sum()),
                          data_mean=float((np.arange(K + 1) * d).sum()), chi2=chi, ndf=K, scale=1.0,
                          clusters=float(len(mc[name][0])), events=ev[name], events_all=mc[name][3],
                          mc_frac_outside=0.0, data_clusters=NC, data_frac_outside=0.0, **meta))
    return dm, pd.DataFrame(stats)


def onoff_figures(d: Path, dm: pd.DataFrame, st: pd.DataFrame):
    import matplotlib.pyplot as plt
    from ..plotting import draw_ratio, draw_ref_lines, main_resid_axes, ratio_half_width, ratio_values
    s0 = st.iloc[0]
    sym, sfx = _fs(dict(fs_col=s0["fs_col"]))
    so, sn = (st[st["sample"] == k].iloc[0] for k in ("mc_off", "mc_on"))
    mc_line = (f"MC: {s0['mc_label']}, {s0['mc_off_files']} / {s0['mc_on_files']}: the same events without / with "
               f"DummyTriggerHitsOverlay (6256, Seed 0, TimeOffset 0), waveform MC in the data clock; veto-passing "
               f"events {int(so.events)} / {int(sn.events)} of {int(so.events_all)}; {CLUSTERS}")
    data_line = f"data: runs {s0['runs']}, AmBe triggers, {sym} × 6264 subtracted"
    for var in ONOFF_VARS:
        q = dm[dm["var"] == var]
        lo, hi = ONOFF_RANGE[var]
        ed = np.concatenate([q.lo.to_numpy(float), [q.hi.iloc[-1]]])
        xc = 0.5 * (ed[1:] + ed[:-1])
        sel = (xc >= lo) & (xc <= hi)
        i0, i1 = np.where(sel)[0][[0, -1]]
        dd, sd = q.data.to_numpy(float), np.sqrt(np.clip(q.data_var.to_numpy(float), 0, None))
        fig, am, ar = main_resid_axes(figsize=(9.0, 7.0))
        am, ar = am[0, 0], ar[0, 0]
        series = []
        for name in ("mc_off", "mc_on"):
            s = st[(st["var"] == var) & (st["sample"] == name)].iloc[0]
            m = q[name].to_numpy(float) * s.scale
            c, ls, lab = ONOFF_STYLE[name]
            fd._hstep(am, ed[i0:i1 + 2], m[i0:i1 + 1], None, c,
                      f"{lab}: mean {s['mean']:.2f}, χ²/ndf {s.chi2:.0f}/{s.ndf}", ls=ls)
            series.append((m[sel], np.sqrt(m[sel] * s.scale), c))
        hw = ratio_half_width([ratio_values(mm, sm, dd[sel], sd[sel]) for mm, sm, _ in series])
        for mm, sm, c in series:
            draw_ratio(ar, xc[sel], mm, sm, dd[sel], sd[sel], label="MC / Data", color=c, half_width=hw)
        draw_ref_lines(ar)
        s = st[st["var"] == var].iloc[0]
        fd._pts(am, xc[sel], dd[sel], sd[sel], f"data: mean {s.data_mean:.2f}")
        am.set_ylabel("clusters per bin")
        am.set_ylim(0, am.get_ylim()[1] * 1.25)
        am.legend(frameon=False, fontsize=9)
        ar.set_xlabel(fd.XLAB.get(var, ONOFF_NAME[var]))
        _save(d, fig, f"onoff_{var}_mcoverdata{sfx}", f"{s0['where']}: {ONOFF_NAME[var]}, before and after the 6256 hit overlay",
              f"{data_line}\n{mc_line}\nMC shape-normalised to the data in {lo:g}–{hi:g}; lower panel = MC / Data")
    q = dm[dm["var"] == "mult"]
    x = 0.5 * (q.lo + q.hi).to_numpy(float)
    NA = float(q.N_A.iloc[0])
    dd, sd = q.data.to_numpy(float) / NA, np.sqrt(np.clip(q.data_var.to_numpy(float), 0, None)) / NA
    fig, am, ar = main_resid_axes(figsize=(9.0, 7.0), ratio=(3, 1))
    am, ar = am[0, 0], ar[0, 0]
    e = fd._edges_of(x)
    for name in ("mc_off", "mc_on"):
        s = st[(st["var"] == "mult") & (st["sample"] == name)].iloc[0]
        c, ls, lab = ONOFF_STYLE[name]
        fd._hstep(am, e, q[name].to_numpy(float) / s.events, None, c, f"{lab} (mean {s['mean']:.3f})", ls=ls, lw=1.8)
    m = q.mc_on.to_numpy(float) / sn.events
    draw_ratio(ar, x, m, np.sqrt(m / sn.events), dd, sd, label="MC / Data", color=fd.DATA_C, ms=5, lw=1.0)
    draw_ref_lines(ar)
    am.errorbar(x, dd, sd, fmt="o", ms=5, lw=1.2, capsize=0, color=fd.DATA_C, zorder=3,
                label=f"data (mean {st[st['var'] == 'mult'].data_mean.iloc[0]:.3f})")
    ar.set_ylabel("MC / Data", fontsize=13)
    ar.tick_params(labelsize=12)
    _mult_axes(am, x, "", "fraction of triggers / events")
    am.set_ylim(1e-5, 20.0)
    am.legend(frameon=False, fontsize=9, loc="upper right")
    am.tick_params(labelbottom=False)
    ar.set_xticks(x, ["0", "1", "2", "3", "≥4"][:len(x)], fontsize=12)
    ar.set_xlabel("clusters per trigger (data) or per event (MC)", fontsize=13)
    _save(d, fig, f"onoff_mult_mcoverdata{sfx}", f"{s0['where']}: clusters per trigger, before and after the 6256 hit overlay",
          f"{data_line}\n{mc_line}\nno normalisation; lower panel = (MC after) / Data")


def cli(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe plots overlaysteps")
    p.add_argument("--focus", default="5,0", help="source position as 'port,y' (default 5,0)")
    p.add_argument("--ic-heights", default="0,-100",
                   help="heights of the focus port for the alpha-vs-F BGO charge figure (default 0,-100)")
    p.add_argument("--figures-only", action="store_true",
                   help="redraw every figure from the overlaysteps_*.csv of an earlier run (no data or MC loading)")
    p.add_argument("--accidentals", action="store_true",
                   help="only the n = k + j accidentals figure and csv, from the overlaysteps_* csv of an earlier run "
                        "and the 6256 triggers")
    p.add_argument("--normalisation", action="store_true",
                   help="only the data before / after the false-start subtraction (csv overlaysteps_norm, figures "
                        "norm_{mult,time}_before_after), with the MC rows of an earlier overlaysteps_datamc.csv")
    p.add_argument("--fs-weight", choices=["F", "alpha"], default="F",
                   help="false-start weight of the 6264 subtraction: the frozen F_rsb_g (default) or the live-time "
                        "alpha of the same table; alpha writes only the data-dependent outputs, with suffix _alpha")
    p.add_argument("--all-positions", action="store_true",
                   help="data vs MC (with and without the 6256 overlay) at every source position: csv "
                        "overlaysteps_allpos_{datamc,stats}<sfx>, figures allpos_{mult,pe,time,hits}<sfx>")
    p.add_argument("--onoff-off", nargs="+", metavar="ROOT",
                   help="ANNIEEvent trees (paths or globs) of MC processed without the hit overlay; with --onoff-on: "
                        "data vs the same MC events without / with the overlay at --focus (csv "
                        "overlaysteps_onoff_{datamc,stats}<sfx>, figures onoff_{time,pe,hits,cb,mult}<sfx>)")
    p.add_argument("--onoff-on", nargs="+", metavar="ROOT", help="the same MC events processed with the overlay")
    p.add_argument("--onoff-label", default="", help="MC sample name for the figure context line")
    a = p.parse_args(list(argv) if argv else [])
    from ..plotting import set_style
    set_style()
    d = Path(ctx.plots_dir) / "overlay_steps"
    fs_col = "alpha" if a.fs_weight == "alpha" else "F_rsb_g"
    sfx = _fs(dict(fs_col=fs_col))[1]
    if a.onoff_off or a.onoff_on:
        d.mkdir(parents=True, exist_ok=True)
        if a.figures_only:
            dm = pd.read_csv(ctx.csv_path("overlaysteps_onoff_datamc" + sfx))
            st = pd.read_csv(ctx.csv_path("overlaysteps_onoff_stats" + sfx))
        else:
            if not (a.onoff_off and a.onoff_on):
                raise SystemExit("[overlaysteps] --onoff-off and --onoff-on go together")
            off, on = _paths(a.onoff_off), _paths(a.onoff_on)
            su = ff.setup(ctx)
            f = _focus(su, ctx, a.focus)
            f["fs_col"] = fs_col
            label = a.onoff_label or f"{len(off)} file(s)"
            dm, st = onoff(su, f, fd.Data(su), off, on, label)
            dm.to_csv(ctx.csv_path("overlaysteps_onoff_datamc" + sfx), index=False)
            st.to_csv(ctx.csv_path("overlaysteps_onoff_stats" + sfx), index=False)
        onoff_figures(d, dm, st)
        cols = ["var", "sample", "lo", "hi", "mean", "data_mean", "chi2", "ndf", "scale", "clusters", "events",
                "events_all", "mc_frac_outside", "data_frac_outside"]
        with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
            print(st[cols].to_string(index=False))
        print(f"[overlaysteps] wrote {d}/onoff_*{sfx} and csv/overlaysteps_onoff_*{sfx}.csv")
        return
    if a.all_positions:
        d.mkdir(parents=True, exist_ok=True)
        if a.figures_only:
            dm = pd.read_csv(ctx.csv_path("overlaysteps_allpos_datamc" + sfx))
            st = pd.read_csv(ctx.csv_path("overlaysteps_allpos_stats" + sfx))
        else:
            su = ff.setup(ctx)
            dm, st = allpos(su, ctx, fd.Data(su), fd.MC(su), fs_col)
            dm.to_csv(ctx.csv_path("overlaysteps_allpos_datamc" + sfx), index=False)
            st.to_csv(ctx.csv_path("overlaysteps_allpos_stats" + sfx), index=False)
        allpos_figures(d, dm, st, fs_col)
        print(f"[overlaysteps] wrote {d}/allpos_*{sfx} and csv/overlaysteps_allpos_*{sfx}.csv")
        return
    if a.normalisation:
        su = ff.setup(ctx)
        f = _focus(su, ctx, a.focus)
        f["fs_col"] = fs_col
        nm = normalisation(su, f, fd.Data(su), pd.read_csv(ctx.csv_path("overlaysteps_datamc")))
        nm.to_csv(ctx.csv_path("overlaysteps_norm" + sfx), index=False)
        d.mkdir(parents=True, exist_ok=True)
        normalisation_figures(d, f, nm)
        print(f"[overlaysteps] wrote {d}/norm_*_before_after{sfx} and csv/overlaysteps_norm{sfx}.csv")
        return
    if a.accidentals:
        su = ff.setup(ctx)
        f = _focus(su, ctx, a.focus)
        f["fs_col"] = fs_col
        mv = pd.read_csv(ctx.csv_path("overlaysteps_moves")).iloc[0].to_dict()
        acc = accidentals(su, f, fd.Data(su), pd.read_csv(ctx.csv_path("overlaysteps_mult")),
                          pd.read_csv(ctx.csv_path("overlaysteps_datamc" + sfx)))
        acc.to_csv(ctx.csv_path("overlaysteps_accidentals" + sfx), index=False)
        d.mkdir(parents=True, exist_ok=True)
        accidentals_figure(d, f, acc, mv)
        convolution_figure(d, f, acc, mv)
        with pd.option_context("display.width", 200, "display.float_format", "{:.5f}".format):
            print(acc.to_string(index=False))
        print(f"[overlaysteps] wrote {d}/accidentals_k_plus_j{sfx} and csv/overlaysteps_accidentals{sfx}.csv")
        return
    if a.figures_only:
        mv = pd.read_csv(ctx.csv_path("overlaysteps_moves")).iloc[0].to_dict()
        f = dict(port=int(mv["port"]), y=float(mv["y"]), label=mv["label"], runs=str(mv["runs"]),
                 mu=float(mv["mu_ind"]), mu_err=float(mv["mu_ind_err"]), group=mv["mu_group"],
                 where=f"Port {int(mv['port'])}, y = {float(mv['y']):+g} cm", fs_col=fs_col)
        d.mkdir(parents=True, exist_ok=True)
        if not sfx:
            figures(d, f, pd.read_csv(ctx.csv_path("overlaysteps_mult")), mv,
                    pd.read_csv(ctx.csv_path("overlaysteps_clusters")))
            icspec_figure(ctx, d, f["port"], tuple(float(v) for v in a.ic_heights.split(",")))
        datamc_figures(d, f, pd.read_csv(ctx.csv_path("overlaysteps_datamc" + sfx)),
                       pd.read_csv(ctx.csv_path("overlaysteps_datamc_stats" + sfx)))
        if Path(ctx.csv_path("overlaysteps_accidentals" + sfx)).exists():
            acc = pd.read_csv(ctx.csv_path("overlaysteps_accidentals" + sfx))
            accidentals_figure(d, f, acc, mv)
            convolution_figure(d, f, acc, mv)
        if Path(ctx.csv_path("overlaysteps_norm" + sfx)).exists():
            normalisation_figures(d, f, pd.read_csv(ctx.csv_path("overlaysteps_norm" + sfx)))
        print(f"[overlaysteps] figures redrawn in {d}")
        return
    su = ff.setup(ctx)
    f = _focus(su, ctx, a.focus)
    f["fs_col"] = fs_col
    D = fd.Data(su)
    mult, mv = multiplicity(su, f, D)
    M = fd.MC(su)
    d = Path(ctx.plots_dir) / "overlay_steps"
    d.mkdir(parents=True, exist_ok=True)
    if not sfx:
        cl = clusters(su, f, D, M)
        mult.to_csv(ctx.csv_path("overlaysteps_mult"), index=False)
        pd.DataFrame([mv]).to_csv(ctx.csv_path("overlaysteps_moves"), index=False)
        cl.to_csv(ctx.csv_path("overlaysteps_clusters"), index=False)
        figures(d, f, mult, mv, cl)
    dm, st = datamc(su, f, D, M, mult)
    dm.to_csv(ctx.csv_path("overlaysteps_datamc" + sfx), index=False)
    st.to_csv(ctx.csv_path("overlaysteps_datamc_stats" + sfx), index=False)
    datamc_figures(d, f, dm, st)
    acc = accidentals(su, f, D, mult, dm)
    acc.to_csv(ctx.csv_path("overlaysteps_accidentals" + sfx), index=False)
    accidentals_figure(d, f, acc, mv)
    convolution_figure(d, f, acc, mv)
    nm = normalisation(su, f, D, dm)
    nm.to_csv(ctx.csv_path("overlaysteps_norm" + sfx), index=False)
    normalisation_figures(d, f, nm)
    if not sfx:
        icspec_figure(ctx, d, f["port"], tuple(float(v) for v in a.ic_heights.split(",")))
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(st.to_string(index=False))
    with pd.option_context("display.width", 200, "display.float_format", "{:.5f}".format):
        print(mult.to_string(index=False))
        print(pd.Series(mv).to_string())
    print(f"[overlaysteps] wrote {d} and csv/overlaysteps_*{sfx}.csv")
