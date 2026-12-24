"""BGO tagger waveforms, data vs WCSim tagger MC: IC shape, accepted/rejected IC shape, baseline noise.

ambe plots taggerdatamc --config configs/tagger_ic_datamc_port5center.yaml

MC traces (tagger_wf, mV, 2 ns, 1500 samples) are converted to ADC counts with the data ADC_TO_VOLT,
placed at the data pulse position inside a data-length record of MC-level noise and passed through
the unchanged data function AmBeNeutronProcessing.compute_waveform_features. MC IC is then scaled by one
factor that puts its 4.4 MeV peak on the data peak. Samples are compared as shapes, never mixed.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uproot
from scipy.optimize import curve_fit

from ..data.processor import AmBeNeutronProcessing, WaveformConfig
from ..plotting import save_plot, set_style, two_titles

DATA_LEN = 34992
MC_LEN = 1500
COLOURS = {"gamma44": "C0", "neutron": "C1", "neutron_cone": "C4"}
LABELS = {"gamma44": "MC 4.44 MeV γ (17° cone)", "neutron": "MC AmBe neutrons", "neutron_cone": "MC AmBe neutrons (17° cone)"}
IC_COLOURS = {"gamma44": "C3", "neutron": "C1", "neutron_cone": "C4"}


def _gauss(x, a, mu, s):
    return a * np.exp(-0.5 * ((x - mu) / s) ** 2)


def peak_position(ic, lo, hi, nbins=120, half_width=0.12):
    h, e = np.histogram(ic, bins=nbins, range=(lo, hi))
    c = 0.5 * (e[1:] + e[:-1])
    x0 = c[np.argmax(h)]
    m = (c > x0 * (1 - half_width)) & (c < x0 * (1 + half_width)) & (h > 0)
    p, _ = curve_fit(_gauss, c[m], h[m], p0=(h.max(), x0, x0 * 0.1), sigma=np.sqrt(h[m]))
    return float(p[1]), float(abs(p[2]))


def _first_second_pulse(rec, b, s):
    i = np.flatnonzero(rec[1200:] > 7 + s + b)
    return int(i[0]) + 1200 if i.size else -1


def data_raw_features(proc, raw_dir, runs, files_per_run, noise_win):
    rows = []
    for run in runs:
        files = sorted(glob.glob(f"{raw_dir}/{run}/AmBeWaveforms_{run}_*.root"))[:files_per_run]
        for fn in files:
            with uproot.open(fn) as f:
                for k in f.keys():
                    if not k.startswith("RWM_"):
                        continue
                    h = f[k]
                    v = h.values()
                    if len(v) != DATA_LEN:
                        continue
                    ft = proc.compute_waveform_features(v, h.axes[0].edges())
                    b, s = ft["baseline"], ft["baseline_sigma"]
                    rows.append(dict(run=run, IC=ft["IC_adjusted"], second_pulse=ft["second_pulse"],
                                     second_pulse_sample=_first_second_pulse(v, b, s), peak_amp=float(v.max() - b),
                                     peak_bin=int(np.argmax(v)),
                                     noise_rms=float(np.std(v[noise_win[0]:noise_win[1]]))))
        print(f"data raw {run}: {len(files)} files, {sum(r['run'] == run for r in rows)} waveforms", flush=True)
    return pd.DataFrame(rows)


def mc_features(proc, pattern, cfg, shift, noise_adc, noise_win, rng):
    adc_per_mv = 1.0 / (cfg.ADC_TO_VOLT * 1e3)
    edges = np.arange(DATA_LEN + 1, dtype=float)
    rows, n_events = [], 0
    for fn in sorted(glob.glob(pattern)):
        a = uproot.open(fn)["wcsimT"].arrays(["tagger_wf", "bgo_edep", "tagger_wf_trigger_time"], library="np")
        n_events += len(a["bgo_edep"])
        for wf, e, tt in zip(a["tagger_wf"], a["bgo_edep"], a["tagger_wf_trigger_time"]):
            if len(wf) != MC_LEN:
                continue
            x = np.asarray(wf) * adc_per_mv
            rec = rng.normal(0.0, noise_adc, DATA_LEN)
            rec[shift:shift + MC_LEN] = x
            ft = proc.compute_waveform_features(rec, edges)
            b, s = ft["baseline"], ft["baseline_sigma"]
            rows.append(dict(IC=ft["IC_adjusted"], second_pulse=ft["second_pulse"],
                             second_pulse_sample=_first_second_pulse(rec, b, s), peak_amp=float(x.max() - b),
                             peak_bin=int(np.argmax(x)) + shift, bgo_edep=float(e), trigger_time=float(tt),
                             noise_rms=float(np.std(x[noise_win[0]:noise_win[1]]))))
    return pd.DataFrame(rows), n_events


def _shape(x, edges):
    h, _ = np.histogram(x, bins=edges)
    n = max(h.sum(), 1)
    w = np.diff(edges)
    return h / n / w, np.sqrt(h) / n / w


def _draw(ax, edges, data, mc, log=False):
    c = 0.5 * (edges[1:] + edges[:-1])
    for name, x in mc.items():
        y, _ = _shape(x, edges)
        ax.stairs(y, edges, color=COLOURS[name], label=LABELS[name])
    for lab, x, kw in data:
        y, ey = _shape(x, edges)
        ax.errorbar(c, y, ey, fmt="o", ms=3, lw=1, label=lab, **kw)
    if log:
        ax.set_yscale("log")


def _counts(x, edges, scale=1.0):
    h, _ = np.histogram(x, bins=edges)
    return h * scale, np.sqrt(h) * scale


def ic_plots(ctx):
    """data/processor.py IC format (IC_adjusted, 200 bins over 0-2000, linear + log), MC scaled to the
    data count in the IC window, with (data - MC)/sigma under each panel. Reads the outputs of a full run."""
    from ..plotting import draw_pull, main_resid_axes
    cfg = WaveformConfig()
    lo, hi = cfg.pulse_gamma, cfg.pulse_max
    summ = pd.read_csv(ctx.csv_path("tagger_datamc_summary")).set_index("sample")
    thr = float(summ.loc["mc_gamma44", "threshold_adc"])
    gain = float(summ.loc["mc_gamma44", "gain_to_data"])
    dic = pd.concat([pd.read_parquet(f, columns=["IC_adjusted"]) for p in ctx.inputs["data_features"]
                     for f in sorted(glob.glob(p))], ignore_index=True).IC_adjusted.to_numpy()
    mc = {k: pd.read_parquet(ctx.parquet_path(f"mc_{k}_features")) for k in ctx.inputs["mc"]}
    mc = {k: v.IC_scaled[v.peak_amp >= thr].to_numpy() for k, v in mc.items()}
    edges = np.linspace(0, 2000, 201)
    c = 0.5 * (edges[1:] + edges[:-1])
    d, ed = _counts(dic, edges)
    n_win = ((dic > lo) & (dic < hi)).sum()
    dlab = ctx.extra['tagger']['data_label'].replace(" (", "\n(").rstrip(")") + f", {len(dic):,} waveforms)"
    detail = (f"MC IC × {gain:.3f} (4.4 MeV peak matched), DAQ threshold emulated; "
              f"each MC scaled to the data count in {lo} < IC < {hi}")
    for base, names in (("tagger_ic_datamc_gamma", ["gamma44"]), ("tagger_ic_datamc_gamma_neutron", ["gamma44", "neutron"])):
        fig, am, ar = main_resid_axes(1, 2, figsize=(13, 7))
        for j, log in enumerate((False, True)):
            ax, rx = am[0, j], ar[0, j]
            ax.hist(dic, bins=edges, alpha=0.7, color="blue", label=dlab)
            for k in names:
                x = mc[k]
                s = n_win / max(((x > lo) & (x < hi)).sum(), 1)
                m, em = _counts(x, edges, s)
                ax.stairs(m, edges, color=IC_COLOURS[k], lw=1.4, label=f"{LABELS[k]} ({len(x):,})")
                draw_pull(rx, c, d, ed, m, em, label="(data − MC)/σ", lim=5, color=IC_COLOURS[k], ms=2.5, lw=0.8)
            if log:
                ax.set_yscale("log")
            ax.set_ylabel("Number of Events" + (" (log scale)" if log else ""))
            ax.set_title("IC adjusted values" + (" (log)" if log else ""))
            rx.set_xlabel("IC_adjusted")
        am[0, 0].legend(frameon=False, fontsize=8.5, loc="upper right")
        what = "4.44 MeV γ MC" if len(names) == 1 else "4.44 MeV γ and AmBe neutron MC"
        fig.tight_layout(rect=(0, 0, 1, two_titles(fig, f"BGO IC: data vs {what}", detail)))
        save_plot(fig, ctx, base)


def _ic_chi2(d, ed, m, em, c, lo, hi):
    sel = (c > lo) & (c < hi) & ((ed > 0) | (em > 0))
    s2 = ed[sel] ** 2 + em[sel] ** 2
    return float(np.sum((d[sel] - m[sel]) ** 2 / s2)), int(sel.sum())


def check_plots(ctx):
    """Fairness checks on the saved outputs of a full run: MC IC smeared to the data 4.4 MeV peak width, and MC
    with the gain and the emulated-threshold ratio varied. Same IC format as --icplots, bottom panel MC / Data."""
    from ..plotting import draw_ratio, draw_ref_lines, main_resid_axes
    cfg = WaveformConfig()
    lo, hi = cfg.pulse_gamma, cfg.pulse_max
    ck = ctx.extra["tagger"].get("checks", {})
    rng = np.random.default_rng(int(ck.get("seed", 2026)))
    gains = [float(g) for g in ck.get("gain_variations", [0.98, 1.02])]
    ratios = [float(r) for r in ck.get("threshold_ratios", [0.74, 0.82])]
    chi_lo, chi_hi = ck.get("chi2_range", [400, 2000])
    summ = pd.read_csv(ctx.csv_path("tagger_datamc_summary")).set_index("sample")
    g = summ.loc["mc_gamma44"]
    d_mu, d_sig = float(summ.loc["data_features", "ic_peak"]), float(summ.loc["data_features", "ic_peak_sigma"])
    thr0, gain0, fe_amp = float(g.threshold_adc), float(g.gain_to_data), float(g.peak_amp_fe_median_adc)
    ratio0 = thr0 / fe_amp
    rel_d, rel_m = d_sig / d_mu, float(g.ic_peak_sigma) / float(g.ic_peak)
    extra = float(np.sqrt(max(rel_d ** 2 - rel_m ** 2, 0.0)))
    dic = pd.concat([pd.read_parquet(f, columns=["IC_adjusted"]) for p in ctx.inputs["data_features"]
                     for f in sorted(glob.glob(p))], ignore_index=True).IC_adjusted.to_numpy()
    mc = pd.read_parquet(ctx.parquet_path("mc_gamma44_features"))
    edges = np.linspace(0, 2000, 201)
    c = 0.5 * (edges[1:] + edges[:-1])
    d, ed = _counts(dic, edges)
    n_win = ((dic > lo) & (dic < hi)).sum()
    dlab = ctx.extra['tagger']['data_label'].replace(" (", "\n(").rstrip(")") + f", {len(dic):,} waveforms)"

    def scaled(x):
        s = n_win / max(((x > lo) & (x < hi)).sum(), 1)
        return _counts(x, edges, s)

    def variant(ratio, gain_mult, smear):
        # the smear scales pulse height and IC together, before the threshold (a light-yield fluctuation)
        f = 1.0 + extra * rng.standard_normal(len(mc)) if smear else np.ones(len(mc))
        keep = mc.peak_amp.to_numpy() * f >= ratio * fe_amp
        ic = mc.IC.to_numpy()[keep] * f[keep]
        gain = gain0
        if ratio != ratio0:
            m_mu, _ = peak_position(ic, 0, np.percentile(ic, 99.5))
            gain = d_mu / m_mu
        return ic * gain * gain_mult, gain * gain_mult

    variants = [("nominal", ratio0, 1.0, False, "C3", "-")]
    variants += [(f"smeared +{100 * extra:.1f}%", ratio0, 1.0, True, "C1", "-")]
    variants += [(f"gain × {gm:.2f}", ratio0, gm, False, "0.5", ls) for gm, ls in zip(gains, ("--", ":"))]
    variants += [(f"threshold {r:.2f} × 4.4 MeV pulse", r, 1.0, False, "C1", ls) for r, ls in zip(ratios, ("--", ":"))]
    rows, curves = [], {}
    for name, r, gm, sm, col, ls in variants:
        x, gain = variant(r, gm, sm)
        m, em = scaled(x)
        chi2, nb = _ic_chi2(d, ed, m, em, c, chi_lo, chi_hi)
        mu, sig = peak_position(x, 300, 2000)
        right = (c > 1200) & (c < 2000)
        left = (c > 300) & (c < lo)
        rows.append(dict(variant=name, threshold_ratio=r, gain=gain, extra_rel_smear=extra if sm else 0.0, n_mc=len(x),
                         peak=mu, peak_sigma_over_mean=sig / mu, chi2=chi2, nbins=nb,
                         mc_over_data_1200_2000=m[right].sum() / max(d[right].sum(), 1),
                         mc_over_data_300_700=m[left].sum() / max(d[left].sum(), 1)))
        curves[name] = (m, em, col, ls, len(x))
    rows.insert(0, dict(variant="data", peak=d_mu, peak_sigma_over_mean=rel_d, n_mc=len(dic)))
    out = pd.DataFrame(rows)
    out.to_csv(ctx.csv_path("tagger_ic_checks"), index=False)
    print(out.to_string(), flush=True)

    sets = (("tagger_ic_check_smeared", ["nominal", variants[1][0]],
             f"MC IC × {gain0:.3f}; smeared: pulse height and IC × (1 + {extra:.3f}·N(0,1)) before the threshold, 4.4 MeV core width "
             f"{100 * rel_m:.1f}% → {100 * rel_d:.1f}% (data)"),
            ("tagger_ic_check_syst", ["nominal"] + [v[0] for v in variants[2:]],
             f"nominal: IC × {gain0:.3f}, threshold {ratio0:.3f} × 4.4 MeV pulse; threshold variants refit the gain"))
    for base, names, detail in sets:
        fig, am, ar = main_resid_axes(1, 2, figsize=(13, 7))
        for j, log in enumerate((False, True)):
            ax, rx = am[0, j], ar[0, j]
            ax.hist(dic, bins=edges, alpha=0.7, color="blue", label=dlab)
            for k in names:
                m, em, col, ls, n = curves[k]
                ax.stairs(m, edges, color=col, ls=ls, lw=1.4, label=f"MC 4.44 MeV γ, {k} ({n:,})")
                draw_ratio(rx, c, m, em, d, ed, label="MC / Data", cap=1.0, color=col, ms=2.0)
            draw_ref_lines(rx)
            if log:
                ax.set_yscale("log")
            ax.set_ylabel("Number of Events" + (" (log scale)" if log else ""))
            ax.set_title("IC adjusted values" + (" (log)" if log else ""))
            rx.set_xlabel("IC_adjusted")
        am[0, 0].legend(frameon=False, fontsize=8, loc="upper right")
        title = "BGO IC: MC smeared to the data width" if base.endswith("smeared") else "BGO IC: gain and threshold variations"
        fig.tight_layout(rect=(0, 0, 1, two_titles(fig, title, detail + f"; each MC scaled to the data count in {lo} < IC < {hi}")))
        save_plot(fig, ctx, base)


def _aligned(trace, base_win, grid_ns, ns, frac=0.5, smooth=10):
    # timing point from a boxcar-smoothed copy, so single spikes do not set it; the raw trace is what gets averaged
    y = np.asarray(trace, float)
    y = y - np.median(y[base_win[0]:base_win[1]])
    ys = np.convolve(y, np.ones(smooth) / smooth, mode="same")
    k = int(np.argmax(ys))
    lvl = frac * ys[k]
    i = np.flatnonzero(ys[:k + 1] < lvl)
    if not i.size or ys[k] <= 0:
        return None, None
    i = int(i[-1])
    t0 = (i + (lvl - ys[i]) / (ys[i + 1] - ys[i])) * ns
    yi = np.interp(t0 + grid_ns, np.arange(len(y)) * ns, y, left=np.nan, right=np.nan)
    if np.isnan(yi).any():
        return None, None
    return yi / (np.sum(yi) * (grid_ns[1] - grid_ns[0]) * 1e-3), t0


def average_waveforms(ctx):
    """Average 4.4 MeV BGO waveform, data vs MC (thesis fig. 3.20 style): each trace baseline-subtracted (median of
    the pre-pulse samples), aligned at 50% of its 20 ns-smoothed peak on the rising edge (raw trace interpolated onto a 2 ns grid)
    and scaled to unit area on that grid, then averaged point by point (error = standard error of the mean).
    Same selection in both: (scaled) IC in the 4.4 MeV window, above the (emulated) DAQ threshold, no second pulse
    in the range the MC record covers. Reads the summary and MC feature parquet of a full run."""
    from ..plotting import draw_ratio, draw_ref_lines, main_resid_axes
    cfg = WaveformConfig()
    proc = AmBeNeutronProcessing(cfg)
    ic_lo, ic_hi = cfg.pulse_gamma, cfg.pulse_max
    t = ctx.extra["tagger"]
    av = t.get("avgwf", {})
    ns = cfg.NS_PER_ADC_SAMPLE
    grid = np.arange(*av.get("window_ns", [-100, 2200]), ns, dtype=float)
    n_show = int(av.get("n_individual", 200))
    noise_win = tuple(t.get("noise_samples", [0, 250]))
    summ = pd.read_csv(ctx.csv_path("tagger_datamc_summary")).set_index("sample")
    g = summ.loc["mc_gamma44"]
    thr_mc, gain, shift = float(g.threshold_adc), float(g.gain_to_data), int(g.pulse_shift_samples)
    ratio = thr_mc / float(g.peak_amp_fe_median_adc)
    d_fe_amp = float(summ.loc["data_raw_subset", "peak_amp_fe_median_adc"])
    thr_data = ratio * d_fe_amp
    veto_hi = shift + MC_LEN

    d_tr, d_cross, n_data = [], [], 0
    for run in [int(r) for r in t["runs"]]:
        files = sorted(glob.glob(f"{ctx.inputs['data_raw']}/{run}/AmBeWaveforms_{run}_*.root"))[:int(t.get("raw_files_per_run", 1))]
        for fn in files:
            with uproot.open(fn) as f:
                for k in f.keys():
                    if not k.startswith("RWM_"):
                        continue
                    h = f[k]
                    v = h.values()
                    if len(v) != DATA_LEN:
                        continue
                    n_data += 1
                    ft = proc.compute_waveform_features(v, h.axes[0].edges())
                    b, s = ft["baseline"], ft["baseline_sigma"]
                    sp = _first_second_pulse(v, b, s)
                    if not (ic_lo < ft["IC_adjusted"] < ic_hi) or v.max() - b < thr_data or 0 <= sp < veto_hi:
                        continue
                    y, _ = _aligned(v, noise_win, grid, ns)
                    if y is None:
                        continue
                    d_tr.append(y)
                    yb = v - np.median(v[noise_win[0]:noise_win[1]])
                    d_cross.append(int(np.argmax(yb > thr_data)))
    d_tr = np.asarray(d_tr)

    mcf = pd.read_parquet(ctx.parquet_path("mc_gamma44_features"))
    sel = ((mcf.peak_amp >= thr_mc) & (mcf.IC_scaled > ic_lo) & (mcf.IC_scaled < ic_hi)
           & ~((mcf.second_pulse_sample >= 0) & (mcf.second_pulse_sample < veto_hi))).to_numpy()
    adc_per_mv = 1.0 / (cfg.ADC_TO_VOLT * 1e3)
    m_tr, m_cross, i = [], [], 0
    for fn in sorted(glob.glob(ctx.inputs["mc"]["gamma44"])):
        a = uproot.open(fn)["wcsimT"].arrays(["tagger_wf", "bgo_edep"], library="np")
        for wf, e in zip(a["tagger_wf"], a["bgo_edep"]):
            if len(wf) != MC_LEN:
                continue
            assert abs(float(e) - mcf.bgo_edep.iat[i]) < 1e-9, "MC traces out of step with mc_gamma44_features"
            if sel[i]:
                x = np.asarray(wf) * adc_per_mv
                y, _ = _aligned(x, noise_win, grid, ns)
                if y is not None:
                    m_tr.append(y)
                    m_cross.append(int(np.argmax(x - np.median(x[noise_win[0]:noise_win[1]]) > thr_mc)))
            i += 1
    assert i == len(mcf)
    m_tr = np.asarray(m_tr)

    def stats(tr):
        return tr.mean(0), tr.std(0, ddof=1) / np.sqrt(len(tr))

    (dm, ds), (mm, ms) = stats(d_tr), stats(m_tr)
    pd.DataFrame(dict(t_ns=grid, data_mean=dm, data_sem=ds, mc_mean=mm, mc_sem=ms)).to_csv(
        ctx.csv_path("tagger_avg_waveform"), index=False)

    def shape_numbers(y, tr):
        k = int(np.argmax(y))

        def cross(f):
            j = int(np.argmax(y[:k + 1] >= f * y[k]))
            return grid[j - 1] + (f * y[k] - y[j - 1]) / (y[j] - y[j - 1]) * (grid[j] - grid[j - 1])
        r10, r90 = cross(0.1), cross(0.9)
        above = grid[y >= 0.5 * y[k]]
        fit = (grid > 150) & (grid < 1500) & (y > 0)
        slope = np.polyfit(grid[fit], np.log(y[fit]), 1)[0]
        return dict(n=len(tr), peak_time_ns=grid[k], rise_10_90_ns=r90 - r10, fwhm_ns=above.max() - above.min(),
                    decay_tau_150_1500_ns=-1.0 / slope, area_frac_after_500ns=y[grid > 500].sum() / y.sum(),
                    area_frac_after_1000ns=y[grid > 1000].sum() / y.sum())

    srows = [dict(sample="data", **shape_numbers(dm, d_tr), n_waveforms_read=n_data, threshold_adc=thr_data,
                  trigger_cross_sample_median=float(np.median(d_cross)),
                  pretrigger_ns=float(np.median(d_cross)) * ns, record_ns=DATA_LEN * ns),
             dict(sample="mc_gamma44", **shape_numbers(mm, m_tr), n_waveforms_read=len(mcf), threshold_adc=thr_mc,
                  trigger_cross_sample_median=float(np.median(m_cross)),
                  pretrigger_ns=float(np.median(m_cross)) * ns, record_ns=MC_LEN * ns)]
    sdf = pd.DataFrame(srows)
    sdf.to_csv(ctx.csv_path("tagger_avg_waveform_summary"), index=False)
    print(sdf.T.to_string(), flush=True)

    rng = np.random.default_rng(int(t.get("seed", 12345)))
    sel_txt = f"{ic_lo} < IC < {ic_hi}, above the DAQ threshold ({ratio:.3f} × 4.4 MeV pulse), no second pulse"
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, tr, mean, lab in ((axs[0], d_tr, dm, ctx.extra['tagger']['data_label']),
                              (axs[1], m_tr, mm, "MC 4.44 MeV γ (17° cone), WCSim tagger waveform")):
        for j in rng.choice(len(tr), min(n_show, len(tr)), replace=False):
            ax.plot(grid, tr[j], color="0.75", lw=0.4)
        ax.plot(grid, mean, color="red", lw=1.6, label=f"average of {len(tr):,}")
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("time from 50% of the smoothed rising edge (ns)")
        ax.legend(frameon=False)
    axs[0].set_ylabel("amplitude / pulse area (1/µs)")
    fig.tight_layout(rect=(0, 0, 1, two_titles(fig, "BGO 4.4 MeV waveforms: individual and average",
                                               f"{n_show} random traces drawn per panel; {sel_txt}")))
    save_plot(fig, ctx, "tagger_avg_waveform_individual")

    fig, am, ar = main_resid_axes(1, 2, figsize=(13, 7))
    for j, log in enumerate((False, True)):
        ax, rx = am[0, j], ar[0, j]
        ax.fill_between(grid, dm - ds, dm + ds, color="k", alpha=0.25, lw=0)
        ax.plot(grid, dm, color="k", lw=1.2, label=f"data average ({len(d_tr):,})")
        ax.fill_between(grid, mm - ms, mm + ms, color="C3", alpha=0.25, lw=0)
        ax.plot(grid, mm, color="C3", lw=1.2, label=f"MC average ({len(m_tr):,})")
        draw_ratio(rx, grid, mm, ms, dm, ds, label="MC / Data", cap=1.0, ms=1.0, lw=0.5, color="C3")
        draw_ref_lines(rx)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(max(1e-4 * dm.max(), 1e-6), 2 * dm.max())
        ax.set_ylabel("amplitude / pulse area (1/µs)" + (" (log)" if log else ""))
        rx.set_xlabel("time from 50% of the smoothed rising edge (ns)")
    am[0, 0].legend(frameon=False)
    fig.tight_layout(rect=(0, 0, 1, two_titles(fig, "BGO average 4.4 MeV waveform: data vs MC",
                                               f"{ctx.extra['tagger']['data_label']} vs WCSim tagger MC; {sel_txt}; "
                                               "unit area per trace, band = standard error")))
    save_plot(fig, ctx, "tagger_avg_waveform_datamc")


def _block_baseline(v, block):
    n = len(v) // block
    med = np.median(np.asarray(v[:n * block], float).reshape(n, block), axis=1)
    return np.interp(np.arange(len(v)), (np.arange(n) + 0.5) * block, med)


def _isolated_pulses(x, cut, start, stop, p):
    """Local maxima of x[start:stop] above cut that are the maximum of their window [k-w_lo, k+w_hi] and have no
    other sample above cut within iso samples outside it. Charge = sum over the window minus the mean of the
    pre-pulse samples [k-pre, k-w_lo) (a median of integer ADC values is biased by up to 0.5 ADC)."""
    w_lo, w_hi, iso, pre = p["w_lo"], p["w_hi"], p["iso"], p["pre"]
    seg = x[start:stop]
    cand = np.flatnonzero((seg[1:-1] > cut) & (seg[1:-1] >= seg[:-2]) & (seg[1:-1] > seg[2:])) + 1 + start
    out = []
    for k in cand:
        if k - max(iso, pre) < 0 or k + iso >= len(x):
            continue
        win = x[k - w_lo:k + w_hi + 1]
        if x[k] < win.max() or (x[k - iso:k - w_lo] > cut).any() or (x[k + w_hi + 1:k + iso + 1] > cut).any():
            continue
        b = float(np.mean(x[k - pre:k - w_lo]))
        out.append((int(k), float(x[k] - b), float(np.sum(win - b))))
    return out


def _ff_predict(inj, mu, sig, f2, edges):
    """Reconstructed-charge spectrum shape (per found pulse) predicted for a true SPE charge distribution
    Gauss(mu, sig) (+ f2 x Gauss(2 mu, sqrt(2) sig)), by reweighting injected pulses (uniform true charge)."""
    qt, qr, found = inj
    g = lambda m, s: np.exp(-0.5 * ((qt - m) / s) ** 2) / s
    w = (1 - f2) * g(mu, sig) + f2 * g(2 * mu, np.sqrt(2) * sig)
    h, _ = np.histogram(qr[found], edges, weights=w[found])
    return h / max(w.sum(), 1e-12), w[found].sum() / max(w.sum(), 1e-12)


def _ff_fit(excess, var, inj, edges, x0):
    """chi2 fit of an excess spectrum (data pos - neg) with N x _ff_predict(mu, sig, f2)."""
    from scipy.optimize import minimize
    sel = var > 0

    def chi2(q):
        N, mu, sig, f2 = q
        if N <= 0 or mu <= 1 or sig <= 0.5 or not 0 <= f2 < 0.6:
            return 1e30
        pred, _ = _ff_predict(inj, mu, sig, f2, edges)
        return float(np.sum((excess[sel] - N * pred[sel]) ** 2 / var[sel]))
    r = minimize(chi2, x0, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-4, fatol=1e-4))
    r = minimize(chi2, r.x, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-5, fatol=1e-5))
    p = r.x
    err = np.full(4, np.nan)
    try:
        eps = np.maximum(np.abs(p) * 1e-3, 1e-4)
        H = np.zeros((4, 4))
        for i in range(4):
            for j in range(4):
                a = [p.copy() for _ in range(4)]
                a[0][i] += eps[i]; a[0][j] += eps[j]; a[1][i] += eps[i]; a[1][j] -= eps[j]
                a[2][i] -= eps[i]; a[2][j] += eps[j]; a[3][i] -= eps[i]; a[3][j] -= eps[j]
                H[i, j] = (chi2(a[0]) - chi2(a[1]) - chi2(a[2]) + chi2(a[3])) / (4 * eps[i] * eps[j])
        err = np.sqrt(np.abs(np.diag(np.linalg.inv(0.5 * H))))
    except np.linalg.LinAlgError:
        pass
    return p, err, float(r.fun), int(sel.sum() - 4)


def spe_study(ctx):
    """Single-photoelectron (SPE) charge of the tagger PMT from the AmBe records themselves, and the number of PE in
    the 4.4 MeV IC peak.
    1. Pulse finding in the quiet part of each record (after the BGO light has died away) on the trace and on the
       inverted trace: SPE pulses are positive only, so the inverted trace measures the noise; excess = pos - neg.
    2. SPE template (thesis ch. 3 method) from clean pulses (> thr_template sigma, charge within +-50% of the excess
       mode), aligned at 50% of the rising edge, interpolated and averaged.
    3. Injection: the template with uniform known charge into random dark-region segments of the same records, run
       through the same finder -> threshold efficiency and charge response.
    4. Forward-fold fit of the excess spectrum at each threshold: Gauss(mu, sigma) (+ 2 PE) through the injection
       response. mu must not depend on the threshold. Closure: the same fit on an injected pseudo-data set of known mu.
    5. PE in the 4.4 MeV IC peak = IC peak / SPE charge (x 2/50); the same estimator on MC vs the true tagger_npe."""
    cfg = WaveformConfig()
    ns = cfg.NS_PER_ADC_SAMPLE
    t = ctx.extra["tagger"]
    sp = t.get("spe", {})
    rng = np.random.default_rng(int(sp.get("seed", t.get("seed", 12345))))
    p = dict(w_lo=int(sp.get("w_lo", 4)), w_hi=int(sp.get("w_hi", 10)), iso=int(sp.get("iso", 40)), pre=int(sp.get("pre", 20)))
    block = int(sp.get("baseline_block", 256))
    dark0, dark1 = int(sp.get("dark_start_sample", 2500)), DATA_LEN - 50
    thr_fit = [float(v) for v in sp.get("thr_fit", [5.0, 6.0, 7.0])]
    thr_tmpl = float(sp.get("thr_template", 7.0))
    thr_nom = float(sp.get("thr_sigma", 6.0))
    n_files = int(sp.get("files_per_run", t.get("raw_files_per_run", 1)))
    q_edges = np.arange(*sp.get("q_bins", [-20, 200, 4]), dtype=float)
    thr_min = min(thr_fit)
    n_seg_keep = int(sp.get("n_noise_segments", 20000))
    seg_len = 2 * p["iso"] + 200

    longs = [int(v) for v in sp.get("long_windows_samples", [50, 100, 150])]
    rows, snips, segs, sigmas, rand, n_rec = [], [], [], [], [], 0

    def sums(x, k):
        c0 = np.cumsum(x[k - p["w_lo"]:k + max(longs) + 1])
        return [float(c0[p["w_lo"] + p["w_hi"]])] + [float(c0[p["w_lo"] + L]) for L in longs]
    for run in [int(r) for r in t["runs"]]:
        files = sorted(glob.glob(f"{ctx.inputs['data_raw']}/{run}/AmBeWaveforms_{run}_*.root"))[:n_files]
        for fn in files:
            with uproot.open(fn) as f:
                for key in f.keys():
                    if not key.startswith("RWM_"):
                        continue
                    v = f[key].values()
                    if len(v) != DATA_LEN:
                        continue
                    x = np.asarray(v, float) - _block_baseline(v, block)
                    d = x[dark0:dark1]
                    s = float(1.4826 * np.median(np.abs(d - np.median(d))))
                    sigmas.append(s)
                    for pol, xx in (("pos", x), ("neg", -x)):
                        for k, amp, q in _isolated_pulses(xx, thr_min * s, dark0, dark1, p):
                            j = -1
                            if amp > (thr_tmpl - 1) * s and len(snips) < 150000 and k + 60 <= len(x):
                                j = len(snips)
                                snips.append(xx[k - 20:k + 60] - np.mean(xx[k - p["pre"]:k - p["w_lo"]]))
                            lw = sums(x, k) if pol == "pos" and k + max(longs) < dark1 else [np.nan] * (1 + len(longs))
                            rows.append(dict(run=run, record=n_rec, pol=pol, sample=k, amp=amp, q=q, sigma=s,
                                             amp_over_sigma=amp / s, snip=j, q_win_block=lw[0],
                                             **{f"q_long{L}_block": v for L, v in zip(longs, lw[1:])}))
                    for _ in range(5):
                        rand.append(sums(x, int(rng.integers(dark0 + p["w_lo"], dark1 - max(longs) - 1))))
                    if len(segs) < n_seg_keep:
                        j0 = int(rng.integers(dark0, dark1 - seg_len))
                        segs.append((x[j0:j0 + seg_len].copy(), s))
                    n_rec += 1
        print(f"SPE run {run}: {len(files)} files, {n_rec} records, {len(rows)} pulses (both polarities)", flush=True)
    pul = pd.DataFrame(rows)
    pul.to_parquet(ctx.parquet_path("tagger_spe_pulses"), index=False)
    snips = np.asarray(snips)
    c = 0.5 * (q_edges[1:] + q_edges[:-1])

    def excess(thr):
        a = pul[pul.amp_over_sigma > thr]
        hp, _ = np.histogram(a.q[a.pol == "pos"], q_edges)
        hn, _ = np.histogram(a.q[a.pol == "neg"], q_edges)
        return hp - hn, (hp + hn).astype(float), int(hp.sum()), int(hn.sum())

    ex_t, _, _, _ = excess(thr_tmpl)
    sm = np.convolve(ex_t, np.ones(3) / 3, mode="same")
    q_mode = float(c[int(np.argmax(np.where(c > 0, sm, -1)))])

    # template
    tg = np.arange(-10.0, 100.0, 0.5)

    def template(thr, pol="pos", qwin=True):
        ps = pul[(pul.snip >= 0) & (pul.pol == pol) & (pul.amp_over_sigma > thr)]
        if qwin:
            ps = ps[(ps.q > 0.5 * q_mode) & (ps.q < 1.5 * q_mode)]
        tr = []
        for y in snips[ps.snip.to_numpy()]:
            k = int(np.argmax(y[15:30])) + 15
            lvl = 0.5 * y[k]
            i = np.flatnonzero(y[:k + 1] < lvl)
            if not i.size:
                continue
            i = int(i[-1])
            t50 = (i + (lvl - y[i]) / (y[i + 1] - y[i]) - 20) * ns
            yi = np.interp(t50 + tg, (np.arange(80) - 20) * ns, y, left=np.nan, right=np.nan)
            if not np.isnan(yi).any():
                tr.append(yi)
        return np.asarray(tr)
    tr = template(thr_tmpl)
    tmean, tsem = tr.mean(0), tr.std(0, ddof=1) / np.sqrt(len(tr))
    tr_lo = template(thr_tmpl - 1)
    norm = lambda y: y / y.sum()
    tmpl_shape_diff = float(np.abs(norm(tr_lo.mean(0)) - norm(tmean)).sum() / 2)
    pd.DataFrame(dict(t_ns=tg, mean_adc=tmean, sem_adc=tsem, mean_adc_thr_minus1=tr_lo.mean(0))).to_csv(
        ctx.csv_path("tagger_spe_template"), index=False)
    # charge of an SPE beyond the fit window, as the IC sees it: long-window sums with the block baseline (not
    # tied to the pulse selection), minus the same sums at random positions, relative to the window sum
    rand = np.asarray(rand)
    ps = pul[(pul.pol == "pos") & (pul.amp_over_sigma > thr_nom) & pul.q_win_block.notna()]
    rw = ps.q_win_block.mean() - rand[:, 0].mean()
    long_rows = []
    for n, L in enumerate(longs):
        num = ps[f"q_long{L}_block"].to_numpy() - rand[:, 1 + n].mean()
        err = np.sqrt(ps[f"q_long{L}_block"].var() / len(ps) + rand[:, 1 + n].var() / len(rand))
        long_rows.append(dict(window_samples_after_peak=L, window_ns=L * ns, ratio_long_over_fitwindow=num.mean() / rw,
                              ratio_err=err / rw, n_pulses=len(ps), n_random=len(rand)))
    longdf = pd.DataFrame(long_rows)
    longdf.to_csv(ctx.csv_path("tagger_spe_long_window"), index=False)
    r_full = float(longdf.ratio_long_over_fitwindow.iloc[-1])
    pos = tmean > 0.5 * tmean.max()
    tmpl_fwhm = float(tg[pos].max() - tg[pos].min())

    # injection into random dark-region segments
    kern = np.clip(tmean, 0, None)
    q_hi = float(sp.get("inject_q_max_over_mode", 4.0)) * q_mode
    n_inj = int(sp.get("n_inject", 80000))

    def inject_run(thr, qt):
        qr = np.full(len(qt), np.nan)
        for n, q0 in enumerate(qt):
            seg, s = segs[int(rng.integers(len(segs)))]
            jj = np.arange(len(seg))
            y = np.interp((jj - 100) * ns - rng.uniform(0, ns), tg, kern, left=0.0, right=0.0)
            kk = int(np.argmax(y))
            qw = float(np.sum(y[kk - p["w_lo"]:kk + p["w_hi"] + 1] - np.mean(y[kk - p["pre"]:kk - p["w_lo"]])))
            xs = seg + q0 * y / max(qw, 1e-12)
            hit = [r for r in _isolated_pulses(xs, thr * s, 60, len(xs) - p["iso"] - 1, p) if abs(r[0] - 100) <= 6]
            if hit:
                qr[n] = hit[0][2]
        return qr
    qt = rng.uniform(0.0, q_hi, n_inj)
    inj = {thr: (qt, np.nan_to_num(inject_run(thr, qt), nan=-1e9), None) for thr in thr_fit}
    inj = {thr: (qt, v[1], v[1] > -1e8) for thr, v in inj.items()}
    eb = np.linspace(0, q_hi, 21)
    ebin = np.clip(np.digitize(qt, eb) - 1, 0, len(eb) - 2)
    eff_rows = []
    for thr in thr_fit:
        fnd = inj[thr][2]
        for i in range(len(eb) - 1):
            m = ebin == i
            eff_rows.append(dict(thr_sigma=thr, q_lo=eb[i], q_hi=eb[i + 1], efficiency=fnd[m].mean(),
                                 q_reco_over_true=np.median(inj[thr][1][m & fnd] / qt[m & fnd]) if (m & fnd).any() else np.nan))
    eff = pd.DataFrame(eff_rows)
    eff.to_csv(ctx.csv_path("tagger_spe_injection_efficiency"), index=False)

    # closure: pseudo-data of known (mu, sigma) from one half of a fresh injection, fitted with the other half's response
    mu_c, sig_c = q_mode, 0.4 * q_mode
    clo = []
    for thr in thr_fit:
        qt_b = np.clip(rng.normal(mu_c, sig_c, n_inj // 2), 0.0, None)
        qr_b = inject_run(thr, qt_b)
        hb, _ = np.histogram(qr_b[~np.isnan(qr_b)], q_edges)
        pc, ec, x2, nd = _ff_fit(hb.astype(float), np.maximum(hb, 1).astype(float), inj[thr], q_edges,
                                 [hb.sum(), q_mode, 0.4 * q_mode, 0.02])
        clo.append(dict(thr_sigma=thr, mu_true=mu_c, sigma_true=sig_c, mu_fit=pc[1], mu_err=ec[1], sigma_fit=pc[2],
                        mu_fit_over_true=pc[1] / mu_c, chi2=x2, ndf=nd))
    clo = pd.DataFrame(clo)
    clo.to_csv(ctx.csv_path("tagger_spe_closure"), index=False)

    fit_rows, spectra = [], {}
    for thr in thr_fit:
        ex, var, npos, nneg = excess(thr)
        pf, ef, x2, nd = _ff_fit(ex.astype(float), var, inj[thr], q_edges, [max(ex.sum(), 1), q_mode, 0.4 * q_mode, 0.05])
        pred, acc = _ff_predict(inj[thr], pf[1], pf[2], pf[3], q_edges)
        spectra[thr] = (ex, var, pf[0] * pred)
        fit_rows.append(dict(thr_sigma=thr, n_pos=npos, n_neg=nneg, n_excess=npos - nneg, mu_adc_sample=pf[1], mu_err=ef[1],
                             sigma_adc_sample=pf[2], sigma_err=ef[2], rel_width=pf[2] / pf[1], frac_2pe=pf[3],
                             frac_2pe_err=ef[3], acceptance=acc, chi2=x2, ndf=nd,
                             mu_ic_units=pf[1] * ns / cfg.ADC_IMPEDANCE))
    fits = pd.DataFrame(fit_rows)
    fits.to_csv(ctx.csv_path("tagger_spe_fits"), index=False)
    nom = fits[fits.thr_sigma == thr_nom].iloc[0]
    mu, sig = float(nom.mu_adc_sample), float(nom.sigma_adc_sample)

    # PE in the 4.4 MeV IC peak
    summ = pd.read_csv(ctx.csv_path("tagger_datamc_summary")).set_index("sample")
    ic_data = float(summ.loc["data_features", "ic_peak"])
    ic_mc = float(summ.loc["mc_gamma44", "ic_peak"])
    spe_ic = mu * ns / cfg.ADC_IMPEDANCE
    adc_per_mv = 1.0 / (cfg.ADC_TO_VOLT * 1e3)
    mc_spe_ic = 5.0 * adc_per_mv * ns / cfg.ADC_IMPEDANCE
    mcf = pd.read_parquet(ctx.parquet_path("mc_gamma44_features"))
    npe, i = [], 0
    for fn in sorted(glob.glob(ctx.inputs["mc"]["gamma44"])):
        a = uproot.open(fn)["wcsimT"].arrays(["tagger_wf", "bgo_edep", "tagger_npe"], library="np")
        for wf, e, n_pe in zip(a["tagger_wf"], a["bgo_edep"], a["tagger_npe"]):
            if len(wf) != MC_LEN:
                continue
            assert abs(float(e) - mcf.bgo_edep.iat[i]) < 1e-9, "MC traces out of step with mc_gamma44_features"
            npe.append(float(n_pe))
            i += 1
    mcf["npe"] = npe
    trig = mcf[mcf.peak_amp >= float(summ.loc["mc_gamma44", "threshold_adc"])]
    npe_peak, npe_sig = peak_position(trig.npe.to_numpy(), 0, np.percentile(trig.npe, 99.5))
    e_keV = float(sp.get("line_keV", 4438.9))
    mus = fits.mu_adc_sample.to_numpy()
    summary = dict(
        n_records=n_rec, noise_sigma_adc_median=float(np.median(sigmas)), thr_sigma_nominal=thr_nom,
        excess_mode_adc_sample=q_mode, spe_mu_adc_sample=mu, spe_mu_stat_err=float(nom.mu_err),
        spe_mu_thr_spread=float(mus.max() - mus.min()), spe_sigma_adc_sample=sig, spe_rel_width=sig / mu,
        spe_mu_ic_units=spe_ic, closure_mu_fit_over_true_nominal=float(clo[clo.thr_sigma == thr_nom].mu_fit_over_true.iloc[0]),
        template_n=len(tr), template_fwhm_ns=tmpl_fwhm, template_peak_adc_per_mode=float(tmean.max()),
        template_shape_diff_thr_minus1=tmpl_shape_diff,
        long_over_window_ratio_used=r_full, long_over_window_ratio_err=float(longdf.ratio_err.iloc[-1]),
        data_npe_ic_peak_fullspe=ic_data / (spe_ic * r_full), data_pe_per_keV_fullspe=ic_data / (spe_ic * r_full) / e_keV,
        data_ic_peak=ic_data, data_npe_ic_peak=ic_data / spe_ic, data_pe_per_keV=ic_data / spe_ic / e_keV,
        mc_ic_peak=ic_mc, mc_spe_ic_units=mc_spe_ic, mc_npe_from_ic_peak=ic_mc / mc_spe_ic,
        mc_npe_true_peak=npe_peak, mc_npe_true_peak_sigma=npe_sig,
        mc_estimator_closure=float(ic_mc / mc_spe_ic / npe_peak),
        mc_pe_per_keV_from_ic_peak=ic_mc / mc_spe_ic / e_keV, mc_pe_per_keV_true_peak=npe_peak / e_keV,
        data_over_mc_pe_per_keV=float((ic_data / spe_ic) / (ic_mc / mc_spe_ic)),
        data_over_mc_pe_per_keV_fullspe=float((ic_data / (spe_ic * r_full)) / (ic_mc / mc_spe_ic)))
    pd.DataFrame([summary]).T.rename(columns={0: "value"}).to_csv(ctx.csv_path("tagger_spe_summary"))
    print(fits.to_string(), flush=True)
    print(clo.to_string(), flush=True)
    print(pd.Series(summary).to_string(), flush=True)

    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    w = q_edges[1] - q_edges[0]
    for thr, color in zip(thr_fit, ("k", "C0", "C3")):
        ex, var, pr = spectra[thr]
        axs[0].errorbar(c, ex, yerr=np.sqrt(var), fmt="o", color=color, ms=2.5, lw=0.6, label=f"> {thr:g} σ: data (pos − neg)")
        axs[0].plot(c, pr, color=color, lw=1.0)
    axs[0].set_xlabel("pulse charge (ADC × sample)")
    axs[0].set_ylabel(f"pulses / {w:g}")
    axs[0].set_title("noise-subtracted isolated pulses + forward-fold fit")
    axs[0].legend(frameon=False, fontsize=8)
    axs[1].errorbar(fits.thr_sigma, fits.mu_adc_sample, yerr=fits.mu_err, fmt="o", color="k", ms=4, label="data")
    axs[1].errorbar(clo.thr_sigma + 0.1, clo.mu_fit, yerr=clo.mu_err, fmt="s", color="C1", ms=4,
                    label=f"injected pseudo-data (true μ {mu_c:.1f})")
    axs[1].set_xlabel("amplitude threshold (σ noise)")
    axs[1].set_ylabel("fitted SPE charge μ (ADC × sample)")
    axs[1].set_title("SPE charge vs threshold")
    axs[1].legend(frameon=False, fontsize=8)
    for thr, color in zip(thr_fit, ("k", "C0", "C3")):
        e1 = eff[eff.thr_sigma == thr]
        axs[2].plot(0.5 * (e1.q_lo + e1.q_hi) / mu, e1.efficiency, "o-", color=color, ms=3, label=f"> {thr:g} σ")
    axs[2].set_xlabel("injected charge / μ")
    axs[2].set_ylabel("found fraction")
    axs[2].set_title("injected template pulses in data noise")
    axs[2].legend(frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, two_titles(fig, "BGO tagger PMT single-photoelectron charge from AmBe records",
                                               f"{ctx.extra['tagger']['data_label']}; {n_rec:,} records, quiet region; "
                                               f"PE in the 4.4 MeV IC peak = {summary['data_npe_ic_peak']:.0f} (> {thr_nom:g} σ fit)")))
    save_plot(fig, ctx, "tagger_spe_charge")

    fig, ax = plt.subplots(figsize=(8, 5))
    for j in rng.choice(len(tr), min(200, len(tr)), replace=False):
        ax.plot(tg, tr[j], color="0.8", lw=0.4)
    ax.fill_between(tg, tmean - tsem, tmean + tsem, color="C3", alpha=0.3, lw=0)
    ax.plot(tg, tmean, color="C3", lw=1.5, label=f"average of {len(tr):,} (> {thr_tmpl:g} σ, 0.5-1.5 × mode)")
    ax.plot(tg, tr_lo.mean(0), color="C0", lw=1.0, ls="--", label=f"average, > {thr_tmpl - 1:g} σ")
    ax.set_xlabel("time from 50% of the rising edge (ns)")
    ax.set_ylabel("ADC above local baseline")
    ax.legend(frameon=False)
    fig.tight_layout(rect=(0, 0, 1, two_titles(fig, f"BGO tagger PMT averaged SPE pulse (FWHM {tmpl_fwhm:.1f} ns)",
                                               f"{ctx.extra['tagger']['data_label']}; quiet region")))
    save_plot(fig, ctx, "tagger_spe_template")


def _spe_template(pul, snips, q_mode, thr, ns, tg):
    ps = pul[(pul.snip >= 0) & (pul.pol == "pos") & (pul.amp_over_sigma > thr) & (pul.q > 0.5 * q_mode) & (pul.q < 1.5 * q_mode)]
    tr = []
    for y in snips[ps.snip.to_numpy()]:
        k = int(np.argmax(y[15:30])) + 15
        lvl = 0.5 * y[k]
        i = np.flatnonzero(y[:k + 1] < lvl)
        if not i.size:
            continue
        i = int(i[-1])
        t50 = (i + (lvl - y[i]) / (y[i + 1] - y[i]) - 20) * ns
        yi = np.interp(t50 + tg, (np.arange(80) - 20) * ns, y, left=np.nan, right=np.nan)
        if not np.isnan(yi).any():
            tr.append(yi)
    return np.asarray(tr)


def _spe_scan_run(job):
    """One run of the SPE scan: same pulse finder, inverted-trace subtraction, template, injection and forward-fold
    fit as spe_study, per run; plus pulses along the whole record (rate vs time in the record) and record timestamps."""
    dataset, raw_dir, run, sp, seed = job
    import os
    cfg = WaveformConfig()
    ns = cfg.NS_PER_ADC_SAMPLE
    mv = cfg.ADC_TO_VOLT * 1e3
    rng = np.random.default_rng(seed + run)
    p = dict(w_lo=int(sp["w_lo"]), w_hi=int(sp["w_hi"]), iso=int(sp["iso"]), pre=int(sp["pre"]))
    block = int(sp["baseline_block"])
    dark0, dark1, prof0 = int(sp["dark_start_sample"]), DATA_LEN - 50, int(sp["profile_start_sample"])
    thr_fit = [float(v) for v in sp["thr_fit"]]
    thr_tmpl, thr_nom, thr_min = float(sp["thr_template"]), float(sp["thr_sigma"]), min(thr_fit)
    q_edges = np.arange(*sp["q_bins"], dtype=float)
    c = 0.5 * (q_edges[1:] + q_edges[:-1])
    seg_len = 2 * p["iso"] + 200
    import re
    allf = [f for f in glob.glob(f"{raw_dir}/{run}/AmBeWaveforms_{run}_*.root") if os.path.getsize(f) > float(sp["min_file_mb"]) * 1e6]
    allf.sort(key=lambda f: int(re.search(r"_p(\d+)_p\d+\.root$", f).group(1)) if re.search(r"_p(\d+)_p\d+\.root$", f) else 0)
    pick = np.unique(np.round(np.linspace(0, len(allf) - 1, min(int(sp["files_per_run"]), len(allf)))).astype(int)) if allf else []
    files = [allf[i] for i in pick]
    rows, snips, segs, rec = [], [], [], []
    for fi, fn in enumerate(files):
        with uproot.open(fn) as f:
            for key in f.keys():
                if not key.startswith(sp.get("record_prefix", "RWM_")):
                    continue
                v = f[key].values()
                if len(v) != DATA_LEN:
                    continue
                x = np.asarray(v, float) - _block_baseline(v, block)
                d = x[dark0:dark1]
                s_clip = float(np.std(d))
                for _ in range(4):
                    s_clip = float(np.std(d[np.abs(d - np.median(d)) < 3 * s_clip]))
                if sp["sigma_method"] == "clipped_std":
                    s = s_clip
                elif sp["sigma_method"] == "fixed":
                    s = float(sp["fixed_sigma_adc"])
                else:
                    s = float(1.4826 * np.median(np.abs(d - np.median(d))))
                if s <= 0:
                    continue
                n_rec = len(rec)
                cnt = {"pos": 0, "neg": 0}
                for pol, xx in (("pos", x), ("neg", -x)):
                    for k, amp, q in _isolated_pulses(xx, thr_min * s, prof0, dark1, p):
                        j = -1
                        if (pol == "pos" and k >= dark0 and amp > (thr_tmpl - 1) * s and len(snips) < 60000
                                and k + 60 <= len(x)):
                            j = len(snips)
                            snips.append(xx[k - 20:k + 60] - np.mean(xx[k - p["pre"]:k - p["w_lo"]]))
                        rows.append((n_rec, pol, k, amp / s, q, j))
                        if k >= dark0 and amp > thr_nom * s:
                            cnt[pol] += 1
                j0 = int(rng.integers(dark0, dark1 - seg_len))
                if len(segs) < int(sp["n_noise_segments"]):
                    segs.append((x[j0:j0 + seg_len].copy(), s))
                else:
                    jr = int(rng.integers(0, n_rec + 1))
                    if jr < len(segs):
                        segs[jr] = (x[j0:j0 + seg_len].copy(), s)
                ts = key.split(";")[0].split("_")
                rec.append(dict(file_idx=fi, sigma=s, noise_clipped_adc=s_clip, prepulse_rms_mv=float(np.std(v[:250])) * mv,
                                bgo_amp=float(x[300:450].max()), ts_ns=int(ts[2]) if len(ts) > 2 else 0,
                                n_pos_nom=cnt["pos"], n_neg_nom=cnt["neg"]))
    rec = pd.DataFrame(rec)
    pul = pd.DataFrame(rows, columns=["record", "pol", "sample", "amp_over_sigma", "q", "snip"])
    snips = np.asarray(snips)
    n_rec = len(rec)
    out = dict(dataset=dataset, run=run, n_files=len(files), n_files_available=len(allf), n_records=n_rec,
               files=";".join(Path(f).name for f in files))
    if n_rec == 0:
        return dict(summary=out, fits=[], profile=[], spectra={}, template=None, mult=None, per_file=[])
    tsv = rec.ts_ns[rec.ts_ns > 1e18]
    has_pulse = rec.bgo_amp > 20 * rec.sigma
    out.update(t_start=float(tsv.min()) if len(tsv) else np.nan, t_median=float(tsv.median()) if len(tsv) else np.nan,
               t_stop=float(tsv.max()) if len(tsv) else np.nan, sigma_adc=float(rec.sigma.median()),
               prepulse_rms_mv=float(rec.prepulse_rms_mv.median()), noise_clipped_adc=float(rec.noise_clipped_adc.median()),
               bgo_pulse_frac=float(has_pulse.mean()),
               bgo_amp_median_adc=float(rec.bgo_amp[has_pulse].median()) if has_pulse.any() else np.nan,
               dark_us_per_record=(dark1 - dark0) * ns / 1e3)
    dk = pul[(pul["sample"] >= dark0) & (pul["sample"] < dark1)]

    def excess(thr, sub=None):
        a = dk[dk.amp_over_sigma > thr]
        if sub is not None:
            a = a[a.record.isin(sub)]
        hp, _ = np.histogram(a.q[a.pol == "pos"], q_edges)
        hn, _ = np.histogram(a.q[a.pol == "neg"], q_edges)
        return hp - hn, (hp + hn).astype(float), int((a.pol == "pos").sum()), int((a.pol == "neg").sum())
    ex_t, _, _, _ = excess(thr_tmpl)
    sm = np.convolve(ex_t, np.ones(3) / 3, mode="same")
    q_mode = float(c[int(np.argmax(np.where(c > 0, sm, -1)))])
    tg = np.arange(-10.0, 100.0, 0.5)
    tr = _spe_template(dk, snips, q_mode, thr_tmpl, ns, tg) if len(snips) else np.zeros((0, len(tg)))
    if len(tr) >= int(sp["min_template_pulses"]):
        tmean, tsrc = tr.mean(0), "run"
    else:
        tf = pd.read_csv(sp["fallback_template_csv"])
        tmean, tsrc = np.interp(tg, tf.t_ns, tf.mean_adc), "fallback"
    pos_ = tmean > 0.5 * tmean.max()
    out.update(excess_mode_adc_sample=q_mode, template_n=len(tr), template_source=tsrc,
               template_fwhm_ns=float(tg[pos_].max() - tg[pos_].min()))
    kern = np.clip(tmean, 0, None)
    q_hi = float(sp["inject_q_max"])
    n_inj = int(sp["n_inject"])

    def inject_run(thr, qt):
        qr = np.full(len(qt), np.nan)
        for n, q0 in enumerate(qt):
            seg, s = segs[int(rng.integers(len(segs)))]
            jj = np.arange(len(seg))
            y = np.interp((jj - 100) * ns - rng.uniform(0, ns), tg, kern, left=0.0, right=0.0)
            kk = int(np.argmax(y))
            qw = float(np.sum(y[kk - p["w_lo"]:kk + p["w_hi"] + 1] - np.mean(y[kk - p["pre"]:kk - p["w_lo"]])))
            xs = seg + q0 * y / max(qw, 1e-12)
            hit = [r for r in _isolated_pulses(xs, thr * s, 60, len(xs) - p["iso"] - 1, p) if abs(r[0] - 100) <= 6]
            if hit:
                qr[n] = hit[0][2]
        return qr
    qt = rng.uniform(0.0, q_hi, n_inj)
    inj = {}
    for thr in thr_fit:
        qr = inject_run(thr, qt)
        inj[thr] = (qt, np.nan_to_num(qr, nan=-1e9), ~np.isnan(qr))
    mu0 = q_mode if q_mode > 5 else float(sp["mu_start"])
    qt_b = np.clip(rng.normal(mu0, 0.4 * mu0, n_inj // 2), 0.0, None)
    qr_b = inject_run(thr_nom, qt_b)
    hb, _ = np.histogram(qr_b[~np.isnan(qr_b)], q_edges)
    pc, ec, _, _ = _ff_fit(hb.astype(float), np.maximum(hb, 1).astype(float), inj[thr_nom], q_edges,
                           [hb.sum(), mu0, 0.4 * mu0, 0.02])
    out.update(closure_mu_true=mu0, closure_mu_fit_over_true=float(pc[1] / mu0), closure_mu_err=float(ec[1] / mu0))
    live_s = n_rec * (dark1 - dark0) * ns * 1e-9
    fits, spectra = [], {}
    for thr in thr_fit:
        ex, var, npos, nneg = excess(thr)
        if npos - nneg >= int(sp["min_excess"]):
            pf, ef, x2, nd = _ff_fit(ex.astype(float), var, inj[thr], q_edges, [max(ex.sum(), 1), mu0, 0.4 * mu0, 0.05])
            pred, acc = _ff_predict(inj[thr], pf[1], pf[2], pf[3], q_edges)
        else:
            pf, ef, x2, nd, pred, acc = np.full(4, np.nan), np.full(4, np.nan), np.nan, 0, np.zeros(len(c)), np.nan
        spectra[thr] = (ex, var, pf[0] * pred)
        fits.append(dict(dataset=dataset, run=run, thr_sigma=thr, n_pos=npos, n_neg=nneg, n_excess=npos - nneg,
                         pos_per_record=npos / n_rec, neg_per_record=nneg / n_rec, excess_per_record=(npos - nneg) / n_rec,
                         mu_adc_sample=pf[1], mu_err=ef[1], sigma_adc_sample=pf[2], sigma_err=ef[2],
                         rel_width=pf[2] / pf[1], frac_2pe=pf[3], frac_2pe_err=ef[3], acceptance=acc, chi2=x2, ndf=nd,
                         excess_rate_hz_raw=(npos - nneg) / live_s,
                         dark_rate_hz=(npos - nneg) / max(acc, 1e-9) / live_s if pf[1] > 1 else np.nan,
                         dark_rate_hz_err=np.sqrt(npos + nneg) / max(acc, 1e-9) / live_s))
    nom = [f_ for f_ in fits if f_["thr_sigma"] == thr_nom][0]
    mus = np.array([f_["mu_adc_sample"] for f_ in fits])
    out.update({k: nom[k] for k in ("mu_adc_sample", "mu_err", "rel_width", "frac_2pe", "acceptance", "chi2", "ndf",
                                    "dark_rate_hz", "dark_rate_hz_err", "excess_per_record", "neg_per_record")},
               mu_thr_spread=float(mus.max() - mus.min()), thr_sigma_nominal=thr_nom)
    per_file = []
    for fi in sorted(rec.file_idx.unique()) if np.isfinite(nom["mu_adc_sample"]) else []:
        rf = rec[rec.file_idx == fi]
        ex, var, npos, nneg = excess(thr_nom, set(rf.index))
        if npos - nneg < int(sp["min_excess"]):
            continue
        pf, ef, _, _ = _ff_fit(ex.astype(float), var, inj[thr_nom], q_edges, [max(ex.sum(), 1), nom["mu_adc_sample"], nom["sigma_adc_sample"], nom["frac_2pe"]])
        _, acc = _ff_predict(inj[thr_nom], pf[1], pf[2], pf[3], q_edges)
        tf = rf.ts_ns[rf.ts_ns > 1e18]
        lv = len(rf) * (dark1 - dark0) * ns * 1e-9
        per_file.append(dict(dataset=dataset, run=run, file=Path(files[fi]).name, n_records=len(rf),
                             t_median=float(tf.median()) if len(tf) else np.nan,
                             hours_since_first=float((tf.median() - out["t_start"]) / 3.6e12) if len(tf) else np.nan,
                             excess_per_record=(npos - nneg) / len(rf), neg_per_record=nneg / len(rf),
                             mu_adc_sample=pf[1], mu_err=ef[1], acceptance=acc,
                             dark_rate_hz=(npos - nneg) / max(acc, 1e-9) / lv, dark_rate_hz_err=np.sqrt(npos + nneg) / max(acc, 1e-9) / lv,
                             sigma_adc=float(rf.sigma.median()), noise_clipped_adc=float(rf.noise_clipped_adc.median()), bgo_amp_median_adc=float(rf.bgo_amp[rf.bgo_amp > 20 * rf.sigma].median())
                             if (rf.bgo_amp > 20 * rf.sigma).any() else np.nan))
    pb = int(sp["profile_bin_samples"])
    edges = np.arange(prof0, dark1 + 1, pb)
    a = pul[pul.amp_over_sigma > thr_nom]
    hp, _ = np.histogram(a["sample"][a.pol == "pos"], edges)
    hn, _ = np.histogram(a["sample"][a.pol == "neg"], edges)
    prof = [dict(dataset=dataset, run=run, s_lo=int(edges[i]), s_hi=int(edges[i + 1]), t_us=0.5 * (edges[i] + edges[i + 1]) * ns / 1e3,
                 n_pos=int(hp[i]), n_neg=int(hn[i]), n_records=n_rec,
                 excess_rate_khz_raw=(hp[i] - hn[i]) / (n_rec * (edges[i + 1] - edges[i]) * ns * 1e-9) / 1e3)
            for i in range(len(edges) - 1)]
    mult = dict(pos=np.bincount(np.clip(rec.n_pos_nom, 0, 5), minlength=6), neg=np.bincount(np.clip(rec.n_neg_nom, 0, 5), minlength=6))
    return dict(summary=out, fits=fits, profile=prof, spectra=spectra, template=(tg, tmean), mult=mult, q_edges=q_edges,
                per_file=per_file)


SPE_SCAN_DEFAULTS = dict(w_lo=4, w_hi=10, iso=40, pre=20, baseline_block=256, dark_start_sample=2500,
                         profile_start_sample=50, thr_fit=[5.0, 6.0, 7.0], thr_template=7.0, thr_sigma=6.0,
                         q_bins=[-20, 200, 4], files_per_run=2, min_excess=50, sigma_method="mad", fixed_sigma_adc=1.4826, min_file_mb=50, n_noise_segments=5000,
                         min_template_pulses=200, inject_q_max=120.0, n_inject=20000, mu_start=30.0,
                         profile_bin_samples=250, workers=3, seed=20261209)


def spe_scan(ctx, plots_only=False):
    """SPE charge (PMT gain), dark-pulse rate and pulses vs time in the record, run by run over the AmBe waveform
    datasets. Each run: _spe_scan_run (the spe_study method per run). Results are cached per run in
    parquet/spescan/<run>.pkl; a rerun only processes runs without a cache file."""
    import pickle
    from multiprocessing import Pool
    t = ctx.extra["tagger"]
    sp = {**SPE_SCAN_DEFAULTS, **t.get("spe_scan", {})}
    cache = Path(ctx.parquet_path("x")).parent / "spescan"
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(ds["name"], ds["raw_dir"], int(r), {**sp, "record_prefix": ds.get("record_prefix", "RWM_")}, int(sp["seed"]))
            for ds in sp["datasets"] for r in ds["runs"]]
    todo = [j for j in jobs if not (cache / f"{j[2]}.pkl").exists()]
    if todo and not plots_only:
        print(f"SPE scan: {len(todo)} of {len(jobs)} runs to process with {sp['workers']} workers", flush=True)
        with Pool(int(sp["workers"])) as pool:
            for res in pool.imap_unordered(_spe_scan_run, todo):
                s = res["summary"]
                with open(cache / f"{s['run']}.pkl", "wb") as fh:
                    pickle.dump(res, fh)
                print(f"SPE scan {s['dataset']} {s['run']}: {s['n_records']} records, mu {s.get('mu_adc_sample', np.nan):.1f} "
                      f"+- {s.get('mu_err', np.nan):.1f}, dark {s.get('dark_rate_hz', np.nan):.0f} Hz", flush=True)
    res = []
    for j in jobs:
        fn = cache / f"{j[2]}.pkl"
        if fn.exists():
            with open(fn, "rb") as fh:
                res.append(pickle.load(fh))
    res = [r for r in res if r["summary"]["n_records"] > 0]
    runs = pd.DataFrame([r["summary"] for r in res])
    runs["date"] = pd.to_datetime(runs.t_median, unit="ns", utc=True)
    fits = pd.DataFrame([f for r in res for f in r["fits"]])
    prof = pd.DataFrame([f for r in res for f in r["profile"]])
    runs.to_csv(ctx.csv_path("tagger_spe_scan_runs"), index=False)
    fits.to_csv(ctx.csv_path("tagger_spe_scan_fits"), index=False)
    prof.to_csv(ctx.csv_path("tagger_spe_scan_profile"), index=False)
    pfile = pd.DataFrame([f for r in res for f in r.get("per_file", [])])
    pfile.to_csv(ctx.csv_path("tagger_spe_scan_per_file"), index=False)
    mrows = [dict(dataset=r["summary"]["dataset"], run=r["summary"]["run"], pol=pol, **{f"n{i}": int(r["mult"][pol][i]) for i in range(6)})
             for r in res for pol in ("pos", "neg")]
    pd.DataFrame(mrows).to_csv(ctx.csv_path("tagger_spe_scan_multiplicity"), index=False)
    print(runs[["dataset", "run", "n_records", "sigma_adc", "bgo_pulse_frac", "mu_adc_sample", "mu_err", "mu_thr_spread",
                "closure_mu_fit_over_true", "dark_rate_hz", "excess_per_record", "template_source"]].to_string(), flush=True)
    _spe_scan_plots(ctx, sp, res, runs, fits, prof, pfile)


def _spe_scan_plots(ctx, sp, res, runs, fits, prof, pfile):
    import matplotlib.dates as mdates
    excl = {int(k): v for k, v in (sp.get("trend_exclude_runs") or {}).items()}
    runs, fits, prof = (x[~x.run.isin(list(excl))] for x in (runs, fits, prof))
    pfile = pfile[~pfile.run.isin(list(excl))] if len(pfile) else pfile
    late0 = int(sp.get("late_start_sample", 20000))
    lt = prof[prof.s_lo >= late0].groupby("run").agg(n_pos=("n_pos", "sum"), n_neg=("n_neg", "sum"), s_lo=("s_lo", "min"),
                                                       s_hi=("s_hi", "max"), n=("n_records", "first"))
    live_lt = lt.n * (lt.s_hi - lt.s_lo) * 2e-9
    lt["late_rate_khz"], lt["late_rate_khz_err"] = (lt.n_pos - lt.n_neg) / live_lt / 1e3, np.sqrt(lt.n_pos + lt.n_neg) / live_lt / 1e3
    runs = runs.merge(lt[["late_rate_khz", "late_rate_khz_err"]], left_on="run", right_index=True, how="left")
    dsets = [d["name"] for d in sp["datasets"] if d["name"] in set(runs.dataset)]
    col = {d: f"C{i}" for i, d in enumerate(dsets)}
    thr_nom = float(sp["thr_sigma"])
    cl = lambda t: (f"> {t * float(sp['fixed_sigma_adc']):.1f} ADC" if sp["sigma_method"] == "fixed" else f"> {t:g} σ")  # noqa: E731
    cut = cl(thr_nom)
    ctxt = (f"AmBe waveform records, {int(sp['files_per_run'])} files per run; pulses at sample ≥ {sp['dark_start_sample']} "
            f"({int(sp['dark_start_sample']) * 2 / 1e3:.0f} µs after record start); pos − inverted-trace pulses; "
            f"forward-fold fit with per-run injection"
            + (f"; not shown: {', '.join(f'{k} ({v})' for k, v in excl.items())}" if excl else ""))

    def by_dataset(rows, ycols, ylabels, name, title, xcol="date"):
        fig, axs = plt.subplots(len(ycols), len(dsets), figsize=(max(4.2 * len(dsets), 9.0), 2.6 * len(ycols)), sharey="row",
                                squeeze=False, gridspec_kw=dict(wspace=0.05))
        for j, d in enumerate(dsets):
            r = rows[rows.dataset == d].sort_values(xcol)
            for i, (yc, yl) in enumerate(zip(ycols, ylabels)):
                ax = axs[i, j]
                for yy, mk, lab in ([(yc, "o", None)] if isinstance(yc, str) else yc):
                    e = r[yy + "_err"] if (yy + "_err") in r else None
                    ax.errorbar(r[xcol], r[yy], yerr=e, fmt=mk + "-", color=col[d] if lab is None else None, ms=3.5, lw=0.6,
                                label=lab)
                if j == 0:
                    ax.set_ylabel(yl)
                if i == 0:
                    ax.set_title(d)
                if i == 0 and j == 0 and not isinstance(yc, str):
                    ax.legend(frameon=False, fontsize=7)
                if xcol == "date":
                    ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m-%d"))
                    ax.tick_params(axis="x", labelrotation=40, labelsize=7)
            axs[-1, j].set_xlabel("run start date (UTC)" if xcol == "date" else "run")
        fig.tight_layout(rect=(0, 0, 1, two_titles(fig, title, ctxt)))
        save_plot(fig, ctx, name)

    by_dataset(runs, ["mu_adc_sample", "late_rate_khz", "noise_clipped_adc", "bgo_amp_median_adc"],
               [f"SPE charge μ\n(ADC × sample, {cut})",
                f"pulse rate {late0 * 2 / 1e3:.0f}–70 µs\n(kHz, {cut}, raw)", "noise rms (ADC,\nquiet region, clipped)",
                "BGO pulse median\namplitude (ADC)"],
               "tagger_spe_scan_gain", "BGO tagger PMT: SPE charge (gain), late pulse rate and noise vs date")
    f2 = fits.copy()
    wide = f2.pivot_table(index=["dataset", "run"], columns="thr_sigma", values=["excess_per_record", "neg_per_record"]).reset_index()
    wide.columns = [a if not b else f"{a}_{b:g}" for a, b in wide.columns]
    ycols = [[(f"excess_per_record_{t:g}", m, cl(t)) for t, m in zip(sp["thr_fit"], "o^s")],
             [(f"neg_per_record_{t:g}", m, cl(t)) for t, m in zip(sp["thr_fit"], "o^s")]]
    by_dataset(wide, ycols, ["SPE-like pulses per record\n(pos − inverted)", "noise pulses per record\n(inverted trace)"],
               "tagger_spe_scan_peaks", "BGO tagger PMT: pulses found per record in the quiet baseline", xcol="run")
    chk = runs.copy()
    chk["chi2_ndf"] = chk.chi2 / chk.ndf
    chk["mu_spread_rel"] = chk.mu_thr_spread / chk.mu_adc_sample
    by_dataset(chk, ["closure_mu_fit_over_true", "mu_spread_rel", "chi2_ndf", "template_n"],
               ["injection test\nfitted / true μ", f"μ spread over {cl(min(sp['thr_fit']))[2:]}–{cl(max(sp['thr_fit']))[2:]}\n/ μ", "fit χ²/ndf", "pulses in the\nSPE template"],
               "tagger_spe_scan_checks", "BGO tagger SPE scan: per-run method checks")

    fig, axs = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for d in dsets:
        p = prof[prof.dataset == d].groupby("t_us", as_index=False)[["n_pos", "n_neg", "n_records"]].sum()
        p = p.merge(prof[prof.dataset == d][["t_us", "s_lo", "s_hi"]].drop_duplicates("t_us"), on="t_us")
        live = p.n_records * (p.s_hi - p.s_lo) * 2e-9
        y, e = (p.n_pos - p.n_neg) / live / 1e3, np.sqrt(p.n_pos + p.n_neg) / live / 1e3
        last = p.s_lo >= p.s_lo.max() - 2500
        ref = np.average(y[last], weights=1 / np.maximum(e[last], 1e-9) ** 2)
        ok = y > 0
        axs[0].errorbar(p.t_us[ok], y[ok], yerr=e[ok], fmt="o-", color=col[d], ms=2.5, lw=0.6,
                        label=f"{d} ({prof[prof.dataset == d].run.nunique()} runs)")
        axs[1].errorbar(p.t_us[ok], (y / ref)[ok], yerr=(e / ref)[ok], fmt="o-", color=col[d], ms=2.5, lw=0.6)
    axs[0].set_yscale("log")
    axs[0].set_ylabel(f"SPE-like pulse rate (kHz, {cut},\nnot efficiency-corrected)")
    axs[1].set_ylabel("rate / rate in the last 5 µs of the record")
    axs[1].set_xlabel("time in the record (µs; BGO pulse at 0.74 µs)")
    axs[1].set_xscale("log")
    axs[1].set_yscale("log")
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, two_titles(fig, "BGO tagger PMT: pulse rate vs time in the record",
                                               f"pos − inverted-trace isolated pulses in {sp['profile_bin_samples'] * 2} ns bins, summed over runs; "
                                               "lower panel normalised to the last 5 µs of the record"
                                               + (f"; not shown: {', '.join(str(k) for k in excl)}" if excl else ""))))
    save_plot(fig, ctx, "tagger_spe_scan_time_profile")

    fig, axs = plt.subplots(3, len(dsets), figsize=(4.2 * len(dsets), 8), sharey="row", squeeze=False,
                            gridspec_kw=dict(wspace=0.05))
    for j, d in enumerate(dsets):
        for run, r in pfile[pfile.dataset == d].groupby("run"):
            r = r.sort_values("hours_since_first")
            kw = dict(fmt="o-", ms=2.5, lw=0.6, color=col[d], alpha=0.8)
            axs[0, j].errorbar(r.hours_since_first, r.dark_rate_hz / 1e3, yerr=r.dark_rate_hz_err / 1e3, **kw)
            axs[1, j].errorbar(r.hours_since_first, r.mu_adc_sample, yerr=r.mu_err, **kw)
            axs[2, j].plot(r.hours_since_first, r.bgo_amp_median_adc, "o-", ms=2.5, lw=0.6, color=col[d], alpha=0.8)
        axs[0, j].set_title(d)
        axs[2, j].set_xlabel("hours since the first record read")
    axs[0, 0].set_ylabel("dark-pulse rate (kHz)")
    axs[1, 0].set_ylabel(f"SPE charge μ (ADC × sample)")
    axs[2, 0].set_ylabel("BGO pulse median\namplitude (ADC)")
    fig.tight_layout(rect=(0, 0, 1, two_titles(fig, "BGO tagger PMT: dark rate, SPE charge and BGO pulse within each run",
                                               "one point per file (~6000 records), files spread over the run, one line per run; "
                                               f"μ fit per file with the run's injection response, {cut}")))
    save_plot(fig, ctx, "tagger_spe_scan_within_run")

    n = len(res)
    nc = 10
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.0 * nr), squeeze=False)
    order = sorted(res, key=lambda r: r["summary"]["run"])
    for ax, r in zip(axs.flat, order):
        s = r["summary"]
        ex, var, pr = r["spectra"][thr_nom]
        cc = 0.5 * (r["q_edges"][1:] + r["q_edges"][:-1])
        ax.errorbar(cc, ex, yerr=np.sqrt(var), fmt="o", color="k", ms=1.5, lw=0.4)
        ax.plot(cc, pr, color=col[s["dataset"]], lw=1.0)
        ax.set_title(f"{s['run']}  μ {s['mu_adc_sample']:.1f}", fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, two_titles(fig, f"BGO tagger PMT: noise-subtracted SPE charge spectra per run ({cut})",
                                               "x = pulse charge (ADC × sample), y = pulses (pos − inverted); black = data, line = fit "
                                               "(colour = dataset)", simple_size=18, detail_size=11)))
    save_plot(fig, ctx, "tagger_spe_scan_spectra")


def _decay_model(tg, spe_t, spe_y, boxcar_ns, A, t0, tau_s, tau_f, f_fast, sig_t, c=0.0):
    dt = 0.25
    tt = np.arange(-400.0, tg.max() + 400.0, dt)
    e = np.where(tt >= 0, (1 - f_fast) / tau_s * np.exp(-np.clip(tt, 0, None) / tau_s)
                 + f_fast / tau_f * np.exp(-np.clip(tt, 0, None) / tau_f), 0.0)
    k = np.interp(np.arange(spe_t.min(), spe_t.max() + dt, dt), spe_t, spe_y)
    k = k / k.sum()
    k_start = spe_t.min()
    if boxcar_ns > 0:
        bx = np.ones(max(int(round(boxcar_ns / dt)), 1))
        k = np.convolve(k, bx / bx.sum())
    if sig_t > 0.05:
        gx = np.arange(-5 * sig_t, 5 * sig_t + dt, dt)
        g = np.exp(-0.5 * (gx / sig_t) ** 2)
        k = np.convolve(k, g / g.sum())
        k_start += gx[0]
    y = np.convolve(e, k)[:len(tt)]
    return A * np.interp(tg - t0, tt + k_start, y) + c


def decay_fit(ctx):
    """Scintillation time profile from the averaged 4.4 MeV waveforms: average = A x [exp profile (x) SPE pulse
    (x) Gaussian timing jitter](t - t0). Data use the data SPE template (--spe), MC the WCSim tagger SPE shape
    (1 - e^-t/1.5 ns) e^-t/5 ns with its 2 ns PE binning. One- and two-component profiles, several fit ranges; MC
    (true slow tau 300 ns, no fast component) is the closure test. Cross fits swap the templates."""
    from scipy.optimize import least_squares
    from ..plotting import draw_ref_lines, main_resid_axes
    t = ctx.extra["tagger"]
    df = t.get("decayfit", {})
    av = pd.read_csv(ctx.csv_path("tagger_avg_waveform"))
    st = pd.read_csv(ctx.csv_path("tagger_spe_template"))
    grid = av.t_ns.to_numpy()
    # the SPE charge sits inside the pulse window (--spe long-window check); beyond it the averaged template only
    # carries ringing and the pulse-selection baseline offset, which would act as a fake slow component
    lo_w, hi_w = df.get("data_spe_window_ns", [-10.0, 24.0])
    keep = (st.t_ns >= lo_w) & (st.t_ns <= hi_w)
    d_t = st.t_ns.to_numpy()[keep]
    d_y = st.mean_adc.to_numpy()[keep]
    m_t = np.arange(0.0, 76.0, 0.25)
    m_y = (1 - np.exp(-m_t / 1.5)) * np.exp(-m_t / 5.0)
    templates = {"data_spe": (d_t, d_y, 0.0), "mc_spe": (m_t, m_y, 2.0)}
    ranges = [tuple(r) for r in df.get("ranges_ns", [[-50, 2000], [-50, 1500], [0, 2000], [50, 2000], [-100, 2200]])]
    nominal = tuple(df.get("nominal_range_ns", [-50, 2000]))

    rows, curves = [], {}
    for sample, col, tmpl_own in (("data", "data", "data_spe"), ("mc", "mc", "mc_spe")):
        y, e = av[f"{col}_mean"].to_numpy(), av[f"{col}_sem"].to_numpy()
        for tmpl in (tmpl_own, "mc_spe" if tmpl_own == "data_spe" else "data_spe"):
            spe_t, spe_y, box = templates[tmpl]
            for (lo, hi) in ranges:
                for model in ("one_exp", "two_exp", "two_exp_offset"):
                    m = (grid >= lo) & (grid <= hi)

                    def unpack(q):
                        A, t0, ts, sg = q[0], q[1], q[2], q[3]
                        tf, ff, c = (q[4], q[5], q[6] if model == "two_exp_offset" else 0.0) if model != "one_exp" else (50.0, 0.0, 0.0)
                        return A, t0, ts, tf, ff, sg, c

                    def res(q):
                        A, t0, ts, tf, ff, sg, c = unpack(q)
                        return (_decay_model(grid[m], spe_t, spe_y, box, A, t0, ts, tf, ff, sg, c) - y[m]) / e[m]
                    x0 = [1000.0, -5.0, 320.0, 3.0] + ([60.0, 0.1] if model != "one_exp" else []) + ([0.0] if model == "two_exp_offset" else [])
                    lb = [100.0, -60.0, 50.0, 0.0] + ([2.0, 0.0] if model != "one_exp" else []) + ([-0.01] if model == "two_exp_offset" else [])
                    ub = [10000.0, 60.0, 3000.0, 60.0] + ([280.0, 0.9] if model != "one_exp" else []) + ([0.01] if model == "two_exp_offset" else [])
                    r = least_squares(res, x0, bounds=(lb, ub), x_scale="jac", max_nfev=4000)
                    chi2, ndf = float(np.sum(r.fun ** 2)), int(m.sum() - len(x0))
                    try:
                        cov = np.linalg.inv(r.jac.T @ r.jac) * max(chi2 / ndf, 1.0)
                        err = np.sqrt(np.diag(cov))
                    except np.linalg.LinAlgError:
                        err = np.full(len(x0), np.nan)
                    A, t0, ts, tf, ff, sg, c = unpack(r.x)
                    rows.append(dict(sample=sample, spe_template=tmpl, model=model, fit_lo_ns=lo, fit_hi_ns=hi,
                                     tau_slow_ns=ts, tau_slow_err=err[2], tau_fast_ns=tf if model != "one_exp" else np.nan,
                                     tau_fast_err=err[4] if model != "one_exp" else np.nan,
                                     fast_light_fraction=ff if model != "one_exp" else 0.0,
                                     fast_fraction_err=err[5] if model != "one_exp" else np.nan,
                                     jitter_sigma_ns=sg, t0_ns=t0, offset=c, chi2=chi2, ndf=ndf, chi2_ndf=chi2 / ndf,
                                     own_template=tmpl == tmpl_own))
                    if tmpl == tmpl_own and (lo, hi) == nominal:
                        curves[(sample, model)] = _decay_model(grid, spe_t, spe_y, box, A, t0, ts, tf, ff, sg, c)
    out = pd.DataFrame(rows)
    out.to_csv(ctx.csv_path("tagger_decay_fit"), index=False)
    print(out[out.own_template & (out.fit_lo_ns == nominal[0]) & (out.fit_hi_ns == nominal[1])].to_string(), flush=True)

    fig, am, ar = main_resid_axes(1, 2, figsize=(14, 7))
    for j, (sample, col, lab) in enumerate((("data", "data", "data average"), ("mc", "mc", "MC average (true τ 300 ns)"))):
        ax, rx = am[0, j], ar[0, j]
        y, e = av[f"{col}_mean"].to_numpy(), av[f"{col}_sem"].to_numpy()
        ax.errorbar(grid, y, yerr=e, fmt="o", color="k", ms=1.2, lw=0.4, label=lab)
        for model, color in (("one_exp", "C0"), ("two_exp", "C3")):
            r = out[(out["sample"] == sample) & out.own_template & (out.model == model)
                    & (out.fit_lo_ns == nominal[0]) & (out.fit_hi_ns == nominal[1])].iloc[0]
            txt = f"τ = {r.tau_slow_ns:.0f} ns" if model == "one_exp" else \
                f"τ = {r.tau_slow_ns:.0f} + {r.tau_fast_ns:.0f} ns ({100 * r.fast_light_fraction:.0f}%)"
            ax.plot(grid, curves[(sample, model)], color=color, lw=1.0, label=f"{model.replace('_', ' ')}: {txt}, χ²/ndf {r.chi2_ndf:.1f}")
            rx.plot(grid, (y - curves[(sample, model)]) / e, color=color, lw=0.6)
        ax.set_yscale("log")
        ax.set_ylim(max(1e-4 * y.max(), 1e-6), 2 * y.max())
        ax.axvspan(grid.min(), nominal[0], color="0.9", lw=0)
        ax.set_ylabel("amplitude / pulse area (1/µs) (log)")
        ax.legend(frameon=False, fontsize=8)
        rx.set_ylim(-8, 8)
        draw_ref_lines(rx, step=1.0, centre=0.0)
        rx.set_ylabel("(avg − fit) / σ")
        rx.set_xlabel("time from 50% of the smoothed rising edge (ns)")
    fig.tight_layout(rect=(0, 0, 1, two_titles(fig, "BGO scintillation time profile from the averaged 4.4 MeV waveform",
                                               f"fit {nominal[0]}–{nominal[1]} ns; data with the data SPE template, MC with "
                                               "the WCSim SPE shape; σ = standard error of the average")))
    save_plot(fig, ctx, "tagger_decay_fit")


def run(ctx, argv=None):
    ap = argparse.ArgumentParser(prog="ambe plots taggerdatamc")
    ap.add_argument("--icplots", action="store_true",
                    help="only redraw the processor-format IC figures from the outputs of a full run")
    ap.add_argument("--checks", action="store_true",
                    help="only the fairness checks (MC smeared to the data width, gain/threshold variations) from a full run")
    ap.add_argument("--avgwf", action="store_true",
                    help="only the average 4.4 MeV waveform, data vs MC, from a full run (rereads the raw traces)")
    ap.add_argument("--spe", action="store_true",
                    help="only the single-PE charge / SPE template / PE in the 4.4 MeV peak, with injection and MC closure (rereads raw traces)")
    ap.add_argument("--decayfit", action="store_true",
                    help="only the scintillation time-profile fit of the averaged waveforms (needs --avgwf and --spe outputs)")
    ap.add_argument("--spescan", action="store_true",
                    help="SPE charge, dark-pulse rate and pulse rate vs record time run by run over tagger.spe_scan.datasets "
                         "(per-run cache in parquet/spescan; reruns only process missing runs)")
    ap.add_argument("--spescan-plots", action="store_true", help="only redraw the --spescan figures from the per-run cache")
    args = ap.parse_args(argv or [])
    set_style()
    if args.spescan or args.spescan_plots:
        return spe_scan(ctx, plots_only=args.spescan_plots)
    if args.spe:
        return spe_study(ctx)
    if args.decayfit:
        return decay_fit(ctx)
    if args.icplots:
        return ic_plots(ctx)
    if args.checks:
        return check_plots(ctx)
    if args.avgwf:
        return average_waveforms(ctx)
    t = ctx.extra["tagger"]
    cfg = WaveformConfig()
    proc = AmBeNeutronProcessing(cfg)
    rng = np.random.default_rng(int(t.get("seed", 12345)))
    noise_win = tuple(t.get("noise_samples", [0, 250]))
    runs = [int(r) for r in t["runs"]]
    ic_lo, ic_hi = cfg.pulse_gamma, cfg.pulse_max

    dp = pd.concat([pd.read_parquet(f, columns=["IC_adjusted", "second_pulse", "peak_amp"])
                    for p in ctx.inputs["data_features"] for f in sorted(glob.glob(p))], ignore_index=True)
    d_mu, d_sig = peak_position(dp.IC_adjusted.to_numpy(), 300, 2000)

    mc_shift_probe = {}
    for name, pat in ctx.inputs["mc"].items():
        fn = sorted(glob.glob(pat))[0]
        a = uproot.open(fn)["wcsimT"].arrays(["tagger_wf", "bgo_edep"], library="np")
        mc_shift_probe[name] = [int(np.argmax(w)) for w, e in zip(a["tagger_wf"], a["bgo_edep"])
                                if len(w) == MC_LEN and 4.3 < e < 4.5]
    mc_peak_sample = int(np.median(mc_shift_probe["gamma44"]))

    dr = data_raw_features(proc, ctx.inputs["data_raw"], runs, int(t.get("raw_files_per_run", 1)), noise_win)
    d_fe = (dr.IC > ic_lo) & (dr.IC < ic_hi)
    data_peak_sample = int(np.median(dr.peak_bin[d_fe]))
    shift = data_peak_sample - mc_peak_sample
    # The shared second-pulse range ends where the shifted MC record ends.
    veto_hi = shift + MC_LEN
    dr["veto_mcrange"] = (dr.second_pulse_sample >= 0) & (dr.second_pulse_sample < veto_hi)
    thr_ratio = float(np.percentile(dr.peak_amp, 1) / np.median(dr.peak_amp[d_fe]))

    a = uproot.open(sorted(glob.glob(ctx.inputs["mc"]["gamma44"]))[0])["wcsimT"].arrays(["tagger_wf"], library="np")
    adc_per_mv = 1.0 / (cfg.ADC_TO_VOLT * 1e3)
    noise_probe = [np.std(np.asarray(w)[noise_win[0]:noise_win[1]]) * adc_per_mv for w in a["tagger_wf"] if len(w) == MC_LEN]
    noise_adc = float(np.median(noise_probe))

    mc, n_ev = {}, {}
    for name, pat in ctx.inputs["mc"].items():
        mc[name], n_ev[name] = mc_features(proc, pat, cfg, shift, noise_adc, noise_win, rng)
        mc[name]["veto_mcrange"] = (mc[name].second_pulse_sample >= 0) & (mc[name].second_pulse_sample < veto_hi)
        print(f"MC {name}: {n_ev[name]} events, {len(mc[name])} with a waveform", flush=True)

    g_fe = mc["gamma44"][(mc["gamma44"].bgo_edep > 4.3) & (mc["gamma44"].bgo_edep < 4.5)]
    mc_thr = thr_ratio * float(np.median(g_fe.peak_amp))
    trig = {k: v[v.peak_amp >= mc_thr].copy() for k, v in mc.items()}
    m_mu, m_sig = peak_position(trig["gamma44"].IC.to_numpy(), 0, np.percentile(trig["gamma44"].IC, 99.5))
    gain = d_mu / m_mu
    for v in list(mc.values()) + list(trig.values()):
        v["IC_scaled"] = v.IC * gain
    for k, v in trig.items():
        v["accepted"] = (v.IC_scaled > ic_lo) & (v.IC_scaled < ic_hi) & ~v.veto_mcrange
    dr["accepted_mcrange"] = (dr.IC > ic_lo) & (dr.IC < ic_hi) & ~dr.veto_mcrange
    dr["accepted_full"] = (dr.IC > ic_lo) & (dr.IC < ic_hi) & ~dr.second_pulse
    dp["accepted_full"] = (dp.IC_adjusted > ic_lo) & (dp.IC_adjusted < ic_hi) & ~dp.second_pulse

    mv = cfg.ADC_TO_VOLT * 1e3
    rows = [dict(sample="data_features", n=len(dp), ic_peak=d_mu, ic_peak_sigma=d_sig,
                 frac_accepted_fullrecord_veto=dp.accepted_full.mean(), frac_second_pulse_full=dp.second_pulse.mean()),
            dict(sample="data_raw_subset", n=len(dr), frac_accepted_fullrecord_veto=dr.accepted_full.mean(),
                 frac_accepted_mcrange_veto=dr.accepted_mcrange.mean(), frac_second_pulse_full=dr.second_pulse.mean(),
                 frac_veto_mcrange=dr.veto_mcrange.mean(), noise_rms_mV_median=float(np.median(dr.noise_rms)) * mv,
                 peak_amp_fe_median_adc=float(np.median(dr.peak_amp[d_fe])), threshold_ratio=thr_ratio,
                 pulse_sample_median=data_peak_sample)]
    for k in mc:
        tk = trig[k]
        rows.append(dict(sample=f"mc_{k}", n_events=n_ev[k], n_with_wf=len(mc[k]), n=len(tk),
                         ic_peak=m_mu if k == "gamma44" else np.nan, ic_peak_sigma=m_sig if k == "gamma44" else np.nan,
                         gain_to_data=gain, threshold_adc=mc_thr, frac_accepted_mcrange_veto=tk.accepted.mean(),
                         frac_veto_mcrange=tk.veto_mcrange.mean(), frac_trigger_after_3us=(tk.trigger_time > 3000).mean(),
                         noise_rms_mV_median=float(np.median(mc[k].noise_rms)) * mv, pulse_shift_samples=shift,
                         peak_amp_fe_median_adc=float(np.median(g_fe.peak_amp)) if k == "gamma44" else np.nan))
    summ = pd.DataFrame(rows)
    ctx.csv_dir.mkdir(parents=True, exist_ok=True)
    ctx.parquet_dir.mkdir(parents=True, exist_ok=True)
    summ.to_csv(ctx.csv_path("tagger_datamc_summary"), index=False)
    dr.to_parquet(ctx.parquet_path("data_raw_subset_features"))
    for k, v in mc.items():
        v.to_parquet(ctx.parquet_path(f"mc_{k}_features"))
    print(summ.T.to_string(), flush=True)

    detail = (f"{ctx.extra['tagger']['data_label']} vs WCSim tagger MC; unit area per sample. "
              f"MC: data feature code, IC × {gain:.3f} (4.4 MeV peak matched), DAQ threshold emulated at "
              f"{thr_ratio:.2f} × 4.4 MeV pulse height")
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (edges, log) in zip(axs, [(np.linspace(0, 2500, 101), False), (np.linspace(0, 8000, 161), True)]):
        _draw(ax, edges, [("data (all triggers)", dp.IC_adjusted.to_numpy(), dict(color="k"))],
              {k: v.IC_scaled.to_numpy() for k, v in trig.items()}, log)
        ax.set_xlabel("integrated charge IC (data units)")
        ax.set_ylabel("normalised counts / IC unit")
    axs[0].legend(frameon=False)
    fig.tight_layout(rect=(0, 0, 1, two_titles(fig, "BGO integrated charge: data vs MC", detail)))
    save_plot(fig, ctx, "tagger_ic_shape")

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    edges = np.linspace(0, 4000, 81)
    for ax, acc, name in zip(axs, (True, False), ("accepted", "rejected")):
        _draw(ax, edges,
              [(f"data {name}, veto to sample {veto_hi}", dr.IC[dr.accepted_mcrange == acc].to_numpy(), dict(color="k")),
               (f"data {name}, full-record veto", dp.IC_adjusted[dp.accepted_full == acc].to_numpy(),
                dict(color="0.6", mfc="none"))],
              {k: v.IC_scaled[v.accepted == acc].to_numpy() for k, v in trig.items()}, log=True)
        ax.set_xlabel(f"integrated charge IC (data units), {name}")
        ax.set_ylabel("normalised counts / IC unit")
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, two_titles(
        fig, f"Accepted ({ic_lo} < IC < {ic_hi}, no second pulse) and rejected waveforms",
        detail + f"; second-pulse veto over samples 1200–{veto_hi}, the range the MC record covers")))
    save_plot(fig, ctx, "tagger_ic_accept_reject")

    fig, ax = plt.subplots(figsize=(7, 5))
    edges = np.linspace(0, 2.0, 81)
    _draw(ax, edges, [("data", dr.noise_rms.to_numpy() * mv, dict(color="k"))],
          {k: v.noise_rms.to_numpy() * mv for k, v in mc.items()})
    ax.set_xlabel(f"pre-pulse RMS, samples {noise_win[0]}–{noise_win[1]} (mV)")
    ax.set_ylabel("normalised counts / mV")
    ax.legend(frameon=False)
    fig.tight_layout(rect=(0, 0, 1, two_titles(fig, "BGO baseline noise: data vs MC",
                                               f"data raw subset ({len(dr)} waveforms) vs all MC waveforms")))
    save_plot(fig, ctx, "tagger_baseline_noise")

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (edges, unit) in zip(axs, [(np.linspace(0, 3, 76), "µs"), (np.linspace(0, 70, 141), "µs")]):
        dt = lambda df: (df.second_pulse_sample[df.second_pulse_sample >= 0] - df.peak_bin[df.second_pulse_sample >= 0]) \
            * cfg.NS_PER_ADC_SAMPLE / 1e3  # noqa: E731
        _draw(ax, edges, [("data", dt(dr).to_numpy(), dict(color="k"))],
              {k: dt(v).to_numpy() for k, v in mc.items() if (v.second_pulse_sample >= 0).sum()}, log=True)
        ax.set_xlabel(f"first second-pulse sample − main-pulse peak ({unit})")
        ax.set_ylabel("normalised counts / µs")
    axs[0].legend(frameon=False)
    fig.tight_layout(rect=(0, 0, 1, two_titles(
        fig, "Time of the first second pulse after the main pulse",
        f"waveforms with a second-pulse crossing after sample 1200 only; the search starts "
        f"{(1200 - data_peak_sample) * cfg.NS_PER_ADC_SAMPLE / 1e3:.2f} µs and the MC record ends "
        f"{(veto_hi - data_peak_sample) * cfg.NS_PER_ADC_SAMPLE / 1e3:.2f} µs after the peak; MC beyond it is noise padding")))
    save_plot(fig, ctx, "tagger_second_pulse_time")


def cli(ctx, argv=None):
    run(ctx, argv)
