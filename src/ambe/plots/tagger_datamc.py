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
COLOURS = {"gamma44": "C0", "neutron": "C1"}
LABELS = {"gamma44": "MC 4.44 MeV γ (17° cone)", "neutron": "MC AmBe neutrons"}
IC_COLOURS = {"gamma44": "C3", "neutron": "C1"}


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


def run(ctx, argv=None):
    ap = argparse.ArgumentParser(prog="ambe plots taggerdatamc")
    ap.add_argument("--icplots", action="store_true",
                    help="only redraw the processor-format IC figures from the outputs of a full run")
    ap.add_argument("--checks", action="store_true",
                    help="only the fairness checks (MC smeared to the data width, gain/threshold variations) from a full run")
    ap.add_argument("--avgwf", action="store_true",
                    help="only the average 4.4 MeV waveform, data vs MC, from a full run (rereads the raw traces)")
    args = ap.parse_args(argv or [])
    set_style()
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
