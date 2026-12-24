"""BGO + small-PMT activity per run from the AmBeWaveform records: rates per IC class per live-second, IC spectra,
source minus no-source excess, pulses later in the record (delay, amplitude) and average waveforms per IC class.

ambe plots bgoactivity --config configs/bgo_v3outside_5848.yaml [--max-files N] [--plots-only] [--workers N]

Per record: IC, baseline and second_pulse from AmBeNeutronProcessing.compute_waveform_features (unchanged). Main-pulse
peak, pulses before/after the main pulse and the average waveforms use a quiet-region baseline (median and MAD from
quiet_start_sample on): the whole-record fit sigma is inflated by the pulse itself (~7 ADC vs 1.5).
Live time from the trigger timestamps (livetime_sideband.livetime). Per-file cache in parquet/bgo_records/.
Later-pulse selections: all, gate (IC 700-1200 + no second pulse: the tagger gate, which removes records with a later
pulse, so CSV only) and ic44 (IC 700-1200 without the veto, plotted).
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uproot
from scipy import optimize

from ..data.processor import AmBeNeutronProcessing, WaveformConfig
from ..plotting import save_plot, set_style, two_titles
from . import livetime_sideband as ls
from . import nosource_norm as nn

DATA_LEN = 34992
NS = 2.0
AVG_LEN = 4000
DEFAULTS = dict(record_prefix="BRF_", gap_s=30.0, late_thr_adc=7.0, big_pulse_adc=30.0, late_start_us=3.0,
                pre_stop_sample=250, late_start_sample=1200, quiet_start_sample=2500, pulse_dead_samples=300, q_window=(10, 590),
                block_h=1.0, workers=3, ic_bins=(-500.0, 12000.0, 100.0), delay_bin_us=1.0)
KEY_RE = re.compile(r"^(RWM|BRF)_(\d+)_(\d+)$")


def _cfg(ctx):
    c = dict(DEFAULTS)
    c.update(ctx.extra.get("bgo_activity", {}))
    c["runs"] = {int(k): v for k, v in c["runs"].items()}
    return c


def _files(c, run, max_files=None):
    out = []
    for d in c["waveform_dirs"]:
        out += glob.glob(f"{d}/{run}/**/AmBeWaveforms_{run}_*.root", recursive=True)
    key = lambda f: (int(re.search(r"_p(\d+)_p(\d+)\.root$", f).group(1)), f)  # noqa: E731
    out = sorted(set(out), key=key)
    return out[:max_files] if max_files else out


def _pulses(x, thr, start, stop, dead, qw):
    above = x[start:stop] > thr
    edges = np.flatnonzero(above[1:] & ~above[:-1]) + 1 + start
    out, last = [], -10 ** 9
    for k in edges:
        if k - last < dead:
            continue
        last = k
        seg = x[k:min(k + 60, len(x))]
        q = (NS / 50.0) * float(np.sum(x[max(k - qw[0], 0):min(k + qw[1], len(x))]))
        out.append((int(k), float(seg.max()), q))
    return out


def _livetime(ts, c, tau=None):
    if tau is None and c.get("tau_method") == "emg":
        t = np.unique(np.asarray(ts, dtype=np.int64))
        d = np.diff(t[t > 0] / 1e9)
        d = d[(d > 0) & (d < c["gap_s"])]
        tau = nn.emg_fit(d, *nn.window(d, nn.NFOLD))["mu"]
    return ls.livetime(ts, c["gap_s"], tau=tau)


def _bkg(c, run):
    return c["runs"][run].get("bkg", c.get("bkg_run"))


def _bkgs(c):
    return {c.get("bkg_run")} | {m["bkg"] for m in c["runs"].values() if "bkg" in m}


def _process_file(job):
    fn, run, c, cache = job
    if os.path.exists(cache):
        return cache
    proc = AmBeNeutronProcessing(WaveformConfig())
    recs, puls, sums = [], [], {}
    pre = c["runs"][run].get("record_prefix", c["record_prefix"])
    with uproot.open(fn) as f:
        for key in f.keys(cycle=False):
            m = KEY_RE.match(key)
            if not m or m.group(1) + "_" != pre:
                continue
            h = f[key]
            v = h.values()
            if len(v) != DATA_LEN:
                continue
            ts = int(m.group(3))
            ft = proc.compute_waveform_features(v, h.axes[0].edges())
            b, s = ft["baseline"], ft["baseline_sigma"]
            q = np.asarray(v[c["quiet_start_sample"]:], float)
            bq = float(np.median(q))
            sq = 1.4826 * float(np.median(np.abs(q - bq)))
            x = v - bq
            pk = int(np.argmax(x[250:1200])) + 250
            thr = c["late_thr_adc"] + sq
            pre_p = _pulses(x, thr, 0, c["pre_stop_sample"], c["pulse_dead_samples"], c["q_window"])
            late_p = _pulses(x, thr, c["late_start_sample"], DATA_LEN, c["pulse_dead_samples"], c["q_window"])
            recs.append(dict(run=run, file=os.path.basename(fn), ts=ts, IC=ft["IC_adjusted"], baseline=b, sigma=s, baseline_quiet=bq, sigma_quiet=sq,
                             second_pulse=ft["second_pulse"], peak_amp=float(x[pk]), peak_bin=pk,
                             n_pre=len(pre_p), n_late=len(late_p),
                             n_late_big=sum(p[1] >= c["big_pulse_adc"] for p in late_p)))
            for k, a, q in late_p:
                puls.append((run, ts, k, (k - pk) * NS * 1e-3, a, q))
            cl = nn.class_of(np.array([ft["IC_adjusted"]]), np.array([ft["second_pulse"]]))[0][0]
            acc = sums.setdefault(cl, [np.zeros(AVG_LEN), 0])
            acc[0] += x[:AVG_LEN]
            acc[1] += 1
    pr = pd.DataFrame(puls, columns=["run", "ts", "sample", "delay_us", "amp", "q"])
    rd = pd.DataFrame(recs)
    av = pd.DataFrame([dict(run=run, file=os.path.basename(fn), cls=k, n=n, **{f"s{i}": y for i, y in enumerate(a)})
                       for k, (a, n) in sums.items()])
    rd.to_parquet(cache.replace(".parquet", "_rec.parquet.tmp"))
    pr.to_parquet(cache.replace(".parquet", "_pul.parquet.tmp"))
    av.to_parquet(cache.replace(".parquet", "_avg.parquet.tmp"))
    for t in ("_rec", "_pul", "_avg"):
        os.replace(cache.replace(".parquet", f"{t}.parquet.tmp"), cache.replace(".parquet", f"{t}.parquet"))
    Path(cache).touch()
    return cache


def extract(ctx, c, max_files=None, workers=None):
    out = ctx.parquet_dir / "bgo_records"
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for run in c["runs"]:
        fl = _files(c, run, max_files)
        print(f"run {run}: {len(fl)} AmBeWaveforms files", flush=True)
        for fn in fl:
            tag = os.path.dirname(fn).rstrip("/").split("/")[-2]
            cache = out / f"{run}_{tag}_{Path(fn).stem}.parquet"
            for rd in c.get("reuse_cache_dirs", []):
                src = Path(rd) / cache.name
                if not cache.exists() and src.exists():
                    for t in ("_rec", "_pul", "_avg"):
                        shutil.copy2(str(src).replace(".parquet", f"{t}.parquet"), str(cache).replace(".parquet", f"{t}.parquet"))
                    shutil.copy2(src, cache)
            jobs.append((fn, run, c, str(cache)))
    with ProcessPoolExecutor(max_workers=workers or c["workers"]) as ex:
        for i, _ in enumerate(ex.map(_process_file, jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} files", flush=True)
    return jobs


def _load(ctx, c, kind):
    d = ctx.parquet_dir / "bgo_records"
    fr = [pd.read_parquet(p) for p in sorted(glob.glob(str(d / f"*_{kind}.parquet")))]
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


def _dedupe(rec, pul):
    rec = rec.sort_values(["run", "file", "ts"]).drop_duplicates(["run", "ts"], keep="first")
    rec = rec[rec.ts > 0]
    keep = set(zip(rec.run, rec.ts))
    pul = pul[[k in keep for k in zip(pul.run, pul.ts)]].drop_duplicates(["run", "ts", "sample"])
    return rec, pul


def _expflat(t, a, tau, cst):
    return a * np.exp(-t / tau) + cst


def summarise(ctx, c, rec, pul):
    rows, spec, delay, fits, blocks = [], [], [], [], []
    lo, hi, w = c["ic_bins"]
    edges = np.arange(lo, hi + w, w)
    bkg = c.get("bkg_run")
    t_lo, t_hi = c["late_start_us"], (DATA_LEN - 361) * NS * 1e-3
    dedges = np.arange(0.0, t_hi + c["delay_bin_us"], c["delay_bin_us"])
    for run, meta in c["runs"].items():
        r = rec[rec.run == run]
        if r.empty:
            continue
        lt = _livetime(r.ts.to_numpy(), c)
        live = lt["live_s"]
        ic, sp = r.IC.to_numpy(), r.second_pulse.to_numpy()
        row = dict(run=run, role=meta.get("role", ""), label=meta.get("label", str(run)), n_records=len(r),
                   span_h=lt["span_s"] / 3600, live_h=live / 3600, tau_s=lt["tau_s"], n_gaps=lt["n_gaps"],
                   lambda_hz=lt["lambda_hz"], r_rec_hz=lt["r_rec_hz"], peak44_IC=nn._peak44(ic),
                   frac_second_pulse=float(sp.mean()), mean_n_pre=float(r.n_pre.mean()),
                   mean_n_late=float(r.n_late.mean()), frac_late_big=float((r.n_late_big > 0).mean()),
                   sigma_med_adc=float(r.sigma.median()), sigma_quiet_med_adc=float(r.sigma_quiet.median()), peak_amp_med=float(r.peak_amp.median()))
        if "sql_s" in meta:
            row["sql_h"] = meta["sql_s"] / 3600
        for name, a, b in ls.CLASSES:
            n = int(((ic >= a) & (ic < b)).sum())
            row[f"n_{name}"], row[f"rate_{name}_hz"], row[f"rate_{name}_err"] = n, n / live, np.sqrt(n) / live
        g = (ic > 700) & (ic < 1200) & ~sp
        row["n_gate"], row["rate_gate_hz"], row["rate_gate_err"] = int(g.sum()), g.sum() / live, np.sqrt(g.sum()) / live
        for a, b in nn.SUBBANDS:
            n = int(((ic >= a) & (ic < b)).sum())
            row[f"rate_IC{int(a)}-{b if np.isinf(b) else int(b)}_hz"] = n / live
        if bkg is not None and run not in _bkgs(c) and (rec.run == _bkg(c, run)).any():
            gf = nn.gain_fit(ic, rec.loc[rec.run == _bkg(c, run), "IC"].to_numpy())
            row.update(gain_vs_bkg=gf["g"], gain_vs_bkg_err=gf["g_err"], gain_chi2=gf["chi2_min"], gain_ndf=gf["ndf"])
        rows.append(row)
        h = np.histogram(ic, edges)[0]
        spec += [dict(run=run, ic_lo=edges[i], ic_hi=edges[i + 1], n=int(h[i]), rate_hz=h[i] / live,
                      err_hz=np.sqrt(h[i]) / live) for i in range(len(h))]
        p = pul[pul.run == run]
        for band, m in (("small", p.amp < c["big_pulse_adc"]), ("big", p.amp >= c["big_pulse_adc"])):
            for sel, rm in (("all", None), ("gate", g), ("ic44", (ic > 700) & (ic < 1200))):
                pp = p[m]
                nrec = len(r)
                if rm is not None:
                    ts_g = set(r.ts[rm])
                    pp = pp[pp.ts.isin(ts_g)]
                    nrec = int(rm.sum())
                hd = np.histogram(pp.delay_us, dedges)[0]
                delay += [dict(run=run, amp_band=band, records=sel, t_lo=dedges[i], t_hi=dedges[i + 1], n=int(hd[i]),
                               n_records=nrec, per_record_per_us=hd[i] / nrec / c["delay_bin_us"],
                               err=np.sqrt(hd[i]) / nrec / c["delay_bin_us"]) for i in range(len(hd))]
                cen = 0.5 * (dedges[1:] + dedges[:-1])
                mk = (cen >= t_lo) & (cen < t_hi - 1)
                y = hd[mk].astype(float)
                if y.sum() < 30:
                    continue
                try:
                    pf, cv = optimize.curve_fit(_expflat, cen[mk] - t_lo, y, p0=(max(y[0] - y[-5:].mean(), 1), 5.0,
                                                                                 max(y[-5:].mean(), 0.1)),
                                                sigma=np.sqrt(np.maximum(y, 1)), bounds=([0, 0.05, 0], [np.inf, 200, np.inf]))
                    e = np.sqrt(np.diag(cv))
                    chi = float((((y - _expflat(cen[mk] - t_lo, *pf)) / np.sqrt(np.maximum(y, 1))) ** 2).sum())
                    fits.append(dict(run=run, amp_band=band, records=sel, t_from_us=t_lo, n_records=nrec,
                                     A_at_t_from_per_record_per_us=pf[0] / nrec / c["delay_bin_us"],
                                     A_err=e[0] / nrec / c["delay_bin_us"], tau_us=pf[1], tau_err=e[1],
                                     flat_per_record_per_us=pf[2] / nrec / c["delay_bin_us"],
                                     flat_err=e[2] / nrec / c["delay_bin_us"],
                                     excess_per_record=pf[0] * pf[1] / nrec / c["delay_bin_us"], chi2=chi,
                                     ndf=int(mk.sum()) - 3))
                except (RuntimeError, ValueError):
                    pass
        t = np.sort(r.ts.to_numpy()) / 1e9
        t0 = t[0]
        nb = int(np.ceil((t[-1] - t0) / (c["block_h"] * 3600))) or 1
        for i in range(nb):
            s = (r.ts / 1e9 >= t0 + i * c["block_h"] * 3600) & (r.ts / 1e9 < t0 + (i + 1) * c["block_h"] * 3600)
            if s.sum() < 50:
                continue
            lb = _livetime(r.ts[s].to_numpy(), c, tau=lt["tau_s"])
            icb = r.IC[s].to_numpy()
            blocks.append(dict(run=run, block=i, t_h=(i + 0.5) * c["block_h"], live_s=lb["live_s"], n=int(s.sum()),
                               rate_hz=s.sum() / lb["live_s"],
                               rate_gamma_hz=((icb > 700) & (icb < 1200)).sum() / lb["live_s"],
                               rate_cosmic_hz=(icb >= nn.IC_COSMIC).sum() / lb["live_s"],
                               rate_low_hz=(icb < 300).sum() / lb["live_s"]))
    S = pd.DataFrame(rows)
    sp = pd.DataFrame(spec)
    if bkg is not None and (sp.run == bkg).any():
        ex = []
        for run in S.run:
            rb = _bkg(c, run)
            if run in _bkgs(c) or not (sp.run == rb).any():
                continue
            b = sp[sp.run == rb].set_index("ic_lo")
            a = sp[sp.run == run].set_index("ic_lo")
            ex.append(pd.DataFrame(dict(run=run, ic_lo=a.index, ic_hi=a.ic_hi, excess_hz=a.rate_hz - b.rate_hz,
                                        err_hz=np.hypot(a.err_hz, b.err_hz))).reset_index(drop=True))
        ex = pd.concat(ex, ignore_index=True) if ex else pd.DataFrame()
    else:
        ex = pd.DataFrame()
    out = dict(run_summary=S, ic_spectra=sp, ic_excess=ex, second_pulse_delay=pd.DataFrame(delay),
               late_pulse_fits=pd.DataFrame(fits), rate_blocks=pd.DataFrame(blocks))
    for k, df in out.items():
        df.to_csv(ctx.csv_path(k), index=False)
        print(f"wrote {ctx.csv_path(k)}", flush=True)
    return out


STYLE = {"above": dict(color=ls.COLORS[0], marker=ls.MARKERS[0]), "outside": dict(color=ls.COLORS[1], marker=ls.MARKERS[1]),
         "outside2": dict(color=ls.COLORS[2], marker=ls.MARKERS[2]), "nosource": dict(color=ls.COLORS[3], marker=ls.MARKERS[3]),
         "v4_nosource": dict(color="k", marker="v"), "v4_source": dict(color="#2ca02c", marker="P"),
         "v4_source2": dict(color="#d62728", marker="X")}


def _st(meta):
    return STYLE.get(meta.get("style", meta.get("role", "")), dict(color="k", marker="o"))


def _steps(ax, edges, y, err, st, label):
    edges, y, err = np.asarray(edges, float), np.asarray(y, float), np.asarray(err, float)
    ax.stairs(y, edges, color=st["color"], lw=1.3, label=label)
    ax.errorbar(0.5 * (edges[1:] + edges[:-1]), y, err, ls="none", color=st["color"], lw=0.8, alpha=0.6)


def _ctxline(c):
    if "context_line" in c:
        return c["context_line"]
    return f"AmBe2.0v3-era runs, prod1208 TA 052f264, {c['record_prefix'].rstrip('_')} channel = BGO small PMT"


def plots(ctx, c, out, rec, pul):
    S, sp, ex, dl, bl = (out[k] for k in ("run_summary", "ic_spectra", "ic_excess", "second_pulse_delay", "rate_blocks"))
    lab = {r: c["runs"][r].get("label", str(r)) for r in c["runs"]}

    fig, ax = plt.subplots()
    for run in S.run:
        d = sp[sp.run == run]
        _steps(ax, np.r_[d.ic_lo, d.ic_hi.iloc[-1]], d.rate_hz, d.err_hz, _st(c["runs"][run]), lab[run])
    ax.set_yscale("log"); ax.set_xlabel("IC (BGO small PMT, IC units)"); ax.set_ylabel("rate per live-second per bin [Hz]")
    ax.legend(frameon=False)
    two_titles(fig, "BGO IC spectrum per live-second", _ctxline(c) + f", bin {c['ic_bins'][2]:.0f}")
    save_plot(fig, ctx, "bgo_ic_rate_spectra")

    if not ex.empty:
        fig, ax = plt.subplots()
        for run in ex.run.unique():
            d = ex[ex.run == run]
            _steps(ax, np.r_[d.ic_lo, d.ic_hi.iloc[-1]], d.excess_hz, d.err_hz, _st(c["runs"][run]), lab[run])
        ax.set_xlim(-500, 6000); ax.set_xlabel("IC"); ax.set_ylabel("source run minus no-source rate [Hz / bin]")
        ax.legend(frameon=False)
        bk = sorted(b for b in _bkgs(c) if b is not None)
        two_titles(fig, f"Source-induced BGO IC spectrum (minus run {bk[0]})" if len(bk) == 1 else
                   f"Source-induced BGO IC spectrum (minus its no-source run: {', '.join(map(str, bk))})", _ctxline(c))
        save_plot(fig, ctx, "bgo_ic_excess")

    for band in ("big", "small"):
        for sel in ("all", "ic44"):
            fig, ax = plt.subplots()
            for run in S.run:
                d = dl[(dl.run == run) & (dl.amp_band == band) & (dl.records == sel) & (dl.t_lo >= 0.5)]
                _steps(ax, np.r_[d.t_lo, d.t_hi.iloc[-1]], d.per_record_per_us, d.err, _st(c["runs"][run]), lab[run])
            ax.set_yscale("log"); ax.set_xlabel("delay after the main BGO pulse [µs]")
            ax.set_ylabel("pulses per record per µs"); ax.legend(frameon=False)
            amp = f"amplitude ≥ {c['big_pulse_adc']:.0f} ADC" if band == "big" else f"amplitude < {c['big_pulse_adc']:.0f} ADC"
            rs = "all records" if sel == "all" else "records with IC 700-1200 (no 2nd-pulse veto)"
            two_titles(fig, f"Later pulses in the record, {amp}", _ctxline(c) + f", {rs}, threshold quiet baseline + σ + "
                       f"{c['late_thr_adc']:.0f} ADC")
            save_plot(fig, ctx, f"bgo_late_pulse_delay_{band}_{sel}")

    fig, ax = plt.subplots()
    e = np.arange(0, 400, 4)
    for run in S.run:
        p = pul[(pul.run == run) & (pul.delay_us >= c["late_start_us"])]
        n = int((rec.run == run).sum())
        h = np.histogram(p.amp, e)[0]
        _steps(ax, e, h / n, np.sqrt(h) / n, _st(c["runs"][run]), lab[run])
    ax.set_yscale("log"); ax.set_xlabel("pulse amplitude [ADC]"); ax.set_ylabel("pulses per record per 4 ADC")
    ax.legend(frameon=False)
    two_titles(fig, f"Amplitude of later pulses (delay ≥ {c['late_start_us']:.0f} µs)", _ctxline(c))
    save_plot(fig, ctx, "bgo_late_pulse_amplitude")

    av = _load(ctx, c, "avg")
    if not av.empty:
        cols = [f"s{i}" for i in range(AVG_LEN)]
        g = av.groupby(["run", "cls"])
        tot = g[cols].sum()
        n = g["n"].sum()
        t = np.arange(AVG_LEN) * NS * 1e-3
        classes = [k for k in nn.CLASS_NAMES if k in set(av.cls)]
        fig, axs = plt.subplots(2, (len(classes) + 1) // 2, figsize=(4 * ((len(classes) + 1) // 2), 7), squeeze=False)
        for ax, cl in zip(axs.flat, classes):
            for run in S.run:
                if (run, cl) not in n.index:
                    continue
                y = tot.loc[(run, cl)].to_numpy() / n.loc[(run, cl)]
                st = _st(c["runs"][run])
                ax.plot(t, y, color=st["color"], lw=1.2, label=lab[run])
            ax.set_title(cl, fontsize=10); ax.set_xlabel("time in record [µs]"); ax.set_ylabel("mean ADC above baseline")
        axs.flat[0].legend(frameon=False, fontsize=8)
        for ax in list(axs.flat)[len(classes):]:
            ax.axis("off")
        two_titles(fig, "Average BGO waveform per IC class", _ctxline(c) + ", first 8 µs of the record")
        save_plot(fig, ctx, "bgo_average_waveforms")

    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=False)
    for ax, col, name in zip(axs.flat, ("rate_hz", "rate_gamma_hz", "rate_cosmic_hz", "rate_low_hz"),
                             ("all triggers", "IC 700-1200", "IC ≥ 3000", "IC < 300")):
        for run in S.run:
            d = bl[bl.run == run]
            st = _st(c["runs"][run])
            ax.errorbar(d.t_h, d[col], np.sqrt(d[col] * d.live_s) / d.live_s, ls="none", ms=4, label=lab[run], **st)
        ax.set_title(name, fontsize=10); ax.set_xlabel("hours since run start"); ax.set_ylabel("rate per live-second [Hz]")
    axs.flat[0].legend(frameon=False, fontsize=8)
    two_titles(fig, "BGO trigger rate vs time in run", _ctxline(c) + f", {c['block_h']:.0f} h blocks")
    save_plot(fig, ctx, "bgo_rate_vs_time")


BANDS = [(n, a, b) for n, a, b in ls.CLASSES] + [(f"IC{int(a)}-{'inf' if np.isinf(b) else int(b)}", a, b)
                                                  for a, b in nn.SUBBANDS]


def _live(c, rec):
    return {run: _livetime(rec.loc[rec.run == run, "ts"].to_numpy(), c)["live_s"] for run in c["runs"]
            if (rec.run == run).any()}


def _gpeak(x, lo, hi, w, half, smax, const):
    x = x[(x > lo) & (x < hi)]
    if len(x) < 200:
        return np.nan, np.nan, np.nan
    h, e = np.histogram(x, np.arange(lo, hi + w, w))
    cen = 0.5 * (e[1:] + e[:-1])
    m = cen[np.argmax(np.convolve(h, np.ones(5) / 5, "same"))]
    k = np.abs(cen - m) < half
    if const:
        f = lambda z, a, mu, s, b: a * np.exp(-0.5 * ((z - mu) / s) ** 2) + b  # noqa: E731
        p0, lb, ub = [h[k].max(), m, smax / 3, h[k].min()], [0, m - half, w, 0], [np.inf, m + half, smax, np.inf]
    else:
        f = lambda z, a, mu, s: a * np.exp(-0.5 * ((z - mu) / s) ** 2)  # noqa: E731
        p0, lb, ub = [h[k].max(), m, smax / 3], [0, m - half, w], [np.inf, m + half, smax]
    try:
        p, cv = optimize.curve_fit(f, cen[k], h[k], p0=p0, bounds=(lb, ub), sigma=np.sqrt(np.maximum(h[k], 1)))
        return float(p[1]), float(np.sqrt(cv[1, 1])), float(p[2])
    except (RuntimeError, ValueError):
        return float(m), np.nan, np.nan


def _band_rates(ic, live, scale=1.0):
    x = ic * scale
    return {n: (int(((x >= a) & (x < b)).sum()), ((x >= a) & (x < b)).sum() / live) for n, a, b in BANDS}


def synthesis(ctx, c, rec, pul):
    live = _live(c, rec)
    ref = c.get("gain_ref", 5778)
    bks = _bkgs(c)
    rows = []
    for run in live:
        ic = rec.loc[rec.run == run, "IC"].to_numpy()
        isb, b = run in bks, _bkg(c, run)
        p44, p44e, p44s = _gpeak(ic, 600, 1400, 20, 250, 500, False)
        mu, mue, mus = _gpeak(ic, 5000, 10500, 250, 1500, 2500, True)
        gc = nn.gain_fit(ic, rec.loc[rec.run == b, "IC"].to_numpy()) if not isb else dict(g=1.0, g_err=0.0)
        rows.append(dict(run=run, bkg=b if not isb else run, live_s=live[run], peak44=p44 if not isb else np.nan,
                         peak44_err=p44e if not isb else np.nan, peak44_sigma=p44s if not isb else np.nan,
                         muon_peak=mu, muon_err=mue, muon_sigma=mus, g_cosmic_vs_bkg=gc["g"], g_cosmic_err=gc["g_err"]))
    G = pd.DataFrame(rows).set_index("run")
    G["resolution44"] = G.peak44_sigma / G.peak44
    G["muon_over_peak44"] = G.muon_peak / G.peak44
    G["scale_peak44"] = G.loc[ref, "peak44"] / G.peak44
    G["scale_muon"] = G.loc[ref, "muon_peak"] / G.muon_peak
    G["scale_cosmic"] = G.loc[ref, "g_cosmic_vs_bkg"] / G.g_cosmic_vs_bkg
    for bb in bks & set(live):
        sf = c["runs"][bb].get("scale_from")
        G.loc[bb, "scale_peak44"] = G.loc[sf, "scale_peak44"] if sf in G.index else G.loc[bb, "scale_muon"]
    rb_ref = G.loc[ref, "bkg"]
    for run in G.index:
        if G.loc[run, "bkg"] != rb_ref:
            G.loc[run, "scale_cosmic"] = G.loc[G.loc[run, "bkg"], "scale_peak44"] / G.loc[run, "g_cosmic_vs_bkg"]
    G.reset_index().to_csv(ctx.csv_path("gain_match"), index=False)
    print(f"wrote {ctx.csv_path('gain_match')}", flush=True)

    ex, lt = [], []
    for meth in ("none", "peak44", "muon", "cosmic"):
        sc = {r: 1.0 if meth == "none" else G.loc[r, f"scale_{meth}"] for r in live}
        br = {r: _band_rates(rec.loc[rec.run == r, "IC"].to_numpy(), live[r], sc[r]) for r in live}
        for r in live:
            bkg = int(G.loc[r, "bkg"])
            for n, _, _ in BANDS:
                k, rate = br[r][n]
                kb, rb = br[bkg][n]
                e, eb = np.sqrt(k) / live[r], np.sqrt(kb) / live[bkg]
                ex.append(dict(run=r, bkg=bkg, method=meth, scale=sc[r], band=n, n=k, rate_hz=rate, err_hz=e,
                               excess_hz=rate - rb if r != bkg else 0.0, excess_err=np.hypot(e, eb) if r != bkg else 0.0))
                if r != bkg and n.startswith("IC") and n != "IC<0":
                    d, de = rate - rb, np.hypot(e, eb)
                    lt.append(dict(run=r, bkg=bkg, method=meth, band=n, rate_src_hz=rate, rate_bkg_hz=rb, diff_hz=d, diff_err=de,
                                   ratio=rate / rb if rb > 0 else np.nan,
                                   ratio_err=(rate / rb) * np.hypot(1 / np.sqrt(max(k, 1)), 1 / np.sqrt(max(kb, 1))) if rb > 0 else np.nan,
                                   pull=d / de if de > 0 else np.nan, src_frac=d / rate if rate > 0 else np.nan,
                                   src_frac_ul95=max(d + 1.645 * de, 0) / rate if rate > 0 else np.nan))
    E = pd.DataFrame(ex)
    E.to_csv(ctx.csv_path("ic_excess_gainmatched"), index=False)
    L = pd.DataFrame(lt)
    comb = []
    multi = L.bkg.nunique() > 1
    for (meth, band, bkg), g in L.groupby(["method", "band", "bkg"]):
        w = 1 / g.diff_err ** 2
        d, de = float((g.diff_hz * w).sum() / w.sum()), float(1 / np.sqrt(w.sum()))
        rs = float(g.rate_src_hz.mean())
        comb.append(dict(run=f"combined_{bkg}" if multi else "combined", bkg=bkg, method=meth, band=band, rate_src_hz=rs,
                         rate_bkg_hz=float(g.rate_bkg_hz.iloc[0]),
                         diff_hz=d, diff_err=de, ratio=np.nan, ratio_err=np.nan, pull=d / de, src_frac=d / rs,
                         src_frac_ul95=max(d + 1.645 * de, 0) / rs, chi2_runs=float((((g.diff_hz - d) / g.diff_err) ** 2).sum()),
                         ndf_runs=len(g) - 1))
    L = pd.concat([L, pd.DataFrame(comb)], ignore_index=True)
    L.to_csv(ctx.csv_path("longtail_test"), index=False)
    if c.get("tail_shape_test"):
        _tail_shape(ctx, c, rec, G, live)
    for k in ("ic_excess_gainmatched", "longtail_test"):
        print(f"wrote {ctx.csv_path(k)}", flush=True)

    icb = c.get("late_ic_bins", [-1e9, 0, 100, 300, 700, 1200, 3000, 6000, 1e12])
    win = c.get("late_windows_us", [[3, 10], [10, 30], [30, 65]])
    lv = []
    pp = pul.loc[pul.amp < c["big_pulse_adc"], ["run", "ts", "delay_us"]].copy()
    wc = [f"w{t0}_{t1}" for t0, t1 in win]
    for (t0, t1), k in zip(win, wc):
        pp[k] = ((pp.delay_us >= t0) & (pp.delay_us < t1)).astype(int)
    cnt = pp.groupby(["run", "ts"])[wc].sum()
    rr = rec[["run", "ts", "IC"]].join(cnt, on=["run", "ts"]).fillna({k: 0 for k in wc})
    for run in live:
        r = rr[rr.run == run]
        for a, b in zip(icb[:-1], icb[1:]):
            s = r[(r.IC >= a) & (r.IC < b)]
            if len(s) < 2:
                continue
            row = dict(run=run, ic_lo=a, ic_hi=b, n_records=len(s), ic_mean=float(s.IC.mean()))
            for (t0, t1), k in zip(win, wc):
                row[f"pulses_{t0}_{t1}us_per_record_per_us"] = float(s[k].mean()) / (t1 - t0)
                row[f"err_{t0}_{t1}us"] = float(s[k].std(ddof=1) / np.sqrt(len(s))) / (t1 - t0)
            lv.append(row)
    LV = pd.DataFrame(lv)
    LV.to_csv(ctx.csv_path("late_vs_ic"), index=False)
    print(f"wrote {ctx.csv_path('late_vs_ic')}", flush=True)

    ws = []
    av = _load(ctx, c, "avg")
    if not av.empty:
        cols = [f"s{i}" for i in range(AVG_LEN)]
        g = av.groupby(["run", "cls"])
        tot, n = g[cols].sum(), g["n"].sum()
        for (run, cl), nn_ in n.items():
            y = tot.loc[(run, cl)].to_numpy() / nn_
            pk = int(np.argmax(y[250:1200])) + 250
            amp = float(y[pk])
            above = np.flatnonzero(y[250:1200] >= amp / 2) + 250
            s0, s1 = max(pk - 50, 0), min(pk + 1500, AVG_LEN)
            area = float(y[s0:s1].sum())
            tail = float(y[pk + int(1000 / NS):s1].sum())
            t = np.arange(pk + int(100 / NS), pk + int(1500 / NS))
            yy = y[t]
            ok = yy > max(amp * 0.01, 0.05)
            tau = np.nan
            if ok.sum() > 20:
                sl = np.polyfit((t[ok] - pk) * NS, np.log(yy[ok]), 1)[0]
                tau = -1.0 / sl if sl < 0 else np.nan
            ws.append(dict(run=run, cls=cl, n=int(nn_), peak_sample=pk, peak_adc=amp,
                           fwhm_ns=float((above[-1] - above[0] + 1) * NS) if len(above) else np.nan,
                           area_frac_after_1us=tail / area if area > 0 else np.nan, tau_tail_ns=tau))
    pd.DataFrame(ws).to_csv(ctx.csv_path("waveform_shape"), index=False)
    print(f"wrote {ctx.csv_path('waveform_shape')}", flush=True)

    mc = c.get("mc_neutron_features")
    if mc and os.path.exists(mc):
        d = pd.read_parquet(mc)
        ngen = c.get("mc_neutron_generated", 50000)
        thr_frac = c.get("mc_delayed_thr_frac", 10.0 / 15.0)
        tt = d.trigger_time
        mcrows = [dict(source="mc_neutron_isotropic_in_tank", quantity="frac_edep_gt14MeV", value=(d.bgo_edep > 14).sum() / ngen,
                       n=int((d.bgo_edep > 14).sum()), denom=ngen),
                  dict(source="mc_neutron_isotropic_in_tank", quantity="frac_edep_gt5p7MeV", value=(d.bgo_edep > 5.7).sum() / ngen,
                       n=int((d.bgo_edep > 5.7).sum()), denom=ngen),
                  dict(source="mc_neutron_isotropic_in_tank", quantity="frac_selftrig_3_65us", value=((tt > 3000) & (tt < 65000)).sum() / ngen,
                       n=int(((tt > 3000) & (tt < 65000)).sum()), denom=ngen)]
        gthr = c.get("mc_emul_thr_mcmv", 11.6)
        ingate = lambda x: (x.IC_scaled > 700) & (x.IC_scaled < 1200) & (x.peak_amp >= gthr)  # noqa: E731
        for lab, sel in (("prompt_le3us", (tt >= 0) & (tt <= 3000)), ("delayed_gt3us", tt > 3000)):
            k = int((ingate(d) & sel).sum())
            mcrows.append(dict(source="mc_neutron_isotropic_in_tank", quantity=f"frac_gate_trigger_{lab}", value=k / ngen, n=k, denom=ngen,
                               note="per AmBe neutron; gate = IC_scaled 700-1200 above the emulated threshold"))
        g44 = c.get("mc_gamma44_features")
        if g44 and os.path.exists(g44):
            gd = pd.read_parquet(g44)
            k = int(ingate(gd).sum())
            w = c.get("mc_gamma44_cone_weight", 0.0219)
            mcrows.append(dict(source="mc_gamma44_cone_in_tank", quantity="p_gate_per_isotropic_gamma", value=w * k / c.get("mc_gamma44_generated", 50000),
                               n=k, denom=c.get("mc_gamma44_generated", 50000),
                               note=f"cone weight {w}; lower bound if gammas outside the 17 deg cone reach the BGO. "
                                    "Mixing with the neutron sample is a rough estimate only (12/03 decision: neutron sample = shapes)"))
        for run in live:
            r = rec[(rec.run == run) & (rec.IC > 700) & (rec.IC < 1200)]
            thr = thr_frac * float(rec.loc[rec.run == run, "peak_amp"].median())
            p = pul[(pul.run == run) & pul.ts.isin(set(r.ts)) & (pul.delay_us >= 3) & (pul.delay_us < 65) & (pul.amp >= thr)]
            k = p.ts.nunique()
            mcrows.append(dict(source=f"data_{run}", quantity="frac_ic44_records_with_pulse_3_65us_ge_10mVeq",
                               value=k / max(len(r), 1), n=int(k), denom=int(len(r)), thr_adc=thr))
        pd.DataFrame(mcrows).to_csv(ctx.csv_path("mc_neutron_bgo_checks"), index=False)
        print(f"wrote {ctx.csv_path('mc_neutron_bgo_checks')}", flush=True)

    if any("era" in m for m in c["runs"].values()):
        _shape_check(ctx, c, rec, G, live)
        if c.get("shape_ref_smear"):
            _shape_check(ctx, c, rec, G, live, smear=True)

    fig, axs = plt.subplots(1, len(win), figsize=(4.2 * len(win), 4.2), squeeze=False)
    for ax, (t0, t1) in zip(axs.flat, win):
        for run in live:
            d = LV[LV.run == run]
            d = d[d.ic_lo > -1e8]
            ax.errorbar(d.ic_mean, d[f"pulses_{t0}_{t1}us_per_record_per_us"], d[f"err_{t0}_{t1}us"], ls="-", lw=0.8, ms=4,
                        label=c["runs"][run].get("label", str(run)), **_st(c["runs"][run]))
        ax.set_xscale("symlog", linthresh=100); ax.set_yscale("log")
        ax.set_xlabel("IC of the main pulse"); ax.set_ylabel("small pulses per record per µs"); ax.set_title(f"{t0}-{t1} µs", fontsize=10)
    axs.flat[0].legend(frameon=False, fontsize=8)
    two_titles(fig, "Delayed small pulses vs main-pulse charge", _ctxline(c) + f", amplitude < {c['big_pulse_adc']:.0f} ADC")
    save_plot(fig, ctx, "bgo_late_vs_ic")
    return G, E, L


def _tail_shape(ctx, c, rec, G, live):
    from scipy.stats import chi2 as chi2d
    sb = [(a, b) for a, b in nn.SUBBANDS]
    cnt = {}
    for r in live:
        x = rec.loc[rec.run == r, "IC"].to_numpy() * G.loc[r, "scale_cosmic"]
        cnt[r] = np.array([((x >= a) & (x < b)).sum() for a, b in sb], float)
    bks = _bkgs(c)
    groups = {}
    for r in live:
        if r not in bks:
            groups.setdefault(int(G.loc[r, "bkg"]), []).append(r)
    rows = []
    for name, k, b in [(str(r), cnt[r], int(G.loc[r, "bkg"])) for r in live if r not in bks] + \
                      [(f"combined_{b}", sum(cnt[r] for r in rs), b) for b, rs in groups.items()]:
        kb = cnt[b]
        tab = np.vstack([k, kb])
        exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
        ch = float(((tab - exp) ** 2 / exp).sum())
        row = dict(sample=name, bkg=b, n_tail=int(k.sum()), n_tail_bkg=int(kb.sum()), chi2_shape=ch, ndf=len(sb) - 1,
                   p_shape=float(chi2d.sf(ch, len(sb) - 1)))
        for (a, bb), ki, kbi in zip(sb, k, kb):
            n = f"IC{int(a)}-{'inf' if np.isinf(bb) else int(bb)}"
            fs, fb = ki / k.sum(), kbi / kb.sum()
            row[f"frac_{n}"], row[f"frac_bkg_{n}"] = fs, fb
            row[f"frac_ratio_{n}"] = fs / fb
            row[f"frac_ratio_{n}_err"] = fs / fb * np.sqrt(1 / max(ki, 1) - 1 / k.sum() + 1 / max(kbi, 1) - 1 / kb.sum())
        n0 = f"IC{int(sb[0][0])}-{int(sb[0][1])}"
        f0b, r0, e0 = row[f"frac_bkg_{n0}"], row[f"frac_ratio_{n0}"], row[f"frac_ratio_{n0}_err"]
        row["src_share_ul95_if_in_lowest_band"] = max(r0 - 1 + 1.645 * e0, 0.0) * f0b / (1 - f0b)
        rows.append(row)
    pd.DataFrame(rows).to_csv(ctx.csv_path("longtail_shape"), index=False)
    lrows = []
    for r in live:
        ts = rec.loc[rec.run == r, "ts"].to_numpy()
        q = ls.livetime(ts, c["gap_s"])
        e = _livetime(ts, dict(c, tau_method="emg"))
        lrows.append(dict(run=r, bkg=int(G.loc[r, "bkg"]), n_readouts=q["n_readouts"], span_s=q["span_s"], tau_quantile_s=q["tau_s"],
                          tau_emg_s=e["tau_s"], live_quantile_s=q["live_s"], live_emg_s=e["live_s"],
                          live_frac_emg=e["live_s"] / q["gapcut_s"], n_tail_cosmicscaled=int(cnt[r].sum())))
    T = pd.DataFrame(lrows).set_index("run")
    for m in ("quantile", "emg"):
        T[f"tail_rate_{m}_hz"] = T.n_tail_cosmicscaled / T[f"live_{m}_s"]
        T[f"tail_ratio_vs_bkg_{m}"] = T[f"tail_rate_{m}_hz"] / T.bkg.map(T[f"tail_rate_{m}_hz"])
    T["tail_ratio_stat_err"] = T.tail_ratio_vs_bkg_emg * np.sqrt(1 / T.n_tail_cosmicscaled + 1 / T.bkg.map(T.n_tail_cosmicscaled))
    T["dlive_per_10ms_rel"] = 0.010 * T.n_readouts / T.live_emg_s
    T.reset_index().to_csv(ctx.csv_path("livetime_check"), index=False)
    for k in ("longtail_shape", "livetime_check"):
        print(f"wrote {ctx.csv_path(k)}", flush=True)


def _icscan_vs_shape(ctx, c, G, edges, cen, O, Oe, T, Te, sfx=""):
    d = pd.read_csv(c["icscan_csv"])
    d = d[d.position == c.get("icscan_position", "port5_sum")].sort_values("ic_min")
    s = float(G.loc[c["icscan_gain_from"], "scale_peak44"]) if "icscan_gain_from" in c else 1.0
    rows = []
    for _, q in d.iterrows():
        k = (cen > q.ic_min * s) & (cen < q.ic_max * s)
        t, o = T[k].sum(), O[k].sum()
        te, oe = np.sqrt((Te[k] ** 2).sum()), np.sqrt((Oe[k] ** 2).sum())
        r = t / o
        re_ = r * np.hypot(te / t, oe / o)
        rows.append(dict(ic_lo=q.ic_min, ic_hi=q.ic_max, n_triggers=int(q.ambe_triggers), eff=q.efficiency, eff_err=q.eff_err_binom,
                         ratio_tank_outside=r, ratio_err=re_, extra_frac=1 - 1 / r, extra_frac_err=re_ / r ** 2))
    D = pd.DataFrame(rows)
    x, xe, y, ye = D.extra_frac.to_numpy(), D.extra_frac_err.to_numpy(), D.eff.to_numpy(), D.eff_err.to_numpy()
    m = D.ic_lo.to_numpy() >= c.get("icscan_fit_from", 750)
    lo = ~m
    fits = []
    for name, bfix in (("b_free", None), ("b_0", 0.0)):
        p, b = float(np.average(y[m], weights=1 / ye[m] ** 2)), 0.0 if bfix is not None else 0.1
        for _ in range(5):
            w = 1 / (ye ** 2 + ((b - p) * xe) ** 2)
            if bfix is None:
                A = np.vstack([1 - x, x]).T
                cov = np.linalg.inv(A[m].T @ (A[m] * w[m][:, None]))
                p, b = cov @ (A[m].T @ (w[m] * y[m]))
                pe, be = np.sqrt(np.diag(cov))
            else:
                A = (1 - x)
                p = float((A * w * (y - bfix * x))[m].sum() / (A * A * w)[m].sum())
                pe, be, b = float(1 / np.sqrt((A * A * w)[m].sum())), np.nan, bfix
        pred = p * (1 - x) + b * x
        D[f"pred_{name}"] = pred
        fits.append(dict(model=name, fit_from=c.get("icscan_fit_from", 750), plateau=p, plateau_err=pe, b_noneutron=b, b_err=be,
                         chi2_fit=float((((y - pred) ** 2) * w)[m].sum()), ndf_fit=int(m.sum()) - (2 if bfix is None else 1),
                         chi2_low_noneutron=float((((y - pred) ** 2) * w)[lo].sum()),
                         chi2_low_truetag=float((((y - p) ** 2) / ye ** 2)[lo].sum()), n_low=int(lo.sum()), gain_scale=s))
    D["pred_truetag"] = fits[0]["plateau"]
    D.to_csv(ctx.csv_path("icscan_vs_shape" + sfx), index=False)
    pd.DataFrame(fits).to_csv(ctx.csv_path("icscan_shape_fit" + sfx), index=False)
    for k in ("icscan_vs_shape" + sfx, "icscan_shape_fit" + sfx):
        print(f"wrote {ctx.csv_path(k)}", flush=True)
    xc = 0.5 * (D.ic_lo + D.ic_hi)
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.2], hspace=0.05))
    ax.errorbar(xc, y, ye, fmt="o", color="k", ms=4, label="data: neutron-bearing fraction (IC-window scan)")
    F = pd.DataFrame(fits).set_index("model")
    ax.plot(xc, D.pred_b_free, color="tab:blue", lw=1.6,
            label=f"plateau × (1 − x) + b·x, x from the tank/outside shape (b = {F.loc['b_free', 'b_noneutron']:.2f})")
    ax.plot(xc, D.pred_b_0, color="0.5", lw=1.2, ls="--", label="same with b = 0")
    lo_ = D.ic_lo < c.get("icscan_fit_from", 750)
    ax.plot(xc[lo_ | (D.ic_lo == c.get("icscan_fit_from", 750))], D.pred_truetag[lo_ | (D.ic_lo == c.get("icscan_fit_from", 750))],
            color="tab:orange", lw=1.2, label="low side: extra triggers carry a neutron (plateau)")
    ax.set_ylabel("neutron-bearing fraction of AmBe triggers"); ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    rx.errorbar(xc, D.pred_b_free / y, ye / y * D.pred_b_free / y, fmt="o", color="tab:blue", ms=3)
    for v in (0.5, 1, 1.5):
        rx.axhline(v, ls=":", color="0.5", lw=0.8)
    rx.set_ylim(0.75, 1.25); rx.set_ylabel("model / data"); rx.set_xlabel("IC_adjusted slice centre (raw, as in the scan)")
    two_titles(fig, "Efficiency cliff above IC 1250 vs the extra in-tank BGO triggers",
               f"IC-window scan AmBe 2.0v4 Port 5 centre (50-wide slices); shape: in-tank / outside runs, gain ×{s:.3f}; "
               f"fit IC ≥ {c.get('icscan_fit_from', 750)}")
    save_plot(fig, ctx, "bgo_icscan_vs_shape" + sfx)


def _excess_gm(c, rec, G, live, run, edges):
    b = int(G.loc[run, "bkg"])
    hr = np.histogram(rec.loc[rec.run == run, "IC"] * G.loc[run, "scale_peak44"], edges)[0]
    hb = np.histogram(rec.loc[rec.run == b, "IC"] * G.loc[b, "scale_peak44"], edges)[0]
    return hr / live[run] - hb / live[b], np.sqrt(hr / live[run] ** 2 + hb / live[b] ** 2)


def _shape_check(ctx, c, rec, G, live, smear=False):
    ref_era = c.get("shape_ref_era", "outside")
    core = c.get("shape_core", [850, 1050])
    wins = c.get("shape_windows", [[700, 1200], [800, 1250]])
    bands = c.get("shape_bands", [[560, 700], [1200, 1400], [1400, 1700], [1700, 2200]])
    edges = np.arange(300, 3010, 10.0)
    cen = 0.5 * (edges[1:] + edges[:-1])
    kc = (cen > core[0]) & (cen < core[1])
    era = {r: c["runs"][r].get("era") for r in live if c["runs"][r].get("era") and r not in _bkgs(c)}
    sh = {}
    sfx, rel = "", 0.0
    if smear:
        res = G.resolution44
        rr = [r for r in era if era[r] == ref_era]
        rt = [r for r in era if era[r] != ref_era]
        wr = np.array([G.loc[r, "live_s"] for r in rr])
        rel = float(np.sqrt(max(np.average(res[rt]) ** 2 - np.average(res[rr], weights=wr) ** 2, 0.0)))
        sg = rel * cen
        M = np.exp(-0.5 * ((cen[:, None] - cen[None, :]) / sg[None, :]) ** 2) / (np.sqrt(2 * np.pi) * sg[None, :]) * np.diff(edges)[0]
        sfx = "_resmatched"
    for r in era:
        y, e = _excess_gm(c, rec, G, live, r, edges)
        if smear and era[r] == ref_era:
            y, e = M @ y, np.sqrt((M ** 2) @ e ** 2)
        n = y[kc].sum()
        sh[r] = (y / n, e / n)

    def comb(rs):
        Y, E = np.array([sh[r][0] for r in rs]), np.array([sh[r][1] for r in rs])
        W = 1 / np.maximum(E, 1e-12) ** 2
        return (Y * W).sum(0) / W.sum(0), 1 / np.sqrt(W.sum(0))

    groups = {f"era_{k}": [r for r in era if era[r] == k] for k in sorted(set(era.values()))}
    O, Oe = comb(groups[f"era_{ref_era}"])
    rows = []
    for name, (Y, Ye) in [(str(r), sh[r]) for r in era] + [(g, comb(rs)) for g, rs in groups.items()]:
        is_run = name.isdigit()
        s = G.loc[int(name), "scale_peak44"] if is_run else 1.0
        row = dict(sample=name, era=era[int(name)] if is_run else name[4:], scale_peak44=s, ref_extra_smear_rel=rel)
        for lo, hi in wins:
            k = (cen > lo * s) & (cen < hi * s)
            tot, d = Y[k].sum(), (Y - O)[k].sum()
            de = np.sqrt((Ye[k] ** 2 + Oe[k] ** 2).sum())
            row[f"extra_frac_raw{lo}_{hi}"] = d / tot
            row[f"extra_frac_raw{lo}_{hi}_err"] = de / tot
            kw = (cen > lo) & (cen < hi)
            row[f"shape_chi2_gm{lo}_{hi}"] = float((((Y - O) / np.hypot(Ye, Oe))[kw] ** 2).sum()) if not name.endswith(ref_era) else np.nan
            row[f"shape_ndf_gm{lo}_{hi}"] = int(kw.sum())
        k = (cen > wins[0][0]) & (cen < wins[0][1])
        yw, ow, ew = Y[k] / Y[k].sum(), O[k] / O[k].sum(), np.hypot(Ye[k] / Y[k].sum(), Oe[k] / O[k].sum())
        flat = np.full(k.sum(), 1.0 / k.sum())
        f = float(((yw - ow) * (flat - ow) / ew ** 2).sum() / ((flat - ow) ** 2 / ew ** 2).sum())
        row["flat_frac_gm700_1200"] = f
        row["flat_frac_gm700_1200_err"] = float(1 / np.sqrt(((flat - ow) ** 2 / ew ** 2).sum()))
        for lo, hi in bands:
            kb = (cen > lo) & (cen < hi)
            row[f"excess_vs_ref_gm{lo}_{hi}"] = (Y - O)[kb].sum() / Y[kc].sum()
            row[f"excess_vs_ref_gm{lo}_{hi}_err"] = np.sqrt((Ye[kb] ** 2 + Oe[kb] ** 2).sum()) / Y[kc].sum()
        if is_run:
            r = int(name)
            ic, sp = rec.loc[rec.run == r, "IC"].to_numpy(), rec.loc[rec.run == r, "second_pulse"].to_numpy()
            mu, sg = G.loc[r, "peak44"], G.loc[r, "peak44_sigma"]
            from scipy.stats import norm
            for lo, hi in wins:
                m = (ic > lo) & (ic < hi)
                row[f"n_raw{lo}_{hi}"] = int(m.sum())
                row[f"frac_second_pulse_raw{lo}_{hi}"] = float(sp[m].mean())
                row[f"peak44_acceptance_raw{lo}_{hi}"] = float(norm.cdf((hi - mu) / sg) - norm.cdf((lo - mu) / sg))
        rows.append(row)
    pd.DataFrame(rows).to_csv(ctx.csv_path("gate_window_check" + sfx), index=False)
    print(f"wrote {ctx.csv_path('gate_window_check' + sfx)}", flush=True)
    tank = [r for r in era if era[r] != ref_era]
    if c.get("icscan_csv") and tank:
        _icscan_vs_shape(ctx, c, G, edges, cen, O, Oe, *comb(tank), sfx=sfx)

    fig, (ax, rx) = plt.subplots(2, 1, figsize=(8, 7), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3], hspace=0.05))
    lab = {r: c["runs"][r].get("label", str(r)) for r in c["runs"]}
    ref_lab = {"outside": "outside runs combined", "tank": "in-tank runs combined"}
    st0 = dict(color="0.35", marker="o")
    _steps(ax, edges, O, Oe, st0, ref_lab.get(ref_era, ref_era))
    for r in era:
        if era[r] == ref_era:
            continue
        Y, Ye = sh[r]
        st = _st(c["runs"][r])
        _steps(ax, edges, Y, Ye, st, lab[r])
        rt = np.divide(Y, O, out=np.full_like(Y, np.nan), where=O > 0)
        rx.stairs(rt, edges, color=st["color"], lw=1.2)
    ax.set_yscale("log"); ax.set_ylim(1e-5, None); ax.set_ylabel(f"source minus no-source, per 10 IC\n(normalised in {core[0]}-{core[1]})")
    ax.legend(frameon=False, fontsize=8.5)
    for v in (0.5, 1, 1.5, 2):
        rx.axhline(v, ls=":", color="0.5", lw=0.8)
    rx.set_ylim(0.3, 2.7); rx.set_xlim(400, 2600)
    rx.set_xlabel(f"IC, gain-matched to run {c.get('gain_ref', 5778)} (4.4 MeV peak)"); rx.set_ylabel(f"run / {ref_era}")
    two_titles(fig, f"Source-induced BGO IC shape, in tank vs outside (window {wins[0][0]}-{wins[0][1]})", _ctxline(c))
    if smear:
        rx.set_ylabel(f"run / {ref_era} (×res. {100 * rel:.1f}%)")
    save_plot(fig, ctx, "bgo_ic_shape_tank_vs_outside" + sfx)


def ic_plots(ctx, c, rec):
    live = _live(c, rec)
    bkg = c["bkg_run"]
    lab = {r: c["runs"][r].get("label", str(r)) for r in c["runs"]}
    camp = c.get("campaign_label", "AmBe 2.0v3 era")
    for rng, nb, tag in (((0, 2000), 200, ""), ((0, 12000), 240, "_full")):
        edges = np.linspace(rng[0], rng[1], nb + 1)
        for run in live:
            ic = rec.loc[rec.run == run, "IC"].to_numpy()
            fig, axs = plt.subplots(1, 2, figsize=(12, 5))
            for ax, log in zip(axs, (False, True)):
                ax.hist(ic, bins=edges, alpha=0.7, color="blue", log=log,
                        label=f"Data: {c['runs'][run].get('campaign_label', camp)}, {lab[run]}\n(run {run}, {len(ic):,} records, live {live[run] / 3600:.2f} h)")
                ax.set_xlabel("IC_adjusted"); ax.set_ylabel("Number of Events" + (" (log scale)" if log else ""))
            axs[0].legend(frameon=False, fontsize=8.5, loc="upper right")
            two_titles(fig, f"IC adjusted values, run {run}", _ctxline(c) + f", {nb} bins {rng[0]}-{rng[1]}")
            save_plot(fig, ctx, f"bgo_icplot_run{run}{tag}")
        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        for ax, log in zip(axs, (False, True)):
            for run in live:
                ic = rec.loc[rec.run == run, "IC"].to_numpy()
                s = live[bkg] / live[run]
                h = np.histogram(ic, edges)[0]
                st = _st(c["runs"][run])
                ax.stairs(h * s, edges, color=st["color"], lw=1.2, label=f"{lab[run]} (×{s:.2f})")
            if log:
                ax.set_yscale("log")
            ax.set_xlabel("IC_adjusted"); ax.set_ylabel("Number of Events" + (" (log scale)" if log else ""))
        axs[0].legend(frameon=False, fontsize=8.5, loc="upper right")
        two_titles(fig, f"IC adjusted values, scaled to run {bkg} live time ({live[bkg] / 3600:.2f} h)",
                   _ctxline(c) + f", {nb} bins {rng[0]}-{rng[1]}")
        save_plot(fig, ctx, f"bgo_icplot_overlay{tag}")


def run(ctx, argv=None):
    ap = argparse.ArgumentParser(prog="ambe plots bgoactivity")
    ap.add_argument("--max-files", type=int, default=None, help="test: only the first N files per run")
    ap.add_argument("--plots-only", action="store_true", help="skip extraction, rebuild tables + plots from the cache")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--icplots", action="store_true", help="processor-style IC plots only (from the cache)")
    ap.add_argument("--synthesis", action="store_true",
                    help="gain matching, long-tail test, delayed light vs IC, waveform shape, MC checks (from the cache)")
    args = ap.parse_args(argv or [])
    set_style()
    c = _cfg(ctx)
    if not (args.plots_only or args.icplots or args.synthesis):
        extract(ctx, c, args.max_files, args.workers)
    rec, pul = _dedupe(_load(ctx, c, "rec"), _load(ctx, c, "pul"))
    print(f"{len(rec):,} records, {len(pul):,} later pulses after timestamp dedupe", flush=True)
    if args.icplots or args.synthesis:
        if args.icplots:
            ic_plots(ctx, c, rec)
        if args.synthesis:
            synthesis(ctx, c, rec, pul)
        return
    out = summarise(ctx, c, rec, pul)
    plots(ctx, c, out, rec, pul)


def cli(ctx, argv=None):
    run(ctx, argv)
