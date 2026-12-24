"""Delivered POT per run from BeamFetcherV2 files (Steven's POT_EBV2 csv definition): `ambe tune pot`."""

from __future__ import annotations

import os

from .beam_selection import read_run_list


BEAMFETCHER_DIR = "/pnfs/annie/persistent/processed/BeamFetcherV2"


def delivered_pot(path, horn=(172.0, 178.0), toroid=(0.5, 8.0), daily=False):
    """POT delivered during a run (Steven's POT_EBV2 csv): BeamFetcherV2 BeamTree spills with horn current and
    both toroids inside the windows; returns (E_TOR875, E_TOR860) sums in e12 and spill counts. daily=True adds a
    fifth element: TOR860 e12 of those spills per UTC day (dict date string -> e12)."""
    import uproot
    with uproot.open(path) as f:
        a = f["BeamTree"].arrays(["E_TOR860", "E_TOR875", "E_THCURR"] + (["Timestamp"] if daily else []), library="np")
    t860, t875, h = a["E_TOR860"], a["E_TOR875"], a["E_THCURR"]
    g = ((h > horn[0]) & (h < horn[1]) & (t860 > toroid[0]) & (t860 < toroid[1])
         & (t875 > toroid[0]) & (t875 < toroid[1]))
    out = (float(t875[g].sum()), float(t860[g].sum()), int(len(h)), int(g.sum()))
    if not daily:
        return out
    import numpy as np
    days = (a["Timestamp"][g] // 86_400_000).astype(np.int64)
    u, inv = np.unique(days, return_inverse=True)
    sums = np.bincount(inv, weights=t860[g]) if len(u) else np.array([])
    dates = np.array(u, dtype="datetime64[D]").astype(str)
    return out + (dict(zip(dates, sums.tolist())),)


def plot_cumulative(ctx, daily, analysis_runs=None):
    """Steven's thesis Fig. 2.25 form: cumulative delivered POT versus date, daily POT behind it; with analysis_runs a
    second curve for the runs used in the analysis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from .ambe_ours import STEVEN_RC
    d = daily.assign(date=pd.to_datetime(daily["date"]))
    per_day = d.groupby("date")["E_TOR860[e12]"].sum().sort_index()
    t0, t1 = per_day.index.min(), per_day.index.max()
    with matplotlib.rc_context(STEVEN_RC):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax2 = ax.twinx()
        ax2.bar(per_day.index, per_day.values * 1e12 / 1e18, width=1.0, color="0.8")
        ax2.set_ylabel("daily POT [$10^{18}$]")
        ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
        ax.plot(per_day.index, per_day.cumsum().values * 1e12 / 1e20, color="k", lw=2,
                label=f"all runs in the list ({d.run.nunique()})")
        if analysis_runs:
            s = d[d.run.isin(analysis_runs)].groupby("date")["E_TOR860[e12]"].sum().reindex(per_day.index, fill_value=0)
            ax.plot(per_day.index, s.cumsum().values * 1e12 / 1e20, color="tab:red", lw=2,
                    label=f"runs in this analysis ({d[d.run.isin(analysis_runs)].run.nunique()})")
        ax.set_ylabel("cumulative POT [$10^{20}$]"); ax.set_xlabel("date (UTC)", loc="right")
        ax.set_ylim(bottom=0); ax2.set_ylim(bottom=0)
        ax.legend(loc="upper left", frameon=False)
        tot = per_day.sum() * 1e12
        ax.set_title(f"FY26 delivered POT (TOR860, horn 172-178 kA): runs {d.run.min()}-{d.run.max()}, "
                     f"{t0:%Y-%m-%d} to {t1:%Y-%m-%d}, {tot:.3g} POT", fontsize=13)
        fig.autofmt_xdate()
        fig.tight_layout()
        ctx.plots_dir.mkdir(parents=True, exist_ok=True)
        out = ctx.plots_dir / "pot_cumulative.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
    print(f"  wrote {out}", flush=True)


def cli(ctx, argv=None):
    """ambe tune pot: delivered POT per run from BeamFetcherV2 files -> csv/pot_delivered.csv (Steven's columns,
    usable as inputs.pot_csv); --check REF compares with a reference POT csv on the runs both contain."""
    import argparse
    import pandas as pd
    p = argparse.ArgumentParser(prog="ambe tune pot")
    p.add_argument("--runs", help="comma list of runs (overrides inputs.run_list)")
    p.add_argument("--check", help="reference POT csv (FILE,E_TOR875[e12],E_TOR860[e12]) to compare with")
    p.add_argument("--plots", action="store_true",
                   help="also csv/pot_daily.csv and plots/pot_cumulative.png (cumulative POT vs date, Steven's Fig. 2.25)")
    p.add_argument("--analysis-runs", help="run list file of the runs used in the analysis (second curve in --plots)")
    a = p.parse_args(list(argv or []))
    inp, cuts = ctx.inputs, (ctx.cuts or {}).get("pot", {})
    bdir = inp.get("beamfetcher_dir", BEAMFETCHER_DIR)
    runs = sorted(int(r) for r in a.runs.split(",")) if a.runs else sorted(read_run_list(inp["run_list"]))
    horn, tor = tuple(cuts.get("horn_ka", (172.0, 178.0))), tuple(cuts.get("toroid_e12", (0.5, 8.0)))
    print(f"=== delivered POT: {len(runs)} runs from {bdir}, horn {horn} kA, toroids {tor} e12 ===", flush=True)
    rows, missing, daily = [], [], []
    for r in runs:
        path = os.path.join(bdir, f"beamfetcher_{r}.root")
        if not os.path.exists(path):
            missing.append(r)
            continue
        try:
            res = delivered_pot(path, horn, tor, daily=a.plots)
        except Exception as exc:
            print(f"  run {r}: unreadable BeamFetcherV2 file, skipped ({type(exc).__name__}: {str(exc).splitlines()[0]})",
                  flush=True)
            missing.append(r)
            continue
        p875, p860, n, ng = res[:4]
        if a.plots:
            daily += [{"run": r, "date": k, "E_TOR860[e12]": v} for k, v in res[4].items()]
        rows.append({"FILE": f"beamfetcher_{r}.root", "E_TOR875[e12]": p875, "E_TOR860[e12]": p860,
                     "run": r, "spills": n, "spills_in_window": ng})
    if missing:
        print(f"  no BeamFetcherV2 file for {len(missing)} runs: {missing}", flush=True)
    ctx.csv_dir.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(ctx.csv_path("pot_delivered"), index=False)
    print(f"  {len(out)} runs, total TOR875 {out['E_TOR875[e12]'].sum():.6g} e12, TOR860 {out['E_TOR860[e12]'].sum():.6g} e12;"
          f" wrote {ctx.csv_path('pot_delivered')}", flush=True)
    if a.plots:
        dd = pd.DataFrame(daily)
        dd.to_csv(ctx.csv_path("pot_daily"), index=False)
        print(f"  wrote {ctx.csv_path('pot_daily')}", flush=True)
        plot_cumulative(ctx, dd, sorted(read_run_list(a.analysis_runs)) if a.analysis_runs else None)
    if a.check:
        ref = pd.read_csv(a.check)
        m = out.merge(ref, on="FILE", suffixes=("", "_ref"))
        for c in ("E_TOR875[e12]", "E_TOR860[e12]"):
            m[c + "_rel_diff"] = m[c] / m[c + "_ref"] - 1
        m.to_csv(ctx.csv_path("pot_check"), index=False)
        print(f"  check vs {a.check}: {len(m)} common runs; |rel diff| TOR860 median "
              f"{m['E_TOR860[e12]_rel_diff'].abs().median():.2e}, max {m['E_TOR860[e12]_rel_diff'].abs().max():.2e}; "
              f"wrote {ctx.csv_path('pot_check')}", flush=True)
