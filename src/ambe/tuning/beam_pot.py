"""Delivered POT per run from BeamFetcherV2 files (Steven's POT_EBV2 csv definition): `ambe tune pot`."""

from __future__ import annotations

import os

from .beam_selection import read_run_list


BEAMFETCHER_DIR = "/pnfs/annie/persistent/processed/BeamFetcherV2"


def delivered_pot(path, horn=(172.0, 178.0), toroid=(0.5, 8.0)):
    """POT delivered during a run (Steven's POT_EBV2 csv): BeamFetcherV2 BeamTree spills with horn current and
    both toroids inside the windows; returns (E_TOR875, E_TOR860) sums in e12 and spill counts."""
    import uproot
    with uproot.open(path) as f:
        a = f["BeamTree"].arrays(["E_TOR860", "E_TOR875", "E_THCURR"], library="np")
    t860, t875, h = a["E_TOR860"], a["E_TOR875"], a["E_THCURR"]
    g = ((h > horn[0]) & (h < horn[1]) & (t860 > toroid[0]) & (t860 < toroid[1])
         & (t875 > toroid[0]) & (t875 < toroid[1]))
    return float(t875[g].sum()), float(t860[g].sum()), int(len(h)), int(g.sum())


def cli(ctx, argv=None):
    """ambe tune pot: delivered POT per run from BeamFetcherV2 files -> csv/pot_delivered.csv (Steven's columns,
    usable as inputs.pot_csv); --check REF compares with a reference POT csv on the runs both contain."""
    import argparse
    import pandas as pd
    p = argparse.ArgumentParser(prog="ambe tune pot")
    p.add_argument("--runs", help="comma list of runs (overrides inputs.run_list)")
    p.add_argument("--check", help="reference POT csv (FILE,E_TOR875[e12],E_TOR860[e12]) to compare with")
    a = p.parse_args(list(argv or []))
    inp, cuts = ctx.inputs, (ctx.cuts or {}).get("pot", {})
    bdir = inp.get("beamfetcher_dir", BEAMFETCHER_DIR)
    runs = sorted(int(r) for r in a.runs.split(",")) if a.runs else sorted(read_run_list(inp["run_list"]))
    horn, tor = tuple(cuts.get("horn_ka", (172.0, 178.0))), tuple(cuts.get("toroid_e12", (0.5, 8.0)))
    print(f"=== delivered POT: {len(runs)} runs from {bdir}, horn {horn} kA, toroids {tor} e12 ===", flush=True)
    rows, missing = [], []
    for r in runs:
        path = os.path.join(bdir, f"beamfetcher_{r}.root")
        if not os.path.exists(path):
            missing.append(r)
            continue
        p875, p860, n, ng = delivered_pot(path, horn, tor)
        rows.append({"FILE": f"beamfetcher_{r}.root", "E_TOR875[e12]": p875, "E_TOR860[e12]": p860,
                     "run": r, "spills": n, "spills_in_window": ng})
    if missing:
        print(f"  no BeamFetcherV2 file for {len(missing)} runs: {missing}", flush=True)
    ctx.csv_dir.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(ctx.csv_path("pot_delivered"), index=False)
    print(f"  {len(out)} runs, total TOR875 {out['E_TOR875[e12]'].sum():.6g} e12, TOR860 {out['E_TOR860[e12]'].sum():.6g} e12;"
          f" wrote {ctx.csv_path('pot_delivered')}", flush=True)
    if a.check:
        ref = pd.read_csv(a.check)
        m = out.merge(ref, on="FILE", suffixes=("", "_ref"))
        for c in ("E_TOR875[e12]", "E_TOR860[e12]"):
            m[c + "_rel_diff"] = m[c] / m[c + "_ref"] - 1
        m.to_csv(ctx.csv_path("pot_check"), index=False)
        print(f"  check vs {a.check}: {len(m)} common runs; |rel diff| TOR860 median "
              f"{m['E_TOR860[e12]_rel_diff'].abs().median():.2e}, max {m['E_TOR860[e12]_rel_diff'].abs().max():.2e}; "
              f"wrote {ctx.csv_path('pot_check')}", flush=True)
