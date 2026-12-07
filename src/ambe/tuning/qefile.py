"""
Per-PMT-type QE factor file for WCSim (`/WCSim/tuning/PMTwiseQEFile`, used with PMTwiseQE 1).

WCSimWCSD applies vector_pmtqe.at(tubeID - 1) to tank PMTs 1..132, so line i of the
file is the factor of WCSim tube ID i. The type of each tube is taken from the
chankey -> WCSim-ID map and the PMT geometry CSV, never from hard-coded ID ranges.

Factors above 1 are clipped by the SD acceptance (photonQE / maxQE > 1 is always
accepted), so by default every factor must be <= 1: put the largest factor into
QEratio and give the others relative to it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..context import RunContext

TYPES = ("LUX", "ETEL", "Hamamatsu", "Watchboy", "Watchman")


def tube_types(geometry_csv, chankey_map) -> pd.DataFrame:
    geo = pd.read_csv(geometry_csv)[["channel_num", "PMT_type"]]
    cmap = pd.read_csv(chankey_map, sep=r"\s+", header=None, names=["channel_num", "tube_id"])
    df = cmap.merge(geo, on="channel_num", how="left", validate="one_to_one")
    if df["PMT_type"].isna().any():
        raise ValueError(f"chankeys without a type: {df.loc[df.PMT_type.isna(), 'channel_num'].tolist()}")
    df = df.sort_values("tube_id").reset_index(drop=True)
    if not np.array_equal(df["tube_id"].to_numpy(), np.arange(1, len(df) + 1)):
        raise ValueError("WCSim tube IDs are not a contiguous 1..N block")
    return df


def build(types: pd.DataFrame, factors: dict, allow_above_one=False) -> pd.DataFrame:
    missing = set(types["PMT_type"]) - set(factors)
    if missing:
        raise ValueError(f"no factor given for PMT types {sorted(missing)}")
    out = types.assign(factor=types["PMT_type"].map(factors).astype(float))
    if not allow_above_one and (out["factor"] > 1).any():
        raise ValueError("factors > 1 are clipped by the SD; raise QEratio instead (or --allow-above-one)")
    return out


def cli(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune qefile")
    p.add_argument("--factors", required=True,
                   help="type=factor list, e.g. LUX=0.8,ETEL=0.8,Hamamatsu=1,Watchboy=0.8,Watchman=1")
    p.add_argument("--out", required=True, help="output file (132 lines, one factor per WCSim tube ID)")
    p.add_argument("--allow-above-one", action="store_true",
                   help="write factors > 1 anyway (reproduces Doran's clipped HM 1.25 setup)")
    a = p.parse_args(list(argv or []))

    factors = {k: float(v) for k, v in (kv.split("=") for kv in a.factors.split(","))}
    df = build(tube_types(ctx.inputs["geometry_csv"], ctx.inputs["chankey_map"]), factors, a.allow_above_one)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{f:g}\n" for f in df["factor"]))
    ctx.csv_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(ctx.csv_path(f"qefile_{out.stem}"), index=False)
    summary = df.groupby("PMT_type").agg(n=("tube_id", "size"), factor=("factor", "first"),
                                         tube_ids=("tube_id", lambda s: f"{s.min()}-{s.max()}"))
    print(summary.to_string())
    print(f"[tune qefile] wrote {out} ({len(df)} lines)")
