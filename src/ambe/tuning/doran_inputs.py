"""
Per-candidate, per-PMT-group charge/hit summaries from Doran's tuning inputs:
data candidates in MC_tuning/lib (Neutrons, Michels trees) and his MC ntuples
(phaseIITankClusterTree, PhaseIITreeMaker). Selections are prd_table's
extract_ambe.py / extract_michel.py, which reproduce AmBe_tuning.ipynb and
Michels_MC_Data_agreement_just_approx_tilt.ipynb, notebook quirks included.

Writes ambe_data.npz, ambe_mc.npz, michel_data.npz, michel_mc.npz into
<run_dir>/parquet (the cache `ambe tune chi2` reads).
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from ..context import RunContext
from .chi2 import DEFAULT_DEAD_MASK, TYPE_GROUPS, build_all_lookups, load_pmt_types, summarise_cluster

PORT_X_Z = {1: (0, -75), 3: (0, 102), 4: (75, 0), 5: (0, 0)}
_POS_RE = re.compile(r"MC_AmBe_port(\d)_z(minus)?(\d+)")


def mc_position(fname: str, skip: Iterable[tuple] = ((0, 100, 102),)):
    m = _POS_RE.search(fname)
    if not m:
        raise RuntimeError("unrecognised MC file name: " + fname)
    port = int(m.group(1))
    y = -int(m.group(3)) if m.group(2) else int(m.group(3))
    x, z = PORT_X_Z[port]
    pos = (x, y, z)
    return None if pos in set(map(tuple, skip)) else pos


def _fields(lookups):
    return [f"{m}_{g}" for m in lookups for g in TYPE_GROUPS]


def _blank(fields, extra):
    rec = {k: [] for k in extra}
    for f in fields:
        rec["q_" + f] = []
        rec["n_" + f] = []
    return rec


def _append(rec, sums, fields, **extra):
    for k, v in extra.items():
        rec[k].append(v)
    for f in fields:
        q, n = sums[f]
        rec["q_" + f].append(q)
        rec["n_" + f].append(n)


def extract_ambe_data(path, lookups, flip_port4=True, skip=((0, 100, 102),)):
    import uproot
    fields = _fields(lookups)
    rec = _blank(fields, ("x", "y", "z"))
    skip = set(map(tuple, skip))
    with uproot.open(path) as f:
        t = f["Neutrons"]
        hPE, hID = t["hitPE"].array(), t["hitID"].array()
        xp, yp, zp = (t[b].array().to_numpy() for b in ("X_pos", "Y_pos", "Z_pos"))
    for i in range(len(xp)):
        x1, y1, z1 = int(round(xp[i])), int(round(yp[i])), int(round(zp[i]))
        if (x1, y1, z1) in skip:
            continue
        if flip_port4 and x1 == -75:
            x1 = 75
        _append(rec, summarise_cluster(hID[i], hPE[i], lookups), fields, x=x1, y=y1, z=z1)
    return rec


def extract_ambe_mc(mc_dir, lookups, cuts, skip=((0, 100, 102),)):
    import uproot
    fields = _fields(lookups)
    rec = _blank(fields, ("x", "y", "z"))
    lat = cuts.get("latency_ns", 1101)
    files = sorted(f for f in os.listdir(mc_dir) if os.path.isfile(os.path.join(mc_dir, f)))
    for fname in files:
        pos = mc_position(fname, skip)
        if pos is None:
            print("  skip (no matching data):", fname)
            continue
        with uproot.open(os.path.join(mc_dir, fname)) as f:
            T = f["phaseIITankClusterTree"]
            CPE = T["clusterPE"].array().to_numpy()
            CCB = T["clusterChargeBalance"].array().to_numpy()
            CT = T["clusterTime"].array().to_numpy()
            CN = T["clusterNumber"].array().to_numpy()
            PE1 = T["hitPE"].array()
            ID1 = T["hitDetID"].array()
        keep = ((CPE < cuts.get("pe_max", 70))
                & (CT > cuts.get("t_min_ns", 2000) - lat) & (CT < cuts.get("t_max_ns", 67000) - lat)
                & (CCB < cuts.get("cb_max", 0.4)))
        if cuts.get("single_cluster", True):
            keep &= (CN == 0) & np.append(CN[1:] == 0, True)
        idx = np.flatnonzero(keep)
        for i in idx:
            _append(rec, summarise_cluster(ID1[i], PE1[i], lookups), fields, x=pos[0], y=pos[1], z=pos[2])
        print(f"  {fname}: {len(idx)} candidates", flush=True)
    return rec


def extract_michel_data(path, lookups):
    import uproot
    fields = _fields(lookups)
    rec = _blank(fields, ("ccb", "sample"))
    with uproot.open(path) as f:
        t = f["Michels"]
        hPE, hID = t["hitPE"].array(), t["hitID"].array()
        ccb = t["cluster_Qb"].array().to_numpy()
    for i in range(len(ccb)):
        ids = np.asarray(hID[i]).astype(np.int64)
        _append(rec, summarise_cluster(ids, hPE[i], lookups), fields, ccb=ccb[i], sample=0)
    return rec


def extract_michel_mc(mc_dirs, lookups, cuts, max_files=None):
    """Dirt-muon tag then a delayed cluster 200-5000 ns later (only clusters up to 5 us are read)."""
    import uproot
    fields = _fields(lookups)
    rec = _blank(fields, ("ccb", "sample", "muon_pe"))
    pe_lo, pe_hi = cuts.get("muon_pe_extract", cuts.get("muon_pe", (900, 3600)))
    dt_lo, dt_hi = cuts.get("michel_dt_ns", (200, 5000))
    paths = []
    for si, d in enumerate(mc_dirs):
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if os.path.isfile(p):
                paths.append((si, p))
    if max_files:
        paths = paths[:max_files]

    dirt_muons = 0
    for count, (sample, path) in enumerate(paths):
        if count % 100 == 0:
            print(f"  {100 * count / len(paths):5.1f}%  ({len(rec['ccb'])} Michels so far)", flush=True)
        try:
            f = uproot.open(path)
            T = f["phaseIITankClusterTree"]
            CEN = T["eventNumber"].array().to_numpy()
            CPE = T["clusterPE"].array().to_numpy()
            CCB = T["clusterChargeBalance"].array().to_numpy()
            CT = T["clusterTime"].array().to_numpy()
            CN = T["clusterNumber"].array().to_numpy()
            CH = T["clusterHits"].array().to_numpy()
            Z1 = T["hitZ"].array()
            PE1 = T["hitPE"].array()
            ID1 = T["hitDetID"].array()
            TMC = T["TankMRDCoinc"].array().to_numpy()
            NV1 = T["NoVeto"].array().to_numpy()
            Trig = f["phaseIITriggerTree"]
            EN2 = Trig["eventNumber"].array().to_numpy()
            MRD2 = Trig["MRDhitT"].array()
            f.close()
        except Exception as exc:
            print(f"  !! skipping {os.path.basename(path)}: {exc}", flush=True)
            continue

        event_has_mrd = dict(zip(EN2, np.asarray([len(x) for x in MRD2]) > 0))
        n_clusters = len(CEN)
        for i in range(n_clusters):
            if event_has_mrd.get(CEN[i], False):
                continue
            if NV1[i] == 1:
                continue
            if TMC[i] == 1:
                continue
            if CPE[i] > pe_hi or CPE[i] < pe_lo:
                continue
            if CN[i] != 0:
                if (i + 1) == n_clusters or CN[i + 1] == 0:
                    continue
            if CT[i] > 150:
                continue
            # notebook quirk kept: loops j from 1, not i+1
            brightest, flag = CPE[i], False
            for j in range(1, n_clusters - i):
                if CN[j] == 0:
                    break
                if CPE[j] > brightest:
                    flag = True
                    break
            if flag:
                continue
            if float(np.dot(np.asarray(Z1[i]), np.asarray(PE1[i]))) < 0:
                continue
            if CH[i] < 100:
                continue
            if CCB[i] > 0.2 or CCB[i] < 0:
                continue
            dirt_muons += 1
            for j in range(i + 1, n_clusters):
                if CN[j] == 0:
                    break
                dt = CT[j] - CT[i]
                if dt_lo < dt < dt_hi:
                    _append(rec, summarise_cluster(ID1[j], PE1[j], lookups), fields,
                            ccb=CCB[j], sample=sample, muon_pe=CPE[i])
    print(f"  {dirt_muons} dirt muons -> {len(rec['ccb'])} Michel candidates", flush=True)
    return rec


def extract_thru_data(path, lookups):
    import uproot
    fields = _fields(lookups)
    rec = _blank(fields, ("ccb", "up_pe", "down_pe"))
    with uproot.open(path) as f:
        t = f["Muons"]
        hPE, hID = t["hitPE"].array(), t["hitID"].array()
        ccb = t["cluster_Qb"].array().to_numpy()
        up, down = t["upsteam_pe"].array().to_numpy(), t["downstream_pe"].array().to_numpy()
    for i in range(len(ccb)):
        ids = np.asarray(hID[i]).astype(np.int64)
        _append(rec, summarise_cluster(ids, hPE[i], lookups), fields, ccb=ccb[i], up_pe=up[i], down_pe=down[i])
    return rec


def extract_thru_mc(mc_dir, lookups):
    """tuning_MC_Data_agreement.ipynb cell 16 selection (brightest-cluster quirk kept)."""
    import uproot
    fields = _fields(lookups)
    rec = _blank(fields, ("ccb", "up_pe", "down_pe"))
    files = sorted(f for f in os.listdir(mc_dir) if os.path.isfile(os.path.join(mc_dir, f)))
    for count, fname in enumerate(files):
        with uproot.open(os.path.join(mc_dir, fname)) as f:
            T = f["phaseIITankClusterTree"]
            CEN = T["eventNumber"].array().to_numpy()
            CPE = T["clusterPE"].array().to_numpy()
            CCB = T["clusterChargeBalance"].array().to_numpy()
            CT = T["clusterTime"].array().to_numpy()
            CN = T["clusterNumber"].array().to_numpy()
            CH = T["clusterHits"].array().to_numpy()
            Z1 = T["hitZ"].array()
            PE1 = T["hitPE"].array()
            ID1 = T["hitDetID"].array()
            TMC = T["TankMRDCoinc"].array().to_numpy()
            NV1 = T["NoVeto"].array().to_numpy()
            Trig = f["phaseIITriggerTree"]
            EN2 = Trig["eventNumber"].array().to_numpy()
            NTRK = Trig["numMRDTracks"].array().to_numpy()
            THRU = Trig["MRDThrough"].array()
        ntrk = dict(zip(EN2, NTRK))
        thru = dict(zip(EN2, (len(x) > 0 and bool(x[0]) for x in THRU)))
        n_clusters = len(CEN)
        for i in range(n_clusters):
            if TMC[i] == 0 or ntrk.get(CEN[i], 0) != 1 or not thru.get(CEN[i], False):
                continue
            if NV1[i] == 1 or CN[i] != 0 or CT[i] > 150:
                continue
            brightest, flag = CPE[i], False
            for j in range(1, n_clusters - i):
                if CN[j] == 0:
                    break
                if CPE[j] > brightest:
                    flag = True
                    break
            if flag or CCB[i] > 0.2 or CCB[i] < 0 or CH[i] < 100:
                continue
            z, pe = np.asarray(Z1[i]), np.asarray(PE1[i])
            if float(np.dot(z, pe)) < 0:
                continue
            _append(rec, summarise_cluster(ID1[i], PE1[i], lookups), fields,
                    ccb=CCB[i], up_pe=float(pe[z <= 0].sum()), down_pe=float(pe[z > 0].sum()))
        print(f"  {count + 1}/{len(files)} {fname}: {len(rec['ccb'])} thru muons so far", flush=True)
    return rec


def _save(rec, path):
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in rec.items()})
    print(f"  wrote {path}", flush=True)


def cli(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune extract")
    p.add_argument("--parts", default="ambe,michel", help="comma list of ambe, michel, thru")
    p.add_argument("--max-files", type=int, help="Michel MC: first N files only (pilot)")
    a = p.parse_args(list(argv or []))

    inp, cuts = ctx.inputs, ctx.cuts or {}
    pmt_types = load_pmt_types(inp["geometry_csv"])
    lookups = build_all_lookups(pmt_types, cuts.get("dead_mask", DEFAULT_DEAD_MASK))
    skip = cuts.get("skip_positions", [(0, 100, 102)])
    out = ctx.parquet_dir
    out.mkdir(parents=True, exist_ok=True)
    parts = a.parts.split(",")

    if "ambe" in parts:
        print("=== AmBe data ===", flush=True)
        _save(extract_ambe_data(inp["ambe_data"], lookups, cuts.get("flip_port4", True), skip),
              out / "ambe_data.npz")
        print("=== AmBe MC ===", flush=True)
        _save(extract_ambe_mc(inp["ambe_mc_dir"], lookups, cuts.get("ambe_mc", {}), skip),
              out / "ambe_mc.npz")
    if "michel" in parts and inp.get("michel_data"):
        print("=== Michel data ===", flush=True)
        _save(extract_michel_data(inp["michel_data"], lookups), out / "michel_data.npz")
        print("=== Michel MC ===", flush=True)
        _save(extract_michel_mc(inp["michel_mc_dirs"], lookups, cuts.get("michel_mc", {}), a.max_files),
              out / "michel_mc.npz")
    if "thru" in parts and inp.get("thru_data"):
        print("=== through-going data ===", flush=True)
        _save(extract_thru_data(inp["thru_data"], lookups), out / "thru_data.npz")
        print("=== through-going MC ===", flush=True)
        _save(extract_thru_mc(inp["thru_mc_dir"], lookups), out / "thru_mc.npz")
