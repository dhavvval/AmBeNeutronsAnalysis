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
from .chi2 import DEFAULT_DEAD_MASK, TYPE_GROUPS, build_all_lookups, count_unique_pmts, load_pmt_types, summarise_cluster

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


def _blank(fields, extra, unique=False):
    rec = {k: [] for k in extra}
    for f in fields:
        rec["q_" + f] = []
        rec["n_" + f] = []
        if unique:
            rec["u_" + f] = []
    return rec


def _append(rec, sums, fields, **extra):
    for k, v in extra.items():
        rec[k].append(v)
    for f in fields:
        q, n = sums[f]
        rec["q_" + f].append(q)
        rec["n_" + f].append(n)


def _append_unique(rec, hit_ids, lookups, unique):
    """cuts.count_unique_pmts: number of different PMTs with a hit per group (u_ fields)."""
    if unique:
        for f, u in count_unique_pmts(hit_ids, lookups).items():
            rec["u_" + f].append(u)


def drop_repeat_hits(ids, pes, times, tie_ns=2.0):
    """cuts.exclude_repeat_hits: keep one hit per PMT and cluster, the first one (largest charge if several start within
    tie_ns, i.e. one pulse counted twice). Returns (ids, pes) of the kept hits."""
    ids, pes, times = np.asarray(ids).astype(np.int64), np.asarray(pes, float), np.asarray(times, float)
    if len(ids) == 0:
        return ids, pes
    o = np.lexsort((times, ids))
    start = np.flatnonzero(np.r_[True, np.diff(ids[o]) != 0])
    t0 = np.repeat(times[o][start], np.diff(np.r_[start, len(ids)]))
    q = np.where(times[o] - t0 < tie_ns, pes[o], -np.inf)
    return ids[o][start], np.maximum.reduceat(q, start)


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


def extract_michel_data(path, lookups, unique=False, norep=False):
    import uproot
    fields = _fields(lookups)
    rec = _blank(fields, ("ccb", "sample"), unique)
    with uproot.open(path) as f:
        t = f["Michels"]
        hPE, hID = t["hitPE"].array(), t["hitID"].array()
        hT = t["hitT"].array() if norep else None
        ccb = t["cluster_Qb"].array().to_numpy()
    for i in range(len(ccb)):
        ids = np.asarray(hID[i]).astype(np.int64)
        ids, pe = drop_repeat_hits(ids, hPE[i], hT[i]) if norep else (ids, hPE[i])
        _append(rec, summarise_cluster(ids, pe, lookups), fields, ccb=ccb[i], sample=0)
        _append_unique(rec, ids, lookups, unique)
    return rec


def _flatten_event_tree(T):
    """ANNIEEventTreeMaker 'Event' tree -> the per-cluster arrays of phaseIITankClusterTree (one row per cluster,
    clusterNumber = index within the event) and the per-event MRD hit times of phaseIITriggerTree."""
    import awkward as ak
    a = T.arrays(["eventNumber", "clusterPE", "clusterChargeBalance", "clusterTime", "clusterHits",
                  "Cluster_HitZ", "Cluster_HitPE", "Cluster_HitDetID", "TankMRDCoinc", "NoVeto", "MRDhitT"])
    counts = ak.num(a.clusterPE).to_numpy()
    rep = lambda x: np.repeat(np.asarray(x), counts)
    flat = lambda x: ak.flatten(x).to_numpy()
    return (rep(a.eventNumber), flat(a.clusterPE), flat(a.clusterChargeBalance), flat(a.clusterTime),
            flat(ak.local_index(a.clusterPE)), flat(a.clusterHits),
            ak.flatten(a.Cluster_HitZ, axis=1), ak.flatten(a.Cluster_HitPE, axis=1),
            ak.flatten(a.Cluster_HitDetID, axis=1), rep(a.TankMRDCoinc), rep(a.NoVeto),
            np.asarray(a.eventNumber), a.MRDhitT)


def _cluster_hit_times(T):
    import awkward as ak
    return ak.flatten(T["Cluster_HitT"].array(), axis=1)


def extract_michel_mc(mc_dirs, lookups, cuts, max_files=None, unique=False, norep=False):
    """Dirt-muon tag then a delayed cluster 200-5000 ns later (only clusters up to 5 us are read)."""
    import uproot
    fields = _fields(lookups)
    rec = _blank(fields, ("ccb", "sample", "muon_pe"), unique)
    pe_lo, pe_hi = cuts.get("muon_pe_extract", cuts.get("muon_pe", (900, 3600)))
    dt_lo, dt_hi = cuts.get("michel_dt_ns", (200, 5000))
    t_max = cuts.get("muon_t_max_ns", 150)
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
            if "phaseIITankClusterTree" in f:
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
                HT1 = T["hitT"].array() if norep else None
            else:
                (CEN, CPE, CCB, CT, CN, CH, Z1, PE1, ID1, TMC, NV1, EN2, MRD2) = _flatten_event_tree(f["Event"])
                HT1 = _cluster_hit_times(f["Event"]) if norep else None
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
            if CT[i] > t_max:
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
                    ids, pe = drop_repeat_hits(ID1[j], PE1[j], HT1[j]) if norep else (ID1[j], PE1[j])
                    _append(rec, summarise_cluster(ids, pe, lookups), fields,
                            ccb=CCB[j], sample=sample, muon_pe=CPE[i])
                    _append_unique(rec, ids, lookups, unique)
    print(f"  {dirt_muons} dirt muons -> {len(rec['ccb'])} Michel candidates", flush=True)
    return rec


def extract_thru_data(path, lookups, unique=False, norep=False):
    import uproot
    fields = _fields(lookups)
    rec = _blank(fields, ("ccb", "up_pe", "down_pe"), unique)
    with uproot.open(path) as f:
        t = f["Muons"]
        hPE, hID = t["hitPE"].array(), t["hitID"].array()
        hT = t["hitT"].array() if norep else None
        ccb = t["cluster_Qb"].array().to_numpy()
        up, down = t["upsteam_pe"].array().to_numpy(), t["downstream_pe"].array().to_numpy()
    for i in range(len(ccb)):
        ids = np.asarray(hID[i]).astype(np.int64)
        ids, pe = drop_repeat_hits(ids, hPE[i], hT[i]) if norep else (ids, hPE[i])
        _append(rec, summarise_cluster(ids, pe, lookups), fields, ccb=ccb[i], up_pe=up[i], down_pe=down[i])
        _append_unique(rec, ids, lookups, unique)
    return rec


def extract_thru_mc(mc_dir, lookups, cuts=None, unique=False, norep=False):
    """tuning_MC_Data_agreement.ipynb cell 16 selection (brightest-cluster quirk kept).
    Steven's MC: phaseIITankClusterTree/phaseIITriggerTree (numMRDTracks == 1, MRDThrough[0]). Our MC TA output
    (ANNIEEventTreeMaker 'Event' tree): one MRD cluster with exactly one track and any MRDThrough, the data-side
    definitions of beam_selection.py. cuts.t_max_ns: muon cluster-time ceiling (150 = Steven's MC without TimeShift)."""
    import awkward as ak
    import uproot
    cuts = cuts or {}
    t_max = cuts.get("t_max_ns", 150)
    fields = _fields(lookups)
    rec = _blank(fields, ("ccb", "up_pe", "down_pe"), unique)
    files = sorted(f for f in os.listdir(mc_dir) if f.endswith(".root") and os.path.isfile(os.path.join(mc_dir, f)))
    for count, fname in enumerate(files):
        with uproot.open(os.path.join(mc_dir, fname)) as f:
            if "phaseIITankClusterTree" in f:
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
                one_trk = Trig["numMRDTracks"].array().to_numpy() == 1
                THRU = [len(x) > 0 and bool(x[0]) for x in Trig["MRDThrough"].array()]
                HT1 = T["hitT"].array() if norep else None
            else:
                E = f["Event"]
                (CEN, CPE, CCB, CT, CN, CH, Z1, PE1, ID1, TMC, NV1, EN2, _) = _flatten_event_tree(E)
                m = E.arrays(["NumClusterTracks", "MRDThrough"])
                one_trk = ak.to_numpy(ak.any(m.NumClusterTracks == 1, axis=1))
                THRU = ak.to_numpy(ak.any(m.MRDThrough, axis=1)).tolist()
                HT1 = _cluster_hit_times(E) if norep else None
        ntrk = dict(zip(EN2, one_trk))
        thru = dict(zip(EN2, THRU))
        n_clusters = len(CEN)
        for i in range(n_clusters):
            if TMC[i] == 0 or not ntrk.get(CEN[i], False) or not thru.get(CEN[i], False):
                continue
            if NV1[i] == 1 or CN[i] != 0 or CT[i] > t_max:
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
            ids, pe1 = drop_repeat_hits(ID1[i], PE1[i], HT1[i]) if norep else (ID1[i], PE1[i])
            _append(rec, summarise_cluster(ids, pe1, lookups), fields,
                    ccb=CCB[i], up_pe=float(pe[z <= 0].sum()), down_pe=float(pe[z > 0].sum()))
            _append_unique(rec, ids, lookups, unique)
        print(f"  {count + 1}/{len(files)} {fname}: {len(rec['ccb'])} thru muons so far", flush=True)
    return rec


def _save(rec, path):
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in rec.items()})
    print(f"  wrote {path}", flush=True)


def _beam_fingerprint(args, code_md5):
    import hashlib
    import json
    run, files, kind, _, cuts, step, _ = args
    stats = [(os.path.basename(f), os.stat(f).st_size, int(os.stat(f).st_mtime)) for f in files]
    blob = json.dumps([run, stats, kind, cuts, step, code_md5], sort_keys=True, default=str)
    return hashlib.md5(blob.encode()).hexdigest()


def _cached_run_job(item):
    import pickle
    from . import beam_selection as bs
    args, path, fp = item
    if os.path.exists(path):
        with open(path, "rb") as fh:
            saved = pickle.load(fh)
        if saved.get("fingerprint") == fp:
            c = saved["result"][0]
            print(f"  R{args[0]}: from run cache ({c['n_thru']} thru, {c['n_michel']} Michels)", flush=True)
            return saved["result"]
    res = bs.run_job(args)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        pickle.dump({"fingerprint": fp, "result": res}, fh)
    os.replace(tmp, path)
    return res


def extract_beam(ctx: RunContext, jobs=1, runs=None, oracle=None, oracle_extracted=None, run_cache=False):
    """Beam-data Michels / through-going muons from BeamCluster trees (inputs.beamcluster_dir) or from
    extract_data.C outputs (inputs.extracted_dir); see beam_selection.py.
    run_cache: keep each run's result in <run_dir>/run_cache (keyed on input files, cuts, geometry, code), so a
    rerun after new runs land processes only those and rebuilds the combined outputs."""
    import pandas as pd
    from . import beam_selection as bs
    inp, cuts = ctx.inputs, (ctx.cuts or {}).get("beam", {})
    wanted = set(runs) if runs else (bs.read_run_list(inp["run_list"]) if inp.get("run_list") else None)
    if inp.get("extracted_dir"):
        kind, found = "extracted", bs.find_extracted_files(inp["extracted_dir"], wanted)
    else:
        kind, found = "bc", bs.find_beamcluster_files(inp["beamcluster_dir"], wanted)
    pot = bs.read_pot_csv(inp["pot_csv"]) if inp.get("pot_csv") else None
    if pot is not None:
        skipped = sorted(r for r in found if r not in pot)
        if skipped:
            print(f"  runs not in pot_csv, skipped (notebook rule): {skipped}", flush=True)
        found = {r: f for r, f in found.items() if r in pot}
    if wanted:
        missing = sorted(wanted - set(found))
        if missing:
            print(f"  {len(missing)} listed runs have no input files: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
    print(f"=== beam selection: {len(found)} runs, {sum(map(len, found.values()))} files ({kind}), jobs {jobs} ===",
          flush=True)
    geometry = bs.load_geometry(inp["geometry_csv"])
    args = [(r, f, kind, geometry, cuts, cuts.get("step_events", 4000), oracle_extracted) for r, f in found.items()]
    fn = bs.run_job
    if run_cache and not oracle_extracted:
        import hashlib
        code_md5 = hashlib.md5(Path(bs.__file__).read_bytes() + Path(inp["geometry_csv"]).read_bytes()).hexdigest()
        cdir = ctx.run_dir / "run_cache"
        cdir.mkdir(parents=True, exist_ok=True)
        args = [(a, str(cdir / f"beam_R{a[0]}.pkl"), _beam_fingerprint(a, code_md5)) for a in args]
        fn = _cached_run_job
    if jobs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(jobs) as pool:
            res = pool.map(fn, args, chunksize=1)
    else:
        res = [fn(x) for x in args]

    counts = pd.DataFrame([r[0] for r in res]).sort_values("run")
    if pot is not None:
        counts["pot875_csv_e12"] = counts["run"].map(lambda r: pot[r][0])
        counts["pot860_csv_e12"] = counts["run"].map(lambda r: pot[r][1])
    counts.to_csv(ctx.csv_path("beam_run_counts"), index=False)
    root_dir = ctx.run_dir / "root"
    root_dir.mkdir(parents=True, exist_ok=True)
    thru = bs.concat([r[1] for r in res if r[1]])
    mich = bs.concat([r[2] for r in res if r[2]])
    bs.write_tree(root_dir / "throughgoing_muons.root", "Muons", thru)
    bs.write_tree(root_dir / "Michels.root", "Michels", mich)
    pd.DataFrame(bs.concat([r[3] for r in res if r[3]])).to_parquet(ctx.parquet_path("thru_rows"))
    pd.DataFrame(bs.concat([r[4] for r in res if r[4]])).to_parquet(ctx.parquet_path("michel_rows"))
    tot = counts[["n_thru", "n_michel_parents", "n_michel"]].sum()
    print(f"  total: thru {tot.n_thru}, Michel parents {tot.n_michel_parents}, Michels {tot.n_michel}; "
          f"wrote {root_dir}/{{throughgoing_muons,Michels}}.root, {ctx.csv_path('beam_run_counts')}", flush=True)

    lines = []
    if oracle_extracted:
        ok = [r[5][1] for r in res if r[5]]
        lines.append(f"STAGE A (extract_data.C) vs {oracle_extracted}: {sum(ok)}/{len(ok)} runs identical")
        lines += [l for r in res if r[5] for l in r[5][0]]
    if oracle:
        lines += bs.compare_to_reference(thru, os.path.join(oracle, "throughgoing_muons.root"), "Muons",
                                         ("cluster_time", "cluster_pe", "cluster_Qb", "cluster_hits"))
        lines += bs.compare_to_reference(mich, os.path.join(oracle, "Michels.root"), "Michels",
                                         ("cluster_time", "cluster_pe", "cluster_Qb", "cluster_hits"))
    if lines:
        path = ctx.csv_dir / "beam_oracle.txt"
        path.write_text("\n".join(lines) + "\n")
        print("\n".join(lines[:6] + lines[-24:] if len(lines) > 30 else lines), flush=True)
        print(f"  wrote {path}", flush=True)


def cli(ctx: RunContext, argv: Optional[Iterable[str]] = None):
    p = argparse.ArgumentParser(prog="ambe tune extract")
    p.add_argument("--parts", default="ambe,michel", help="comma list of ambe, michel, thru, beam")
    p.add_argument("--max-files", type=int, help="Michel MC: first N files only (pilot)")
    p.add_argument("--jobs", type=int, default=1, help="beam: runs in parallel")
    p.add_argument("--runs", help="beam: comma list of runs (overrides inputs.run_list)")
    p.add_argument("--oracle", help="beam: folder with reference Michels.root / throughgoing_muons.root")
    p.add_argument("--oracle-extracted", help="beam: folder with reference R<run>_extracted_data.ntuple.root")
    p.add_argument("--run-cache", action="store_true",
                   help="beam: reuse per-run results from <run_dir>/run_cache; only new or changed runs are processed")
    a = p.parse_args(list(argv or []))

    if a.parts == "beam":
        ctx.csv_dir.mkdir(parents=True, exist_ok=True)
        ctx.parquet_dir.mkdir(parents=True, exist_ok=True)
        extract_beam(ctx, a.jobs, [int(r) for r in a.runs.split(",")] if a.runs else None, a.oracle,
                     a.oracle_extracted, a.run_cache)
        return

    inp, cuts = ctx.inputs, ctx.cuts or {}
    pmt_types = load_pmt_types(inp["geometry_csv"])
    lookups = build_all_lookups(pmt_types, cuts.get("dead_mask", DEFAULT_DEAD_MASK))
    skip = cuts.get("skip_positions", [(0, 100, 102)])
    out = ctx.parquet_dir
    out.mkdir(parents=True, exist_ok=True)
    parts = a.parts.split(",")
    uniq = bool(cuts.get("count_unique_pmts", False))
    norep = bool(cuts.get("exclude_repeat_hits", False))

    if "ambe" in parts:
        print("=== AmBe data ===", flush=True)
        _save(extract_ambe_data(inp["ambe_data"], lookups, cuts.get("flip_port4", True), skip),
              out / "ambe_data.npz")
        print("=== AmBe MC ===", flush=True)
        _save(extract_ambe_mc(inp["ambe_mc_dir"], lookups, cuts.get("ambe_mc", {}), skip),
              out / "ambe_mc.npz")
    if "michel" in parts and inp.get("michel_data"):
        print("=== Michel data ===", flush=True)
        _save(extract_michel_data(inp["michel_data"], lookups, uniq, norep), out / "michel_data.npz")
        print("=== Michel MC ===", flush=True)
        _save(extract_michel_mc(inp["michel_mc_dirs"], lookups, cuts.get("michel_mc", {}), a.max_files, uniq, norep),
              out / "michel_mc.npz")
    if "thru" in parts and inp.get("thru_data"):
        print("=== through-going data ===", flush=True)
        _save(extract_thru_data(inp["thru_data"], lookups, uniq, norep), out / "thru_data.npz")
        print("=== through-going MC ===", flush=True)
        if inp.get("thru_mc_dirs"):
            parts_ = [extract_thru_mc(d, lookups, cuts.get("thru_mc", {}), uniq, norep) for d in inp["thru_mc_dirs"]]
            for si, r_ in enumerate(parts_):
                r_["sample"] = [si] * len(r_["ccb"])
            rec = {k: [v for r_ in parts_ for v in r_[k]] for k in parts_[0]}
        else:
            rec = extract_thru_mc(inp["thru_mc_dir"], lookups, cuts.get("thru_mc", {}), uniq, norep)
        _save(rec, out / "thru_mc.npz")
