"""
Beam-data Michel and through-going-muon samples from BeamCluster 'Event' trees (ANNIEEventTreeMaker).

Stage A = Doran's extract_data.C (UBT word 14, beam_ok, eventTimeTank/BRF/bunch-rotation cuts; one row per cluster).
Stage B = create_datasets.ipynb (throughgoing() and dirt()+Michel()). Notebook quirks kept: Michel candidates are
the clusters after the parent in the event, PMT type by row DetID-332 of the geometry csv, float32 cut arithmetic.
Output trees Michels / Muons in the notebook's format, read by doran_inputs.extract_michel_data / extract_thru_data.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict

import numpy as np

EVENT_BRANCHES = [
    "runNumber", "partFileNumber", "eventNumber", "clusterTime", "clusterPE", "clusterChargeBalance", "clusterHits",
    "Cluster_HitT", "Cluster_HitPE", "Cluster_HitZ", "BRFFirstPeakFit", "GroupedTriggerWord", "beam_ok",
    "beam_pot_875", "beam_E_TOR860", "beam_THCURR", "BunchRotationOn", "NumClusterTracks", "numberOfClusters",
    "TankMRDCoinc", "NoVeto", "MRDhitT", "FMVhitT", "eventTimeTank", "Extended", "MRDThrough",
]
HIT_ID_BRANCHES = ("Cluster_HitDetID", "Cluster_HitChankey")
PMT_TYPE_CODE = {"LUX": 1, "ETEL": 2, "Hamamatsu": 3, "Watchboy": 4, "Watchman": 5}
_BC_RE = re.compile(r"^BeamCluster_(\d+)(?:_(\d+)_(\d+)\.ntuple)?\.root$")
_EX_RE = re.compile(r"^R(\d+)_extracted_data\.ntuple\.root$")


def load_geometry(csv):
    import pandas as pd
    df = pd.read_csv(csv)
    downstream = (df["z_pos"].to_numpy() - 1.681) > 0
    ptype = np.array([PMT_TYPE_CODE[t] for t in df["PMT_type"]], dtype=np.int64)
    return downstream, ptype


def find_beamcluster_files(directory, runs=None):
    """{run: [files]}; per-job files BeamCluster_<run>_<first>_<last>.ntuple.root sorted by first part."""
    out = defaultdict(list)
    for root, _, files in os.walk(directory):
        for f in files:
            m = _BC_RE.match(f)
            if m and (runs is None or int(m.group(1)) in runs):
                out[int(m.group(1))].append((int(m.group(2) or -1), os.path.join(root, f)))
    return {r: [p for _, p in sorted(v)] for r, v in sorted(out.items())}


def find_extracted_files(directory, runs=None):
    out = {}
    for f in os.listdir(directory):
        m = _EX_RE.match(f)
        if m and (runs is None or int(m.group(1)) in runs):
            out[int(m.group(1))] = [os.path.join(directory, f)]
    return dict(sorted(out.items()))


def read_run_list(path):
    runs = set()
    for line in open(path):
        line = line.split("#")[0].split()
        if line:
            runs.add(int(line[0]))
    return runs


def read_pot_csv(path):
    import pandas as pd
    d = pd.read_csv(path)
    d["run"] = d["FILE"].str.extract(r"_(\d+)\.root").astype(int)
    return {int(r): (float(a), float(b)) for r, a, b in zip(d["run"], d["E_TOR875[e12]"], d["E_TOR860[e12]"])}


def _hit_id_branch(tree):
    for b in HIT_ID_BRANCHES:
        if b in tree:
            return b
    raise KeyError("no Cluster_HitDetID / Cluster_HitChankey in " + str(tree.file.file_path))


def extract_rows(e, keep_xy=False):
    """Stage A on a chunk of the Event tree (awkward record array) -> per-cluster rows + event counters."""
    import awkward as ak
    n_all = len(e)
    trig14 = ak.any(e.GroupedTriggerWord == 14, axis=1)
    run = ak.to_numpy(e.runNumber)
    p860, p875, thc = (ak.to_numpy(e[b]) for b in ("beam_E_TOR860", "beam_pot_875", "beam_THCURR"))
    with np.errstate(divide="ignore", invalid="ignore"):
        old_ok = ((thc > 172) & (thc < 178) & (p860 > 0.5) & (p860 < 8.0) & (p875 > 0.5) & (p875 < 8.0)
                  & ((p875 - p860) / p860 < 0.05))
    beam_good = np.where(run >= 4000, ak.to_numpy(e.beam_ok) == 1, old_ok)
    tb = ak.to_numpy(trig14) & beam_good
    keep = tb & (ak.to_numpy(e.eventTimeTank) != 0) & (ak.to_numpy(e.BRFFirstPeakFit) != 0) \
        & (ak.to_numpy(e.BunchRotationOn) != 1)
    counts = dict(events=n_all, events_trig14=int(ak.sum(trig14)), events_trig14_beam_good=int(tb.sum()),
                  pot875_trig14_beam_good=float(p875[tb].sum()), pot860_trig14_beam_good=float(p860[tb].sum()))
    e = e[keep]
    ev = dict(events_selected=len(e), pot875_selected=float(ak.sum(e.beam_pot_875)),
              pot860_selected=float(ak.sum(e.beam_E_TOR860)),
              extended1_selected=int(ak.sum(e.Extended == 1)), extended2_selected=int(ak.sum(e.Extended == 2)))
    counts.update(ev)

    pe, ct = e.clusterPE, e.clusterTime
    pe_cmp = ak.where(np.isnan(pe), -np.inf, pe)
    mx = ak.fill_none(ak.max(pe_cmp, axis=1), 0.0)
    am = ak.fill_none(ak.argmax(pe_cmp, axis=1), 0)
    brightest = ak.where(mx > 0, am, 0)
    nprompt = ak.sum(ct < 2000, axis=1)
    j = ak.local_index(ct)
    nclu = ak.num(ct)
    rep = lambda x: np.repeat(ak.to_numpy(x), ak.to_numpy(nclu))
    flat = lambda x: ak.to_numpy(ak.flatten(x))
    brf = rep(e.BRFFirstPeakFit).astype(np.float64)
    ctf = flat(ct).astype(np.float64)
    rows = dict(
        run_number=rep(e.runNumber).astype(np.int32),
        cluster_time=ctf.astype(np.float32),
        cluster_PE=flat(pe).astype(np.float32),
        cluster_Qb=flat(e.clusterChargeBalance).astype(np.float32),
        cluster_Hits=flat(e.clusterHits).astype(np.int32),
        cluster_time_BRF=(ctf - brf / 1000.0).astype(np.float32),
        isBrightest=flat(j == brightest).astype(np.int32),
        MRD_Track=rep(ak.any(e.NumClusterTracks == 1, axis=1)).astype(np.int32),
        TankMRDCoinc=rep(e.TankMRDCoinc).astype(np.int32),
        NoVeto=rep(e.NoVeto).astype(np.int32),
        POT=rep(e.beam_pot_875).astype(np.float32),
        part_file=rep(e.partFileNumber).astype(np.int32),
        event_number=rep(e.eventNumber).astype(np.int64),
        number_of_clusters=rep(e.numberOfClusters).astype(np.int64),
        cluster_Number=flat(j).astype(np.int64),
        only_prompt_cluster=flat((ct < 2000) & (nprompt == 1)).astype(np.int32),
        MRD_activity=rep(ak.num(e.MRDhitT) > 0).astype(np.int32),
        FMV_activity=rep(ak.num(e.FMVhitT) > 0).astype(np.int32),
        BRFFirstPeakFit=brf.astype(np.float32),
        hadExtended=rep(e.Extended).astype(np.int32),
        MRDThrough=rep(ak.any(e.MRDThrough, axis=1)).astype(np.int32),
    )
    for out, b in (("hitT", "Cluster_HitT"), ("hitPE", "Cluster_HitPE"), ("hitID", "hitID"), ("hitZ", "Cluster_HitZ")) \
            + ((("hitX", "Cluster_HitX"), ("hitY", "Cluster_HitY")) if keep_xy else ()):
        rows[out] = ak.values_astype(ak.flatten(e[b], axis=1), np.float64)
    counts["clusters_selected"] = len(rows["cluster_time"])
    return rows, counts


def _bary_ok(hz, hpe):
    import awkward as ak
    return ~(ak.to_numpy(ak.sum(hz * hpe, axis=1)) < 0)


def _hit_t_adj(ht):
    import awkward as ak
    return ht - ak.min(ht, axis=1, mask_identity=False)


def _pmt_type(hid, ptype):
    import awkward as ak
    idx = ak.values_astype(hid, np.int64) - 332
    return ak.unflatten(ptype[ak.to_numpy(ak.flatten(idx))], ak.num(idx))


def select(rows, geometry, cuts=None):
    """Stage B on per-cluster rows (one run or one chunk; events never split) -> (thru, michel) column dicts."""
    import awkward as ak
    c = dict(DEFAULT_CUTS, **(cuts or {}))
    downstream, ptype = geometry
    CT, CPE, CCB, CH = rows["cluster_time_BRF"], rows["cluster_PE"], rows["cluster_Qb"], rows["cluster_Hits"]
    spill = ~((CT > c["spill_ns"][1]) | (CT < c["spill_ns"][0]))
    cb = ~((CCB > c["cb_max"]) | (CCB < 0))
    bright = rows["isBrightest"] != 0
    bary = _bary_ok(rows["hitZ"], rows["hitPE"])

    t = ((rows["MRD_Track"] != 0) & (rows["MRDThrough"] != 0) & (rows["TankMRDCoinc"] != 0) & (rows["NoVeto"] != 1)
         & bright & cb & (CH >= c["min_hits"]) & spill & bary)
    ti = np.flatnonzero(t)
    hid, hpe = rows["hitID"][ti], rows["hitPE"][ti]
    ds = ak.unflatten(downstream[ak.to_numpy(ak.flatten(ak.values_astype(hid, np.int64) - 332))], ak.num(hid))
    thru = dict(cluster_time=CT[ti], cluster_pe=CPE[ti], cluster_Qb=CCB[ti], cluster_hits=CH[ti],
                downstream_pe=ak.to_numpy(ak.sum(hpe[ds], axis=1)).astype(np.float64),
                upsteam_pe=ak.to_numpy(ak.sum(hpe[~ds], axis=1)).astype(np.float64),
                hitT=_hit_t_adj(rows["hitT"][ti]), hitPE=hpe, hitID=hid, hitPMTID=_pmt_type(hid, ptype))
    thru_side = {k: rows[k][ti] for k in SIDE_COLS}

    lo, hi = c["muon_pe"]
    d = ((rows["MRD_activity"] != 1) & (rows["TankMRDCoinc"] != 1) & (rows["NoVeto"] != 1)
         & (rows["number_of_clusters"] != 1) & (rows["hadExtended"] != 0) & bright & (CH >= c["min_hits"])
         & ~((CPE < lo) | (CPE > hi)) & cb & spill & bary)
    group = np.cumsum(rows["cluster_Number"] == 0) - 1
    parent = np.full(group.max() + 1 if len(group) else 0, -1, dtype=np.int64)
    pi = np.flatnonzero(d)
    parent[group[pi]] = pi
    par = parent[group] if len(group) else np.zeros(0, dtype=np.int64)
    idx = np.arange(len(group))
    cand = (par >= 0) & (idx > par)
    adj = np.zeros(len(group), dtype=np.float32)
    adj[cand] = CT[cand] - CT[par[cand]]
    m_lo, m_hi = c["michel_dt_ns"]
    m = cand & ~((adj > m_hi) | (adj < m_lo)) & ~((CPE <= 0) | (CPE >= c["michel_pe_max"])) \
        & ~((CCB >= c["cb_max"]) | (CCB <= 0))
    mi = np.flatnonzero(m)
    hid = rows["hitID"][mi]
    michel = dict(cluster_time=adj[mi], cluster_pe=CPE[mi], cluster_Qb=CCB[mi], cluster_hits=CH[mi],
                  hitT=_hit_t_adj(rows["hitT"][mi]), hitPE=rows["hitPE"][mi], hitID=hid,
                  hitPMTID=_pmt_type(hid, ptype))
    michel_side = {k: rows[k][mi] for k in SIDE_COLS}
    michel_side.update(parent_cluster_Number=rows["cluster_Number"][par[mi]], parent_pe=CPE[par[mi]],
                       parent_time_BRF=CT[par[mi]])
    return thru, michel, thru_side, michel_side, len(pi)


DEFAULT_CUTS = dict(spill_ns=(200, 1750), cb_max=0.2, min_hits=100, muon_pe=(1000, 4000), michel_dt_ns=(200, 5000),
                    michel_pe_max=800)
SIDE_COLS = ("run_number", "part_file", "event_number", "cluster_Number", "number_of_clusters", "cluster_time",
             "cluster_time_BRF", "BRFFirstPeakFit", "POT", "hadExtended")


def iter_rows(files, kind, step=4000, keep_xy=False):
    """Yield (rows, counts) per chunk of whole events, from BeamCluster files (kind 'bc') or extract_data.C
    outputs (kind 'extracted', counts empty)."""
    import awkward as ak
    import uproot
    for path in files:
        with uproot.open(path) as f:
            if kind == "extracted":
                t = f["data"]
                a = t.arrays(library="ak")
                rows = {k: (ak.to_numpy(a[k]) if a[k].ndim == 1 else ak.values_astype(a[k], np.float64))
                        for k in a.fields}
                yield rows, {}
                continue
            if "Event" not in f:
                yield None, {"error": "no Event tree: " + os.path.basename(path)}
                continue
            t = f["Event"]
            hb = _hit_id_branch(t)
            br = EVENT_BRANCHES + [hb] + (["Cluster_HitX", "Cluster_HitY"] if keep_xy else [])
            for e in t.iterate(br, step_size=step, library="ak"):
                if hb != "hitID":
                    e = ak.with_field(e, e[hb], "hitID")
                yield extract_rows(e, keep_xy)


def concat(parts):
    import awkward as ak
    if not parts:
        return {}
    out = {}
    for k in parts[0]:
        v = [p[k] for p in parts]
        out[k] = np.concatenate(v) if isinstance(v[0], np.ndarray) else ak.concatenate(v)
    return out


def process_run(run, files, kind, geometry, cuts=None, step=4000, keep_rows=False, keep_xy=False):
    thru, mich, ts, ms, rows_all = [], [], [], [], []
    counts = defaultdict(float)
    counts["files"] = len(files)
    n_par = 0
    for rows, cnt in iter_rows(files, kind, step, keep_xy):
        if rows is None:
            counts["errors"] += 1
            print(f"  R{run}: {cnt['error']}", flush=True)
            continue
        for k, v in cnt.items():
            counts[k] += v
        if not len(rows["cluster_time"]):
            continue
        t, m, tsd, msd, np_ = select(rows, geometry, cuts)
        n_par += np_
        thru.append(t), mich.append(m), ts.append(tsd), ms.append(msd)
        if keep_rows:
            rows_all.append(rows)
        if kind == "extracted":
            counts["clusters_selected"] += len(rows["cluster_time"])
            counts["events_selected"] += int((rows["cluster_Number"] == 0).sum())
            counts["pot875_selected"] += float(rows["POT"][rows["cluster_Number"] == 0].astype(np.float64).sum())
    counts.update(run=run, n_thru=sum(len(x["cluster_time"]) for x in thru), n_michel_parents=n_par,
                  n_michel=sum(len(x["cluster_time"]) for x in mich))
    return dict(counts), concat(thru), concat(mich), concat(ts), concat(ms), (concat(rows_all) if keep_rows else None)


def write_tree(path, name, cols):
    import awkward as ak
    import uproot
    data = {k: (v if isinstance(v, np.ndarray) else ak.Array(v)) for k, v in cols.items()}
    with uproot.recreate(path) as f:
        t = f.mktree(name, {k: (v.dtype if isinstance(v, np.ndarray) else v.type) for k, v in data.items()})
        if len(data["cluster_time"]):
            t.extend(data)


def compare_rows(rows, ref_path):
    """Stage A check: our per-cluster rows vs an extract_data.C output, same row order."""
    import awkward as ak
    import uproot
    t = uproot.open(ref_path)["data"]
    lines, bad = [], []
    n_ref = t.num_entries
    n_ours = len(rows["cluster_time"]) if rows else 0
    if n_ours != n_ref:
        return [f"{os.path.basename(ref_path)}: entries ours {n_ours} ref {n_ref} DIFFER"], False
    for k in t.keys():
        if k.startswith("n") and k[1:] in t.keys():
            continue
        b = t[k].array()
        a = rows[k]
        if b.ndim == 1:
            same = np.array_equal(np.asarray(a), ak.to_numpy(b), equal_nan=True)
        else:
            same = bool(ak.all(ak.num(a) == ak.num(b))) and np.array_equal(
                ak.to_numpy(ak.flatten(a)), ak.to_numpy(ak.flatten(b)).astype(np.float64), equal_nan=True)
        if not same:
            bad.append(k)
    lines.append(f"{os.path.basename(ref_path)}: entries {n_ref}, {len(t.keys())} branches, "
                 + ("all identical" if not bad else "DIFFERENT: " + ",".join(bad)))
    return lines, not bad


def run_job(args):
    run, files, kind, geometry, cuts, step, oracle_extracted = args
    keep = oracle_extracted is not None
    counts, thru, mich, ts, ms, rows = process_run(run, files, kind, geometry, cuts, step, keep, keep)
    check = None
    if keep:
        ref = os.path.join(oracle_extracted, f"R{run}_extracted_data.ntuple.root")
        check = compare_rows(rows, ref) if os.path.exists(ref) else ([f"R{run}: no reference {ref}"], False)
    print(f"  R{run}: {int(counts.get('events', 0))} events, {int(counts.get('clusters_selected', 0))} clusters kept, "
          f"thru {counts['n_thru']}, Michel parents {counts['n_michel_parents']}, Michels {counts['n_michel']}"
          + (f" | stage A {'OK' if check[1] else 'DIFF'}" if check else ""), flush=True)
    return counts, thru, mich, ts, ms, check


def _row_keys(cols, scalar_keys):
    """Order-independent row identity: scalars plus sum/len of every jagged column."""
    import awkward as ak
    keys = [np.asarray(cols[k]).astype(np.float64) for k in scalar_keys]
    for k, v in cols.items():
        if k not in scalar_keys and not isinstance(v, np.ndarray):
            keys += [ak.to_numpy(ak.num(v)).astype(np.float64), ak.to_numpy(ak.sum(v, axis=1)).astype(np.float64)]
    return np.lexsort(keys[::-1])


def compare_to_reference(ours, ref_path, tree, scalar_keys):
    """Exact comparison after sorting both sides by the same row key. Returns text lines."""
    import awkward as ak
    import uproot
    t = uproot.open(ref_path)[tree]
    ref = {k: (ak.to_numpy(t[k].array()) if t[k].array().ndim == 1 else t[k].array()) for k in t.keys()
           if not (k.startswith("n") and k[1:] in t.keys())}
    lines = [f"{tree}: entries ours {len(ours['cluster_time'])} ref {len(ref['cluster_time'])} ({ref_path})"]
    if len(ours["cluster_time"]) != len(ref["cluster_time"]):
        lines.append("  ENTRY COUNT DIFFERS")
        return lines
    oo, ro = _row_keys(ours, scalar_keys), _row_keys(ref, scalar_keys)
    for k in ref:
        if k not in ours:
            lines.append(f"  {k}: missing in ours")
            continue
        a, b = ours[k], ref[k]
        if isinstance(b, np.ndarray):
            same = np.array_equal(np.asarray(a)[oo], b[ro], equal_nan=True)
        else:
            a, b = ak.Array(a)[oo], b[ro]
            same = bool(ak.all(ak.num(a) == ak.num(b))) and np.array_equal(
                ak.to_numpy(ak.flatten(a)).astype(np.float64), ak.to_numpy(ak.flatten(b)).astype(np.float64),
                equal_nan=True)
        lines.append(f"  {k}: {'identical' if same else 'DIFFERENT'}")
    return lines
