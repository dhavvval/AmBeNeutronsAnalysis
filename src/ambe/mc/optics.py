"""
Hit-labelling helpers shared by `mc capture`, `mc features`, `mc match` and `mc discriminate`:
ClusterFinder cluster membership (assign_clusterfinder_labels), the hit pre-filter, the truth window,
and OPTICS on one event (run_optics_on_event, used by `mc features` / `mc match`).

The OPTICS hyperparameter trainer and its per-event metrics (`ambe mc optics`) are on the
archive branch archive/full-20261224.

--- Scaling design (why t_unit_ns, not t_scale) ---

The old `t_scale` parameter was a no-op: multiplying the time column by a
constant before StandardScaler() has no effect because StandardScaler
normalises each column to unit variance independently, cancelling the factor. 

The correct approach is to:
  1. StandardScaler on x, y, z only  →  spatial axes: zero mean, unit std
  2. Divide t by a fixed physical time unit (t_unit_ns)  →  1 OPTICS distance
     unit in time = t_unit_ns nanoseconds

This makes t_unit_ns interpretable: choosing t_unit_ns = 50 means "50 ns of
timing difference looks the same as 1 spatial standard deviation to OPTICS."
The natural choice is the detector crossing time (~20 ns direct, ~40 ns with
reflections), so the recommended grid is [25, 40, 50, 75] ns.

--- Truth window (truth_window_ns) ---

Geant4 tracks every neutron scatter during thermalization.  A single neutron
capture event therefore has ~16 tight hits from the capture gamma (all within
~40 ns) plus ~1 outlier hit from a thermalization scatter that may be
thousands of nanoseconds away, still carrying the same neutron ancestor PDG.

From 10 k-event analysis of ANNIETree_MC.root:
  - median cluster delta_t  = 39.7 ns
  - at window = 75 ns: median frac_in = 1.000  (typical cluster fully inside)
  - at window = 75 ns: ~51 % of clusters have zero out-of-window hits
  - expanding beyond 75 ns yields < 2 % additional gain (bimodal gap confirmed)

truth_window_ns = 75 is therefore used to define what counts as a "recoverable
truth neutron hit" for purity/recall calculations.  Thermalization-outlier hits
(outside the window) are treated as acceptable noise; OPTICS labelling them -1
is not counted as a miss.  OPTICS still *sees* all hits including outliers —
the window only affects how we evaluate the result.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import OPTICS
from sklearn.preprocessing import StandardScaler


NEUTRON_CLASSES   = {1, 2, 3, 4}
NEUTRON_PDG       = 2112
MIN_MATCH_FRAC    = 0.5     # fraction of cluster hits from dominant trackID to call it matched
DEFAULT_T_UNIT    = 50.0    # ns — default time-axis unit (see module docstring)
DEFAULT_WINDOW    = 75.0    # ns — default truth window (see module docstring)
DEFAULT_PREFILTER = 2000.0  # ns — default hit pre-filter window (see _prefilter_hits)

# Clusters are tagged as "prompt signal" (not real spurious) when EITHER:
#   1. Timing:     cluster mean time < (capture ref - PROMPT_SIGNAL_THRESHOLD_NS).
#      Catches AmBe gamma (~-18,000 ns), muon prompt light (~-30,000 ns), etc.
#   2. Composition: cluster is class-5 dominant (>50%) with only stray neutron
#      contamination (≤ PROMPT_SIGNAL_MAX_NEUTRON_HITS hits).
#      Catches near-capture class-5 clusters that picked up 1-2 stray neutron hits.
PROMPT_SIGNAL_THRESHOLD_NS     = -500.0
PROMPT_SIGNAL_MAX_NEUTRON_HITS = 2       # stray neutron hits ≤ this → prompt signal

# Speed of light in water (m/ns).  Used for source ToF correction.
SOL_WATER = 0.299792458 * 0.75


# --------------------------------------------------------------------------- #
# Hit pre-filter  (performance-critical)
# --------------------------------------------------------------------------- #

def _prefilter_hits(df_event: pd.DataFrame,
                    df_clusters,
                    prefilter_ns: float = DEFAULT_PREFILTER) -> pd.DataFrame:
    """
    Reduce the number of hits fed to OPTICS to those within a time window
    around any ClusterFinder cluster time.

    Why this matters
    ----------------
    The processor writes *every* detector hit (dark noise + all physics),
    so a typical WCSim event can contain 200-500+ hits spread across a long
    event window.  OPTICS is O(n² log n), so going from 200 → 40 hits is a
    25× speedup per fit — turning an overnight run into ~10 minutes.

    The filter keeps hits within ±(prefilter_ns/2) of any CF cluster time.
    This captures all neutron capture hits (within ~40 ns of the cluster)
    plus a small fraction of dark noise from the same time region.  OPTICS
    still needs to classify that dark noise — it just doesn't need to see the
    dark noise from the other 49 µs of the event.

    Fallback behaviour
    ------------------
    - If df_clusters is None or empty: no filter is applied (return all hits).
    - If the filter removes so many hits that fewer than 2 remain: return
      all hits (avoids pathological empty-event edge cases).
    """
    if df_clusters is None or len(df_clusters) == 0:
        return df_event

    ct      = df_clusters["clusterTime"].to_numpy(float)
    hit_t   = df_event["t"].to_numpy(float)
    half_w  = prefilter_ns / 2.0

    mask = np.zeros(len(df_event), dtype=bool)
    for c in ct:
        mask |= (np.abs(hit_t - c) <= half_w)

    # Keep original integer index — caller uses it to re-align labels back
    # onto the full df_event via np indexing.  Do NOT reset_index here.
    filtered = df_event[mask]
    return filtered if len(filtered) >= 2 else df_event


# --------------------------------------------------------------------------- #
# Truth-window helper
# --------------------------------------------------------------------------- #

def _apply_truth_window(df_event: pd.DataFrame, truth_window_ns: float) -> np.ndarray:
    """
    For each neutron trackID present in df_event, compute the median hit time
    of that trackID's hits and mark hits within ±(truth_window_ns/2) as
    "in-window neutron hits".

    Returns a boolean array (length = len(df_event)) that is True only for
    hits that are both is_neutron==1 AND within the time window.

    Hits outside the window are genuine Geant4 tracks but represent
    thermalization scatters at microsecond timescales — they are treated as
    acceptable noise for evaluation purposes.
    """
    is_neutron  = df_event["is_neutron"].to_numpy(int).astype(bool)
    track_ids   = df_event["ancestor_trackID"].to_numpy(int)
    pdgs        = df_event["ancestor_pdg"].to_numpy(int)
    hit_t       = df_event["t"].to_numpy(float)
    half_win    = truth_window_ns / 2.0

    in_window = np.zeros(len(df_event), dtype=bool)
    neutron_mask = is_neutron & (pdgs == NEUTRON_PDG)

    for tid in np.unique(track_ids[neutron_mask]):
        tid_mask = neutron_mask & (track_ids == tid)
        if not tid_mask.any():
            continue
        median_t = np.median(hit_t[tid_mask])
        within   = np.abs(hit_t - median_t) <= half_win
        in_window |= (tid_mask & within)

    return in_window


# --------------------------------------------------------------------------- #
# OPTICS per event
# --------------------------------------------------------------------------- #

def run_optics_on_event(df_event: pd.DataFrame,
                        min_samples:  int   = 5,
                        xi:           float = 0.05,
                        metric:       str   = "euclidean",
                        t_unit_ns:    float = DEFAULT_T_UNIT,
                        source_pos_m: "Optional[np.ndarray]" = None) -> np.ndarray:
    """
    Run OPTICS on one event's hits.

    Scaling:
      - x, y, z  →  StandardScaler (zero mean, unit variance per axis)
      - t         →  divided by t_unit_ns  (fixed physical unit, NOT re-standardised)

    This decoupling is critical: StandardScaler on t would erase any manual
    scaling choice.  See module docstring for the physical motivation.

    Parameters
    ----------
    t_unit_ns : float
        1 OPTICS distance unit in the time axis = t_unit_ns nanoseconds.
        Physically: choose ~detector-crossing time (~20-50 ns for ANNIE).
        With source ToF correction, signal hits cluster within ~2-5 ns,
        so a smaller value (5-10 ns) becomes appropriate.

    source_pos_m : np.ndarray of shape (3,) or None
        Known AmBe source position in **metres** (same coordinate system as
        hit x,y,z in the parquet).  When provided, the time axis is replaced
        by the ToF-corrected time:

            t_corr_i = t_i  -  |r_pmt_i - r_source| / c_water

        This collapses all Cherenkov hits from a genuine neutron capture
        (emitted nearly simultaneously at a point near the source) to within
        ~2-5 ns, regardless of which PMT they hit.  Dark noise and beam-
        induced background hits at random times are not collapsed and remain
        spread.  This makes OPTICS clusters much more compact in the time
        dimension, allowing a smaller t_unit_ns and lower min_samples.

        IMPORTANT: source_pos_m must be in metres.  The source_positions dict
        in data/processor.py stores positions in cm — divide by 100 before
        passing here.  Default (None) disables the correction.
    """
    X = df_event[["x", "y", "z", "t"]].to_numpy(dtype=float, copy=True)

    # Step 1: scale xyz spatially
    X_xyz = StandardScaler().fit_transform(X[:, :3])

    # Step 2: build the time axis
    t_raw = X[:, 3]
    if source_pos_m is not None:
        # Source ToF correction: subtract photon travel time from source to each PMT.
        # For AmBe analysis the source position is known, so this gives a much
        # tighter time representation for genuine Cherenkov clusters.
        src = np.asarray(source_pos_m, dtype=float)
        dists = np.linalg.norm(X[:, :3] - src[np.newaxis, :], axis=1)
        t_axis = t_raw - dists / SOL_WATER
    else:
        t_axis = t_raw

    X_t = t_axis[:, np.newaxis] / t_unit_ns

    X_scaled = np.hstack([X_xyz, X_t])

    if len(X_scaled) < min_samples:
        return np.full(len(X_scaled), -1, dtype=int)

    return OPTICS(min_samples=min_samples, xi=xi,
                  metric=metric).fit_predict(X_scaled)


# --------------------------------------------------------------------------- #
# ClusterFinder baseline: time-proximity membership
# --------------------------------------------------------------------------- #

def assign_clusterfinder_labels(df_pulses: pd.DataFrame,
                                df_clusters,
                                tmin_margin_ns: float = 5.0,
                                tmax_margin_ns: float = 20.0) -> np.ndarray:
    if df_clusters is None or len(df_clusters) == 0:
        return np.full(len(df_pulses), -1, dtype=int)
    ct     = df_clusters["clusterTime"].to_numpy(float)
    labels = np.full(len(df_pulses), -1, dtype=int)
    pulse_t = df_pulses["t"].to_numpy(float)
    for i, tp in enumerate(pulse_t):
        dt = tp - ct
        in_window = (dt > -tmin_margin_ns) & (dt < tmax_margin_ns)
        if not in_window.any():
            continue
        candidates = np.where(in_window)[0]
        labels[i]  = int(candidates[np.argmin(np.abs(dt[candidates]))])
    return labels
