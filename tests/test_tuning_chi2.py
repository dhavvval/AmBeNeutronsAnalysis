import numpy as np

from ambe.tuning.chi2 import build_table, chi2_once, generate_merged_bins


def _rec(rng, n_per_pos, mean):
    rec = {"x": [], "y": [], "z": []}
    for g in ("total", "hamamatsu"):
        rec[f"q_masked_{g}"] = []
        rec[f"n_masked_{g}"] = []
    for (x, y, z) in [(0, 100, 0), (0, 0, 0), (0, -100, 0)]:
        q = rng.gamma(4.0, mean / 4.0, n_per_pos)
        rec["x"] += [x] * n_per_pos; rec["y"] += [y] * n_per_pos; rec["z"] += [z] * n_per_pos
        rec["q_masked_total"] += list(q); rec["n_masked_total"] += [10] * n_per_pos
        rec["q_masked_hamamatsu"] += list(q / 3); rec["n_masked_hamamatsu"] += [3] * n_per_pos
    return {k: np.asarray(v) for k, v in rec.items()}


def test_merged_bins_reach_min_counts():
    bins = np.arange(0, 11, 1.0)
    d = np.array([1, 2, 30, 30, 5, 5, 5, 30, 1, 1])
    m = np.array([12, 12, 30, 30, 2, 2, 20, 30, 0, 12])
    nb = generate_merged_bins(bins, d, m)
    hd, _ = np.histogram(np.repeat(bins[:-1] + 0.5, d), nb)
    hm, _ = np.histogram(np.repeat(bins[:-1] + 0.5, m), nb)
    assert (hd[:-1] >= 10).all() and (hm[:-1] >= 10).all()


def test_identical_samples_give_zero():
    v = np.linspace(5, 69, 640)
    c, ndf = chi2_once(v, v, np.arange(5, 70, 1.0))
    assert c == 0 and ndf > 0


def test_per_row_jobs_invariant():
    rng = np.random.default_rng(1)
    data, mc = _rec(rng, 400, 30.0), _rec(rng, 600, 32.0)
    kw = dict(groups=["total", "hamamatsu"], depths=[100, 0, -100], trials=20, seed=7, rng_mode="per_row")
    a = build_table(data, mc, **kw, jobs=1)
    b = build_table(data, mc, **kw, jobs=2)
    assert a.equals(b)


def test_empty_trailing_bins_skipped():
    v = np.linspace(5, 60, 500)
    c, ndf = chi2_once(v, v, np.arange(5, 70, 1.0))
    assert c == 0 and ndf > 0
