import numpy as np
import pytest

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


def test_surrogate_finds_interpolated_qe():
    import numpy as np
    from ambe.tuning.chi2 import surrogate_chi2_curve
    rng = np.random.default_rng(1)
    base = rng.gamma(9.0, 20.0, 400_000)
    dv = base[:20_000] * 1.50
    mvs = [base[100_000:] * q for q in (1.20, 1.40, 1.60)]
    grid = np.round(np.arange(1.0, 2.0, 0.01), 3)
    chi, dof, *_ = surrogate_chi2_curve(dv, mvs, [1.20, 1.40, 1.60], grid, np.arange(0, 800, 10))
    assert abs(grid[np.argmin(chi)] - 1.50) <= 0.03
    assert chi.min() / dof < 2.0


def test_unique_pmt_observables():
    from ambe.tuning.chi2 import build_all_lookups, count_unique_pmts, obs_values
    types = np.array(["Hamamatsu", "Watchboy", "LUX"])
    lk = build_all_lookups(types, [334])
    u = count_unique_pmts([332, 332, 333, 334], lk)
    assert (u["masked_total"], u["nomask_total"], u["masked_hamamatsu"], u["masked_lux_etel"]) == (2, 3, 1, 0)
    rec = {"q_x": np.array([6.0, 0.0]), "n_x": np.array([3, 0]), "u_x": np.array([2, 0])}
    assert obs_values(rec, "x", "npmt").tolist() == [2.0, 0.0]
    assert obs_values(rec, "x", "qperpmt").tolist() == [3.0, 0.0]
    rec.pop("u_x")
    with pytest.raises(ValueError):
        obs_values(rec, "x", "npmt")


def test_drop_repeat_hits():
    from ambe.tuning.doran_inputs import drop_repeat_hits
    ids, pe = drop_repeat_hits([333, 332, 332, 332, 333, 334], [5.0, 2.0, 3.0, 9.0, 1.0, 4.0], [10.0, 7.0, 7.0, 60.0, 80.0, 0.0])
    assert ids.tolist() == [332, 333, 334] and pe.tolist() == [3.0, 5.0, 4.0]
    assert len(drop_repeat_hits([], [], [])[0]) == 0
