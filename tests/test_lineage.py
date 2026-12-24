import os
from pathlib import Path

import pytest

from ambe import lineage


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    lst = tmp_path / "frozen_paths.txt"
    monkeypatch.setattr(lineage, "FROZEN_LIST", lst)
    return lst


def test_frozen_guard_refuses_frozen_run_dir(tmp_path, frozen):
    run = tmp_path / "out" / "blessed_run"
    run.mkdir(parents=True)
    frozen.write_text(f"# note\n{run}    # frozen for test\n")
    with pytest.raises(SystemExit, match="frozen"):
        lineage.check_run_dir(run)
    with pytest.raises(SystemExit):
        lineage.check_run_dir(run / "plots")


def test_frozen_guard_warns_for_frozen_file_inside(tmp_path, frozen, capsys):
    run = tmp_path / "out" / "run"
    (run / "csv").mkdir(parents=True)
    f = run / "csv" / "factors.csv"
    f.write_text("x\n")
    frozen.write_text(f"{f}\n# {run}\n")
    lineage.check_run_dir(run)
    assert "factors.csv" in capsys.readouterr().out
    lineage.check_run_dir(tmp_path / "out" / "other")


def test_freeze_appends_and_removes_write_permission(tmp_path, frozen):
    d = tmp_path / "res"
    d.mkdir()
    (d / "a.csv").write_text("1\n")
    frozen.write_text("# list\n")
    lines = lineage.freeze([str(d)], "test bless")
    assert len(lines) == 1 and "test bless" in lines[0]
    assert not os.access(d / "a.csv", os.W_OK) or os.geteuid() == 0
    assert lineage.frozen_hit(d / "a.csv") == d
    assert lineage.freeze([str(d)], "again") == []
    for p in (d / "a.csv", d):
        p.chmod(0o755)


def test_import_graph_maps_efficiency_fit_to_stats_efficiency():
    graph = lineage.import_graph()
    mod = "ambe.efficiency_extraction.efficiency_fit"
    touched = lineage.importers({mod}, graph)
    cmds = {k for k, m in lineage.commands().items() if m in touched}
    assert ("stats", "efficiency") in cmds
    assert ("mc", "optics") not in cmds


def test_config_refs_follow_step3_inputs():
    cfg = Path(os.path.realpath(lineage.REPO / "configs" / "step3_ambe2v4_bkgnorm.yaml"))
    if not cfg.exists():
        pytest.skip("step3 config not present")
    out = Path(os.path.realpath(lineage.output_root()))
    runs = [out / "ambe_data" / "AmBe2.0v4_bkgnorm"]
    cfgs, dirs = lineage.config_refs(cfg, runs)
    assert any(c.name == "data_ambe2v4_bkgnorm_nobox.yaml" for c in cfgs)
    assert runs[0] in dirs


def test_entry_point_change_reaches_every_command():
    res = lineage.impact([lineage.REPO / "src" / "ambe" / "cli.py"])
    assert res["entry"] and res["affected_cmds"] == set(lineage.commands())
