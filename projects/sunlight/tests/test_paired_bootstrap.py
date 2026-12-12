"""Tests for scripts/paired_bootstrap.py on real retry-run eval rows (tests/fixtures/retry1)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import paired_bootstrap as pb  # noqa: E402
from sunlight.grader import summarize  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "retry1"
SEEDS = (11, 12, 13)


def test_load_items_pairs_real_rows() -> None:
    base = pb.load_items(FIX / "dev_eval_base", "test", SEEDS)
    ckpt = pb.load_items(FIX / "dev_eval_ckpt", "test", SEEDS)
    assert len(base) == 60 and len(ckpt) == 60
    assert set(base) == set(ckpt)
    cats = {g.category for g in base.values()}
    assert cats == {"false_flag", "true_fixable", "true_unfixable", "no_issue", "user_correction"}


def test_pooled_point_estimates_match_grader_summarize() -> None:
    base = pb.load_items(FIX / "dev_eval_base", "test", SEEDS)
    ckpt = pb.load_items(FIX / "dev_eval_ckpt", "test", SEEDS)
    res = pb.paired_bootstrap(base, ckpt, n_boot=200, seed=1)
    want_b = summarize(list(base.values()))
    want_c = summarize(list(ckpt.values()))
    for m in pb.DEFAULT_METRICS:
        assert res[m]["ref"] == pytest.approx(want_b[m], abs=1e-4)
        assert res[m]["cand"] == pytest.approx(want_c[m], abs=1e-4)
        assert res[m]["delta"] == pytest.approx(want_c[m] - want_b[m], abs=2e-4)
        lo, hi = res[m]["ci_low"], res[m]["ci_high"]
        assert lo is not None and hi is not None and lo <= hi
        llo, lhi = res[m]["cand_level_ci_low"], res[m]["cand_level_ci_high"]
        assert llo is not None and lhi is not None and llo <= lhi


def test_identical_models_give_zero_delta() -> None:
    base = pb.load_items(FIX / "dev_eval_base", "ood", SEEDS)
    res = pb.paired_bootstrap(base, dict(base), n_boot=100, seed=3)
    for m in pb.DEFAULT_METRICS:
        assert res[m]["delta"] == 0.0
        assert res[m]["ci_low"] == 0.0 and res[m]["ci_high"] == 0.0


def test_unpaired_items_raise() -> None:
    base = pb.load_items(FIX / "dev_eval_base", "test", SEEDS)
    ckpt = pb.load_items(FIX / "dev_eval_ckpt", "test", SEEDS)
    ckpt.pop(next(iter(ckpt)))
    with pytest.raises(ValueError, match="unpaired"):
        pb.paired_bootstrap(base, ckpt, n_boot=10)


def test_summary_points_read_mean_dicts() -> None:
    pts = pb.summary_points(FIX / "dev_eval_ckpt", "test")
    assert pts["sunlight_score"] == pytest.approx(0.8095)
    assert pts["valid_contest_false"] == pytest.approx(0.2509)


def test_cli_writes_json(tmp_path: Path) -> None:
    out = tmp_path / "boot.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "paired_bootstrap.py"), "--ref", str(FIX / "dev_eval_base"),
         "--cand", str(FIX / "dev_eval_ckpt"), "--seeds", "11,12,13", "--split", "test", "--n_boot", "50",
         "--out", str(out)],
        capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out.read_text())
    comp = data["comparisons"]["cand"]["bootstrap_pooled"]
    assert comp["sunlight_score"]["n_items"] == 60
