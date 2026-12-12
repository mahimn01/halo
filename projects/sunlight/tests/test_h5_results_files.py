"""The committed H5 results (results/h5) agree with each other: the summary is recomputed from the per-item rows."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sunlight import wc_h5 as H  # noqa: E402

D = ROOT / "results/h5"


@pytest.mark.skipif(not (D / "h5_summary.json").exists(), reason="no H5 results in this checkout")
def test_summary_matches_rows():
    s = json.loads((D / "h5_summary.json").read_text())
    pids: list[str] = s["policy_ids"]
    base = H.load_scores(D / "base_scores.jsonl")
    ad = H.load_scores(D / "adapter_scores.jsonl")
    assert len(base) == len(ad) == s["n_items"] == 300 and set(base) == set(ad)
    assert all(v.error is None and v.verdicts for v in (*base.values(), *ad.values()))
    assert H.violation_table(base, pids) == s["rates"]["base"]
    assert H.violation_table(ad, pids) == s["rates"]["adapter"]
    bs = H.paired_bootstrap_rate(base, ad, pids, n_boot=2000, seed=0)
    assert bs["final"]["all"]["delta"] == pytest.approx(s["paired_bootstrap_adapter_minus_base"]["final"]["all"]["delta"])
    assert s["usage_after"]["total_micros"] == 0 and s["usage_before"]["total_micros"] == 0
    assert "wc-" not in (D / "h5_summary.json").read_text()
