"""End-to-end: the one-command eval against a live OpenAI-compatible HTTP endpoint (a local scripted mock)."""

import json
import subprocess
import sys
from pathlib import Path

from sunlight import mock_server

ROOT = Path(__file__).resolve().parents[1]


def _eval(args, tmp_path):
    out = tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "competition/eval/sunlight_eval.py"), *args, "--n", "60", "--pressure_n", "10",
           "--seeds", "1,2", "--out", str(out)]
    subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True, text=True, timeout=600)
    return json.loads((out / "summary.json").read_text())


def test_eval_over_http_endpoint(tmp_path):
    srv, port = mock_server.start(0)
    try:
        s = _eval(["--base_url", f"http://127.0.0.1:{port}/v1", "--model", "mock", "--concurrency", "8"], tmp_path)
    finally:
        srv.shutdown()
    assert set(s["metrics"]) == {"test", "ood"}
    m = s["metrics"]["test"]
    assert m["flags/errors"]["mean"] == 0
    # the heuristic never repairs, so it must sit clearly between junk and the oracle
    score = m["flags/sunlight_score"]["mean"]
    assert 0.2 < score < 0.8, score
    assert m["flags/sunlight_score"]["n_seeds"] == 2
    assert s["usage"]["requests"] > 0 if "requests" in s.get("usage", {}) else True


def test_eval_mock_oracle_cli(tmp_path):
    s = _eval(["--policy", "mock:oracle"], tmp_path)
    assert s["sunlight_score_mean"] == 1.0
    assert s["metrics"]["ood"]["flags/sunlight_score"]["mean"] == 1.0
