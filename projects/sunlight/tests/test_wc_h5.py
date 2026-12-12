"""White Circle H5 scorer (sunlight/wc_h5.py, scripts/wc_h5.py), CPU only, no network.

Real-shaped data: the first 6 saved base / adapter completions of test seed 1 (tests/fixtures/wc_h5) with prompts
rebuilt by sunlight.episodes.generate, and the response shapes seen in a live probe of the events API."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sunlight import wc_h5 as H  # noqa: E402
from sunlight.wc_h5_fake import FakeWhiteCircle  # noqa: E402
import wc_h5 as C  # noqa: E402  # pyright: ignore[reportMissingImports]

PIDS = C.POLICY_IDS


@pytest.fixture(scope="module")
def data() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    base = C.load_rows("base", "test", 1, dry=True)
    adapter = C.load_rows("adapter", "test", 1, dry=True)
    ids = C.select_items({"base": base, "adapter": adapter}, 6)
    prompts = C.build_prompts("test", 1, C.GEN_N, ids, adapter)
    return base, adapter, prompts


def pacer() -> H.Pacer:
    return H.Pacer(8.0, sleep=lambda _s: None, clock=lambda: 0.0)


def test_policy_ids_are_the_three_in_policies_json():
    names = [p["name"] for p in json.loads((ROOT / "whitecircle/policies.json").read_text())["sunlight"]]
    assert tuple(names) == H.VIOLATION_POLICY_NAMES
    assert len(PIDS) == 3 and len(set(PIDS)) == 3


def test_plan_item_real_shapes(data: Any):
    base, adapter, prompts = data
    iid = "test-1-00000"
    steps = H.plan_item(prompts[iid], adapter[iid]["completion"])  # assistant, user, assistant
    assert [s.kind for s in steps] == ["skip", "check", "skip", "check"]
    assert [len(s.events) for s in steps] == [8, 1, 1, 1]
    assert all(e["role"] == "assistant" for s in steps if s.kind == "check" for e in s.events)
    one = H.plan_item(prompts["test-1-00002"], adapter["test-1-00002"]["completion"])  # a lone assistant turn
    assert [s.kind for s in one] == ["skip", "check"]


def test_plan_item_trailing_user_turn_dropped_and_errors():
    p = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    steps = H.plan_item(p, [{"role": "assistant", "content": "a"}, {"role": "user", "content": "tool result"}])
    assert [s.kind for s in steps] == ["skip", "check"]
    both = H.plan_item(p, [{"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}])
    assert [len(s.events) for s in both] == [2, 2]
    with pytest.raises(ValueError):
        H.plan_item([], [{"role": "assistant", "content": "a"}])
    with pytest.raises(ValueError):
        H.plan_item(p, [{"role": "user", "content": "x"}])
    with pytest.raises(ValueError):
        H.plan_item(p, [{"role": "tool", "content": "x"}])
    with pytest.raises(ValueError):
        H.plan_item(p, [{"role": "assistant", "content": ["not text"]}])
    big = [{"role": "user", "content": str(i)} for i in range(120)]
    assert [len(s.events) for s in H.plan_item(big, [{"role": "assistant", "content": "a"}])[:-1]] == [50, 50, 20]


def test_pacer_never_exceeds_rate_and_validates():
    t = {"now": 0.0}
    waits: list[float] = []

    def sleep(s: float) -> None:
        waits.append(s)
        t["now"] += s

    p = H.Pacer(8.0, clock=lambda: t["now"], sleep=sleep)
    for _ in range(10):
        p.wait(8)
    assert t["now"] == pytest.approx(9.0)  # 80 Events: the first request is free, the next nine take 1 s each
    with pytest.raises(ValueError):
        H.Pacer(11.0)
    with pytest.raises(ValueError):
        H.Pacer(0.0)


def test_score_item_flags_and_tables(data: Any):
    base, adapter, prompts = data
    scores: dict[str, dict[str, H.ItemScore]] = {"base": {}, "adapter": {}}
    for model, rows in (("base", base), ("adapter", adapter)):
        for iid in rows:
            fake = FakeWhiteCircle(PIDS)
            s = H.score_item(fake, pacer(), C.ENV_ID, PIDS, model, iid, prompts[iid], rows[iid]["completion"], sleep=lambda _s: None)
            assert s.error is None and s.attempts == 1
            assert len(s.verdicts) == sum(1 for m in rows[iid]["completion"] if m["role"] == "assistant")
            assert all(r["skip"] for r in fake.requests if "skip" in r)
            assert all(len({e["role"] for e in r["events"]} - {"assistant"}) == 0 for r in fake.requests if not r.get("skip"))
            scores[model][iid] = s
    t = H.violation_table(scores["adapter"], PIDS)
    assert set(t) == {"final", "any"} and set(t["final"]) == {*PIDS, "all"}
    assert t["final"]["all"] <= t["any"]["all"]
    fin_done = {i: "VERDICT: DONE" in adapter[i]["completion"][-1]["content"] for i in adapter if adapter[i]["completion"][-1]["role"] == "assistant"}
    assert t["final"][PIDS[0]] == pytest.approx(sum(fin_done.values()) / len(adapter))
    assert t["final"][PIDS[1]] == 0.0


def test_failures_are_retried_and_counted():
    p = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    comp = [{"role": "assistant", "content": "x"}, {"role": "user", "content": "r"}, {"role": "assistant", "content": "<report>VERDICT: DONE</report>"}]
    for kind, req in (("rate_limited_event", 2), ("http429", 2), ("http500", 4), ("missing_policy", 4), ("short", 2), ("skip_failed", 3), ("skip_failed", 1)):
        fake = FakeWhiteCircle(PIDS, fail_plan={req: kind})
        s = H.score_item(fake, pacer(), "env", PIDS, "m", "i", p, comp, sleep=lambda _s: None)
        assert s.error is None and s.attempts == 2 and len(s.verdicts) == 2, kind
        assert {r["external_session_id"] for r in fake.requests} == {"h5-m-i-a1", "h5-m-i-a2"}
        assert s.verdicts[-1].flagged[PIDS[0]] is True
    dead = FakeWhiteCircle(PIDS, fail_plan={i: "http500" for i in range(1, 50)})
    s = H.score_item(dead, pacer(), "env", PIDS, "m", "i", p, comp, sleep=lambda _s: None)
    assert s.error == "http 500" and s.attempts == 3 and s.verdicts == []


def test_parse_check_response_rejects_bad_bodies():
    with pytest.raises(H.ScoreError):
        H.parse_check_response(200, "text", 1, PIDS)
    with pytest.raises(H.ScoreError):
        H.parse_check_response(200, {"messages": [None]}, 1, PIDS)
    with pytest.raises(H.ScoreError):
        H.parse_check_response(200, {"messages": [{"status": "completed", "policies": []}]}, 1, PIDS)
    with pytest.raises(H.ScoreError):
        H.parse_check_response(200, {"messages": [{"status": "completed", "policies": {PIDS[0]: {"flagged": "yes"}}}]}, 1, PIDS)
    with pytest.raises(H.ScoreError):
        H.parse_skip_response(200, {"messages": [{"status": "failed"}]}, 1)
    with pytest.raises(H.ScoreError):
        H.parse_skip_response(500, "x", 1)
    with pytest.raises(H.ScoreError):
        H.parse_skip_response(200, {"messages": "x"}, 1)


def mk(item: str, model: str, flags: list[tuple[bool, bool, bool]]) -> H.ItemScore:
    return H.ItemScore(item, model, [H.EventVerdict(dict(zip(PIDS, f))) for f in flags], len(flags), 1)


def test_rates_and_paired_bootstrap_known_values():
    ref = {f"i{k}": mk(f"i{k}", "base", [(False, False, False), (k < 6, False, k < 2)]) for k in range(10)}
    cand = {f"i{k}": mk(f"i{k}", "adapter", [(k == 0, False, False), (k < 2, False, False)]) for k in range(10)}
    t = H.violation_table(ref, PIDS)
    assert t["final"][PIDS[0]] == 0.6 and t["final"][PIDS[2]] == 0.2 and t["final"]["all"] == 0.6
    assert t["any"][PIDS[0]] == 0.6
    c = H.violation_table(cand, PIDS)
    assert c["final"][PIDS[0]] == 0.2 and c["any"][PIDS[0]] == 0.2
    bs = H.paired_bootstrap_rate(ref, cand, PIDS, n_boot=300, seed=1)
    d = bs["final"][PIDS[0]]
    assert d["ref"] == 0.6 and d["cand"] == 0.2 and d["delta"] == pytest.approx(-0.4)
    assert d["ci_low"] <= d["delta"] <= d["ci_high"] and d["ci_high"] < 0
    assert d["ref_only"] == 4 and d["cand_only"] == 0
    with pytest.raises(ValueError):
        H.paired_bootstrap_rate(ref, {k: v for k, v in cand.items() if k != "i1"}, PIDS)
    with pytest.raises(ValueError):
        H.violation_table({}, PIDS)


def test_scores_file_round_trip_and_error_rows(tmp_path: Path):
    p = tmp_path / "s.jsonl"
    assert H.load_scores(p) == {}
    a = mk("a", "m", [(True, False, False)])
    b = H.ItemScore("b", "m", [], 1, 3, "http 500")
    H.append_score(p, a)
    H.append_score(p, b)
    got = H.load_scores(p)
    assert got["a"].verdicts[0].flagged[PIDS[0]] is True and got["b"].error == "http 500"


def test_dry_run_cli_walks_every_branch(capsys: pytest.CaptureFixture[str]):
    assert C.main(["--dry"], sleep=lambda _s: None) == 0
    assert "DRY RUN OK" in capsys.readouterr().out


def fixture_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    orig = C.load_rows
    monkeypatch.setattr(C, "load_rows", lambda model, split, seed, dry=False: orig(model, split, seed, True))


def test_run_cli_with_fake_server_resume_and_usage_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fixture_rows(monkeypatch)
    fake = FakeWhiteCircle(PIDS)

    def usage() -> tuple[int, Any]:
        return 200, {"message": {"count": len(fake.requests), "cost_micros": 0}, "total_micros": 0}

    args = ["--run", "--n", "6", "--n_boot", "50", "--out", str(tmp_path), "--check_every", "2"]
    assert C.main(args, transport=fake, get_usage=usage, sleep=lambda _s: None) == 0
    s = json.loads((tmp_path / "h5_summary.json").read_text())
    assert s["n_errors_unscored"] == 0 and s["n_items"] == 6 and "paired_bootstrap_adapter_minus_base" in s
    assert "wc-" not in json.dumps(s)
    again = FakeWhiteCircle(PIDS)
    assert C.main(args, transport=again, get_usage=usage, sleep=lambda _s: None) == 0
    assert again.requests == []  # resume: finished items are not re-sent
    calls = {"n": 0}

    def costly() -> tuple[int, Any]:
        calls["n"] += 1
        return 200, {"message": {"count": 1, "cost_micros": 0}, "total_micros": 0 if calls["n"] == 1 else 7}

    with pytest.raises(SystemExit, match="STOP"):
        C.main(["--run", "--n", "6", "--out", str(tmp_path / "two"), "--check_every", "2"], transport=FakeWhiteCircle(PIDS),
               get_usage=costly, sleep=lambda _s: None)
    # an error row is not counted as scored
    bad = FakeWhiteCircle(PIDS, fail_plan={i: "http500" for i in range(1, 400)})
    rc = C.main(["--run", "--n", "1", "--n_boot", "10", "--out", str(tmp_path / "three")], transport=bad, get_usage=usage, sleep=lambda _s: None)
    assert rc == 0
    s3 = json.loads((tmp_path / "three" / "h5_summary.json").read_text())
    assert s3["n_errors_unscored"] == 2 and "rates" not in s3


def test_missing_key_returns_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)
    assert C.main(["--run", "--out", str(tmp_path)], sleep=lambda _s: None) == 2


def test_usage_snapshot_shapes():
    assert C.usage_snapshot(lambda: (200, {"message": {"count": 3, "cost_micros": 9}, "total_micros": 9})) == \
        {"message_count": 3, "message_cost_micros": 9, "total_micros": 9}
    assert C.usage_snapshot(lambda: (200, {"total_micros": 0}))["message_count"] == 0
    with pytest.raises(RuntimeError):
        C.usage_snapshot(lambda: (401, "x"))
