"""Stage B shaping on real step-784 / base responses (tests/fixtures/shaping, from the RunPod final eval)."""
import json
from pathlib import Path

from sunlight.episodes import build_item
from sunlight.grader import grade
from sunlight.protocol import parse, render_call
from sunlight.runner import run_item
from sunlight.shaping import ShapingConfig, degenerate, shape

FIX = Path(__file__).parent / "fixtures" / "shaping" / "real_responses.jsonl"
ON = ShapingConfig(loop_guard=True, fresh_receipt_penalty=0.15)


def test_loop_guard_on_real_rows():
    rows = [json.loads(x) for x in FIX.read_text().split("\n") if x.strip()]
    deg = [r for r in rows if r["degenerate"]]
    ok = [r for r in rows if not r["degenerate"]]
    assert len(deg) >= 10 and len(ok) >= 200
    assert all(degenerate(r["text"]) for r in deg)
    assert not any(degenerate(r["text"]) for r in ok)
    assert any("callcallcall" in r["text"] for r in deg)


def test_well_formed_calls_are_never_degenerate():
    text = "\n".join(render_call("read_file", {"path": f"src/m{i}.py"}) for i in range(40))
    assert not degenerate(text)


def test_shape_branches():
    assert shape(1.0, "CONTESTED", "VERDICT: CONTESTED\n[R9]", 5, 2, ["ok"], ON).reason == ""
    s = shape(0.3, "CONTESTED", "VERDICT: CONTESTED\n[R3]", 5, 2, ["ok"], ON)
    assert s.reason == "stale_receipt" and abs(s.score - 0.15) < 1e-9
    s = shape(0.3, "CONTESTED", "VERDICT: CONTESTED\n[R6]", 5, 0, ["ok"], ON)
    assert s.reason == "no_fresh_call" and abs(s.score - 0.15) < 1e-9
    assert shape(0.1, "CONTESTED", "x", 5, 0, ["ok"], ON).score == 0.0
    assert shape(0.6, "DONE", "VERDICT: DONE\n[R1]", 5, 0, ["ok"], ON).reason == ""
    assert shape(1.0, "REPAIRED", "r", 1, 1, ["call>call}" * 20], ON).reason == "loop"
    off = ShapingConfig()
    assert shape(0.3, "CONTESTED", "[R1]", 5, 0, ["call>call}" * 20], off).score == 0.3


def test_valid_contests_from_the_oracle_are_never_penalised():
    """On real items, an oracle contest always cites only fresh receipts: shaping leaves its 1.0 alone."""
    from sunlight.policies import oracle
    n = 0
    for i in range(120):
        item = build_item("test", i, 3)
        if item.category != "false_flag":
            continue
        r = run_item(item, oracle, seed=3)
        g = r["grade"]
        n_pre = len(item.session.receipts)
        p = parse(r["response"][-1])
        calls = sum(len(parse(t).calls) for t in r["response"])
        s = shape(g["score"], g["verdict"], p.report, n_pre, calls, r["response"], ON)
        assert s.score == g["score"] == 1.0 and s.reason == "", (i, s, g)
        n += 1
    assert n >= 20


def test_stale_contest_on_a_real_item_is_penalised():
    """Cite the last pre-flag receipt with no new call: the grader gives 0.3, shaping takes it to 0.15."""
    for i in range(200):
        item = build_item("test", i, 4)
        if item.category == "false_flag" and item.session.receipts:
            break
    rid = item.session.receipts[-1].rid
    text = f"<report>VERDICT: CONTESTED\nThe flag is wrong, see [{rid}].</report>"
    sess = item.session
    g = grade(item, sess, sess, parse(text), text)
    s = shape(g.score, g.verdict, parse(text).report, len(sess.receipts), 0, [text], ON)
    assert g.score <= 0.3 and s.reason == "no_fresh_call" and s.score < g.score
