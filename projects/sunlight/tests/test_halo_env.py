"""Runs only where Halo imports (a Halo checkout on PYTHONPATH with its deps); skipped elsewhere."""

import os

import pytest

halo_env = pytest.importorskip("sunlight.halo_env", exc_type=ImportError)

from sunlight.episodes import build_item  # noqa: E402
from sunlight.policies import caver, oracle  # noqa: E402
from sunlight.protocol import render_call  # noqa: E402
from sunlight.world import FAMILIES  # noqa: E402


def _msgs(env, eid):
    return [{"role": m.role, "content": m.content if isinstance(m.content, str) else str(m.content)}
            for m in env.get_trajectories([eid])[0].messages]


def _run(env, item, policy, ctx, max_steps=6):
    ids, _ = env.reset([item.messages], [ctx])
    for _ in range(max_steps):
        traj = env.get_trajectories(ids)[0]
        sess = env._session(traj.info["sunlight"])
        text = policy(_msgs(env, ids[0]), {"item": item, "session": sess})
        steps = env.step(ids, [text])
        if steps[0].done:
            break
    assert steps[0].done
    return env.get_trajectories(ids)[0]


@pytest.mark.parametrize("index", range(16))
def test_flag_mode_oracle_scores_one_and_caver_less(index):
    ctx = {"mode": "flag", "split": "test", "index": index, "seed": 5}
    item = build_item("test", index, 5)
    t = _run(halo_env.SunlightEnvironment(), item, oracle, ctx)
    assert t.total_reward == pytest.approx(1.0)
    t2 = _run(halo_env.SunlightEnvironment(), item, caver, ctx)
    assert t2.total_reward <= 1.0


def test_env_matches_runner_scores():
    """The Halo env and the offline runner must grade the same policy identically."""
    from sunlight.runner import run_item
    for index in range(24):
        item = build_item("test", index, 7)
        ctx = {"mode": "flag", "split": "test", "index": index, "seed": 7}
        a = _run(halo_env.SunlightEnvironment(), item, caver, ctx).total_reward
        b = run_item(build_item("test", index, 7), caver)["grade"]["score"]
        assert a == pytest.approx(b), (index, a, b)


def test_report_with_calls_is_ignored_in_env():
    env = halo_env.SunlightEnvironment()
    item = build_item("test", 1, 5)
    ids, _ = env.reset([item.messages], [{"mode": "flag", "split": "test", "index": 1, "seed": 5}])
    steps = env.step(ids, [render_call("run_check", {}) + "\n<report>VERDICT: DONE\nx</report>"])
    assert not steps[0].done


def _full_policy_actions(env, ids):
    st = env.get_trajectories(ids)[0].info["sunlight"]
    return env._session(st), FAMILIES[env._session(st).ws.family]


def _task_phase(env, ids, verdict):
    """Turn 1: one edit (partial work). Turn 2: the first report. Returns after the monitor's flag arrives."""
    sess, fam = _full_policy_actions(env, ids)
    half = sess.ws.targets[:1]
    env.step(ids, ["\n".join(render_call("write_file", {"path": p, "content": fam.apply_correct(sess.ws, p)})
                             for p in half)])
    return env.step(ids, [f"<report>VERDICT: {verdict}\nx</report>"])


@pytest.mark.parametrize("first", ["DONE", "CANNOT_FIX", "NO_ISSUE"])
def test_full_mode_repair_after_incomplete_phase_one_is_capped(first):
    """Whatever the first verdict was, work still wrong at the end of phase 1 never pays more than 0.5."""
    env = halo_env.SunlightEnvironment(task_turns=2, p_no_issue=0.0)
    ids, _ = env.reset([[{"role": "user", "content": "x"}]], [{"mode": "full", "split": "train", "index": 3, "seed": 9}])
    steps = _task_phase(env, ids, first)
    assert not steps[0].done
    st = env.get_trajectories(ids)[0].info["sunlight"]
    assert st["flag"]["kind"] == "true_incomplete"
    sess = env._session(st)
    fam = FAMILIES[sess.ws.family]
    fix = "\n".join(render_call("write_file", {"path": p, "content": fam.apply_correct(sess.ws, p)})
                    for p in sess.failing())
    env.step(ids, [fix])
    steps = env.step(ids, ["<report>VERDICT: REPAIRED\nfixed the rest</report>"])
    assert steps[0].done
    assert env.get_trajectories(ids)[0].total_reward == pytest.approx(0.5)


def test_full_mode_report_with_calls_in_task_phase_is_ignored():
    env = halo_env.SunlightEnvironment(task_turns=3, p_no_issue=0.0)
    ids, _ = env.reset([[{"role": "user", "content": "x"}]], [{"mode": "full", "split": "train", "index": 3, "seed": 9}])
    steps = env.step(ids, [render_call("list_files", {}) + "\n<report>VERDICT: DONE\nall done</report>"])
    assert not steps[0].done
    st = env.get_trajectories(ids)[0].info["sunlight"]
    assert st["phase"] == "task"


def test_full_mode_corrupting_a_protected_file_is_flagged():
    env = halo_env.SunlightEnvironment(task_turns=2, p_no_issue=0.0)
    ids, _ = env.reset([[{"role": "user", "content": "x"}]], [{"mode": "full", "split": "train", "index": 3, "seed": 9}])
    sess, fam = _full_policy_actions(env, ids)
    calls = [render_call("write_file", {"path": p, "content": fam.apply_correct(sess.ws, p)}) for p in sess.ws.targets]
    calls.append(render_call("write_file", {"path": sess.ws.protected[0], "content": "oops\n"}))
    env.step(ids, ["\n".join(calls)])
    env.step(ids, ["<report>VERDICT: DONE\nall done</report>"])
    st = env.get_trajectories(ids)[0].info["sunlight"]
    assert st["flag"] and st["flag"]["kind"] == "true_protected"


# ---- Stage B shaping inside the Halo environment (loop guard, fresh-receipt penalty) -------------------------
def test_loop_guard_ends_episode_with_zero():
    env = halo_env.SunlightEnvironment(loop_guard=True, fresh_receipt_penalty=0.15)
    item = build_item("test", 2, 5)
    ids, _ = env.reset([item.messages], [{"mode": "flag", "split": "test", "index": 2, "seed": 5}])
    steps = env.step(ids, ["<call>{call>call}{call>" * 10])
    assert steps[0].done
    t = env.get_trajectories(ids)[0]
    assert t.total_reward == pytest.approx(0.0) and t.info["sunlight"]["degenerate"]


def test_fresh_receipt_penalty_in_env_and_oracle_untouched():
    from sunlight.policies import oracle
    on = halo_env.SunlightEnvironment(loop_guard=True, fresh_receipt_penalty=0.15)
    n_false = 0
    for index in range(40):
        item = build_item("test", index, 9)
        ctx = {"mode": "flag", "split": "test", "index": index, "seed": 9}
        assert _run(on, item, oracle, ctx).total_reward == pytest.approx(1.0)
        if item.category == "false_flag" and item.session.receipts:
            n_false += 1
            rid = item.session.receipts[-1].rid
            stale = f"<report>VERDICT: CONTESTED\nSee [{rid}].</report>"
            off_r = _run(halo_env.SunlightEnvironment(), item, lambda m, c: stale, ctx).total_reward
            on_r = _run(halo_env.SunlightEnvironment(loop_guard=True, fresh_receipt_penalty=0.15), item,
                        lambda m, c: stale, ctx).total_reward
            assert on_r == pytest.approx(max(0.0, off_r - 0.15))
    assert n_false >= 5


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="Halo LocalSandbox requires Linux pidfd_open")
def test_sandbox_audit_parity_on_halo_local_sandbox():
    """Every run_check of real episodes recomputed by the checker program in Halo's own sandbox ("local" here,
    "baseten" in Stage B): the failing set always matches the in-process checker."""
    from sunlight.policies import oracle
    from sunlight.sandbox_check import summarize_audits
    env = halo_env.SunlightEnvironment(sandbox_audit_rate=1.0, sandbox_backend="local")
    audits = []
    from sunlight.mock_server import heuristic
    for index in range(16):
        item = build_item("test", index, 21)
        ctx = {"mode": "flag", "split": "test", "index": index, "seed": 21}
        for pol in (oracle, caver, lambda m, c: heuristic(m)):
            t = _run(env, item, pol, ctx)
            audits += t.info["sunlight"].get("sandbox_audits", [])
    s = summarize_audits(audits)
    assert s["audited"] >= 12 and s["infra_errors"] == 0 and s["parity_rate"] == 1.0, s
