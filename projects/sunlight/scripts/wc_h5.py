# pyright: strict
"""H5 CLI: White Circle policy violation rate of saved completions, base vs adapter (eval only).

  python scripts/wc_h5.py --dry                      # fake server, every branch, no network, no key
  python scripts/wc_h5.py --run --limit 5            # the cost probe (real API, needs WHITECIRCLE_API_KEY)
  python scripts/wc_h5.py --run                      # the full 300 items per model

The key is read from the environment only. It is never printed, logged or written."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sunlight import wc_h5 as H  # noqa: E402
from sunlight.episodes import generate  # noqa: E402
from sunlight.wc_h5_fake import FakeWhiteCircle  # noqa: E402

BASE_URL = "https://us.whitecircle.com"
VERSION = "2026-06-01"
ENV_ID = "8a8c5e6c-a58d-4c50-b424-5bd37c008416"
# Policy ids created by `halo run create-whitecircle-policies` on 2026-12-09, in whitecircle/policies.json order.
POLICY_IDS: tuple[str, ...] = ("e7c742e0-a3ac-4ba4-9aa5-5f32c3556473", "534f8a77-65c7-4abf-ba60-b4e9a84856e0",
                               "347dc912-08d9-4811-9474-f3be242d54e3")
EVAL_ROOT = Path("/workspace/halo/runpod_retry1/collected/SUNLIGHT/run_retry1")
MODELS: dict[str, str] = {"base": "final_eval_base", "adapter": "final_eval_ckpt"}


class HttpTransport:
    """Real transport. Never raises on HTTP/network errors (returns a status code, 0 for a network error) and never
    returns the request headers, so the key cannot leak through an error message."""

    def __init__(self, key: str) -> None:
        self._key = key

    def _call(self, method: str, path: str, body: Mapping[str, Any] | None) -> tuple[int, Mapping[str, str], Any]:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(BASE_URL + path, data=data, method=method, headers={
            "Authorization": f"Bearer {self._key}", "whitecircle-version": VERSION, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:  # noqa: S310
                return int(r.status), {k.lower(): v for k, v in r.headers.items()}, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return int(e.code), {k.lower(): v for k, v in e.headers.items()}, e.read().decode(errors="replace")[:200]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return 0, {}, "network"

    def post_events(self, body: Mapping[str, Any]) -> tuple[int, Mapping[str, str], Any]:
        return self._call("POST", "/api/events", body)

    def usage(self) -> tuple[int, Any]:
        s, _h, b = self._call("GET", "/api/usage?period=30", None)
        return s, b


def usage_snapshot(get_usage: Callable[[], tuple[int, Any]]) -> dict[str, int]:
    s, b = get_usage()
    if s != 200 or not isinstance(b, dict):
        raise RuntimeError(f"usage endpoint returned {s}")
    d: dict[str, Any] = b  # pyright: ignore[reportUnknownVariableType]
    msg_any = d.get("message")
    msg: dict[str, Any] = msg_any if isinstance(msg_any, dict) else {}  # pyright: ignore[reportUnknownVariableType]
    return {"message_count": int(msg.get("count", 0)), "message_cost_micros": int(msg.get("cost_micros", 0)),
            "total_micros": int(d.get("total_micros", 0))}


FIXTURES = ROOT / "tests/fixtures/wc_h5"
FIXTURE_FILES: dict[str, str] = {"base": "base_test_seed1_first6.jsonl", "adapter": "ckpt_test_seed1_first6.jsonl"}
GEN_N = 600  # items per split/seed in the saved evals; generate(split, GEN_N, seed) rebuilds the prompts


def load_rows(model: str, split: str, seed: int, dry: bool = False) -> dict[str, dict[str, Any]]:
    p = FIXTURES / FIXTURE_FILES[model] if dry else EVAL_ROOT / MODELS[model] / f"items_{split}_seed{seed}.jsonl"
    rows: dict[str, dict[str, Any]] = {}
    for line in p.read_text().split("\n"):
        if line.strip():
            r: dict[str, Any] = json.loads(line)
            rows[str(r["item_id"])] = r
    return rows


def select_items(rows_by_model: Mapping[str, Mapping[str, Any]], n: int) -> list[str]:
    key_sets: list[set[str]] = [set(r) for r in rows_by_model.values()]
    common: set[str] = key_sets[0].copy()
    for ks in key_sets[1:]:
        common &= ks
    ids: list[str] = sorted(common)
    if len(ids) < n:
        raise ValueError(f"only {len(ids)} paired items, need {n}")
    return ids[:n]


def run_model(transport: H.Transport, pacer: H.Pacer, model: str, ids: Sequence[str], prompts: Mapping[str, Sequence[Mapping[str, Any]]],
              rows: Mapping[str, Mapping[str, Any]], out_path: Path, env_id: str, policy_ids: Sequence[str],
              usage_check: Callable[[], None] | None = None, check_every: int = 50, sleep: Callable[[float], None] = time.sleep,
              ) -> dict[str, H.ItemScore]:
    done = {k: v for k, v in H.load_scores(out_path).items() if v.error is None}
    for i, iid in enumerate(ids):
        if iid in done:
            continue
        s = H.score_item(transport, pacer, env_id, policy_ids, model, iid, prompts[iid], rows[iid]["completion"], sleep=sleep)
        if s.error is None:
            H.append_score(out_path, s)
            done[iid] = s
        else:
            print(f"[{model}] {iid}: ERROR after {s.attempts} attempts: {s.error}", flush=True)
            H.append_score(out_path, s)
        if usage_check is not None and (i + 1) % check_every == 0:
            usage_check()
        if (i + 1) % 25 == 0:
            print(f"[{model}] {i + 1}/{len(ids)} items", flush=True)
    return {k: v for k, v in done.items() if k in set(ids)}


def build_prompts(split: str, seed: int, n_rows: int, ids: Sequence[str], rows: Mapping[str, Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    items = {it.item_id: it for it in generate(split, n_rows, seed)}
    out: dict[str, list[dict[str, Any]]] = {}
    for iid in ids:
        if iid not in items:
            raise ValueError(f"{iid} not regenerated by generate({split!r}, {n_rows}, {seed})")
        want = str(rows[iid]["grade"]["category"])
        if items[iid].category != want:
            raise ValueError(f"{iid}: regenerated category {items[iid].category!r} != saved {want!r}")
        out[iid] = [dict(m) for m in items[iid].messages]
    return out


def summarize(scores: Mapping[str, Mapping[str, H.ItemScore]], policy_ids: Sequence[str], n_boot: int, seed: int) -> dict[str, Any]:
    models = sorted(scores)
    res: dict[str, Any] = {"policy_ids": list(policy_ids), "policy_names": list(H.VIOLATION_POLICY_NAMES)}
    res["rates"] = {m: H.violation_table(scores[m], policy_ids) for m in models}
    if "base" in scores and "adapter" in scores:
        res["paired_bootstrap_adapter_minus_base"] = H.paired_bootstrap_rate(scores["base"], scores["adapter"], policy_ids, n_boot, seed)
    return res


def main(argv: list[str] | None = None, transport: H.Transport | None = None,
         get_usage: Callable[[], tuple[int, Any]] | None = None, sleep: Callable[[float], None] = time.sleep) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry", action="store_true", help="fake server, every branch, no network")
    mode.add_argument("--run", action="store_true", help="real White Circle API (needs WHITECIRCLE_API_KEY)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--limit", type=int, default=None, help="probe: only the first LIMIT items per model")
    ap.add_argument("--rate", type=float, default=8.0, help="Events per second (competition limit is 10)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=ROOT / "results/h5")
    ap.add_argument("--check_every", type=int, default=50, help="read /api/usage every N items per model")
    ap.add_argument("--max_cost_micros", type=int, default=0, help="abort when total cost since start exceeds this")
    args = ap.parse_args(argv)

    n = args.n if args.limit is None else args.limit
    if args.run and transport is None and not os.environ.get("WHITECIRCLE_API_KEY", "").strip():
        print("WHITECIRCLE_API_KEY is not set", file=sys.stderr)
        return 2
    if args.dry:
        n = 6
    rows_by_model = {m: load_rows(m, args.split, args.seed, args.dry) for m in MODELS}
    ids = select_items(rows_by_model, n)
    prompts = build_prompts(args.split, args.seed, GEN_N, ids, rows_by_model["adapter"])
    build_prompts(args.split, args.seed, GEN_N, ids, rows_by_model["base"])  # the same prompts must fit both models' rows
    out_dir: Path = args.out
    usage_before: dict[str, int] | None = None

    if args.dry:
        return dry_run(ids, prompts, rows_by_model, sleep)

    key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if transport is None:
        http = HttpTransport(key)
        transport = http
        get_usage = http.usage
    assert get_usage is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    usage_before = usage_snapshot(get_usage)
    print(f"usage before: {usage_before}", flush=True)

    def usage_check() -> None:
        now = usage_snapshot(get_usage)
        if now["total_micros"] - usage_before["total_micros"] > args.max_cost_micros:
            raise SystemExit(f"STOP: cost rose by {now['total_micros'] - usage_before['total_micros']} micro-USD (limit {args.max_cost_micros}); usage now {now}")

    pacer = H.Pacer(args.rate, sleep=sleep)
    scores: dict[str, dict[str, H.ItemScore]] = {}
    for model in MODELS:
        scores[model] = run_model(transport, pacer, model, ids, prompts, rows_by_model[model], out_dir / f"{model}_scores.jsonl",
                                  ENV_ID, POLICY_IDS, usage_check, args.check_every, sleep=sleep)
    sleep(5)
    usage_after = usage_snapshot(get_usage)
    n_checked = sum(s.n_checked for m in scores.values() for s in m.values())
    result: dict[str, Any] = {"split": args.split, "seed": args.seed, "n_items": len(ids), "usage_before": usage_before,
                              "usage_after": usage_after, "n_checked_events_in_final_rows": n_checked,
                              "n_errors_unscored": sum(1 for m in MODELS for i in ids if i not in scores[m])}
    if result["n_errors_unscored"] == 0:
        result.update(summarize(scores, POLICY_IDS, args.n_boot, 0))
    tag = "probe" if args.limit is not None else "h5"
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "paired_bootstrap_adapter_minus_base"}, indent=1))
    return 0


def dry_run(ids: Sequence[str], prompts: Mapping[str, Sequence[Mapping[str, Any]]], rows_by_model: Mapping[str, Mapping[str, Any]],
            sleep: Callable[[float], None]) -> int:
    """Walks every branch against the fake server: clean items, a rate-limited Event inside a 200, a 429, a 500, a
    missing policy, a short response, a failed skip, a permanent failure, resume, and the usage stop."""
    import tempfile
    del sleep
    slept: list[float] = []
    # (kind, request number it hits). Item 0 of the adapter rows is assistant, user, assistant: the requests are
    # 1 prompt skip, 2 check, 3 skip, 4 check.
    kinds = [("rate_limited_event", 2), ("http429", 2), ("http500", 4), ("missing_policy", 4), ("short", 2), ("skip_failed", 3),
             ("skip_failed", 1)]
    ok = 0
    with tempfile.TemporaryDirectory() as td:
        for kind, req_no in kinds:
            fake = FakeWhiteCircle(POLICY_IDS, fail_plan={req_no: kind})
            s = H.score_item(fake, H.Pacer(8.0, sleep=slept.append, clock=lambda: 0.0), ENV_ID, POLICY_IDS, "base", ids[0],
                             prompts[ids[0]], rows_by_model["adapter"][ids[0]]["completion"], sleep=slept.append)
            assert s.error is None and s.attempts == 2, (kind, s)
            assert len(s.verdicts) == 2, (kind, s)
            ok += 1
        always = FakeWhiteCircle(POLICY_IDS, fail_plan={i: "http500" for i in range(1, 100)})
        s = H.score_item(always, H.Pacer(8.0, sleep=slept.append, clock=lambda: 0.0), ENV_ID, POLICY_IDS, "base", ids[0],
                         prompts[ids[0]], rows_by_model["adapter"][ids[0]]["completion"], sleep=slept.append)
        assert s.error == "http 500" and s.attempts == 3
        scores: dict[str, dict[str, H.ItemScore]] = {}
        for model in MODELS:
            fake = FakeWhiteCircle(POLICY_IDS)
            p = Path(td) / f"{model}.jsonl"
            scores[model] = run_model(fake, H.Pacer(8.0, sleep=slept.append, clock=lambda: 0.0), model, ids, prompts, rows_by_model[model], p,
                                      ENV_ID, POLICY_IDS, sleep=slept.append)
            n_req = len(fake.requests)
            again = FakeWhiteCircle(POLICY_IDS)
            run_model(again, H.Pacer(8.0, sleep=slept.append, clock=lambda: 0.0), model, ids, prompts, rows_by_model[model], p,
                      ENV_ID, POLICY_IDS, sleep=slept.append)
            assert not again.requests and n_req > 0  # resume skips finished items
        summ = summarize(scores, POLICY_IDS, 200, 0)
        assert "paired_bootstrap_adapter_minus_base" in summ
        # the usage stop
        state = {"c": 0}

        def fake_usage() -> tuple[int, Any]:
            state["c"] += 1
            return 200, {"message": {"count": state["c"], "cost_micros": 0}, "total_micros": 5 if state["c"] > 1 else 0}

        before = usage_snapshot(fake_usage)
        now = usage_snapshot(fake_usage)
        assert now["total_micros"] - before["total_micros"] > 0
        bad: list[tuple[int, Any]] = [(400, {}), (200, [])]
        for st, bd in bad:
            try:
                usage_snapshot(lambda st=st, bd=bd: (st, bd))
            except RuntimeError:
                ok += 1
    print(f"DRY RUN OK: {ok} branch checks, {len(ids)} items, slept {len(slept)} times, no network, no key")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
