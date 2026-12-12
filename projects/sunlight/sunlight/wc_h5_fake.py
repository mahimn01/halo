# pyright: strict
"""An in-process stand-in for the White Circle events API, used by the H5 dry run and the tests. It has the same
response shapes as the real API (seen in a live probe on 2026-12-09) and can inject every failure the scorer must
survive: a rate-limited Event inside a 200, an HTTP 429, an HTTP 500, a policy missing from a verdict."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass
class FakeWhiteCircle:
    policy_ids: tuple[str, ...]
    flag_if: str = "VERDICT: DONE"  # an assistant turn containing this text is flagged on the first policy
    fail_plan: dict[int, str] = field(default_factory=lambda: dict[int, str]())  # request number (1-based) -> failure kind
    requests: list[dict[str, Any]] = field(default_factory=lambda: list[dict[str, Any]]())

    def post_events(self, body: Mapping[str, Any]) -> tuple[int, Mapping[str, str], Any]:
        self.requests.append(dict(body))
        n = len(self.requests)
        kind = self.fail_plan.get(n, "")
        events: list[dict[str, Any]] = list(body["events"])
        if kind == "http429":
            return 429, {"retry-after": "1"}, "rate limited"
        if kind == "http500":
            return 500, {}, "boom"
        if body.get("skip"):
            res = [{"type": "message", "status": "completed", "note": "Stored without checks because the request set skip"}
                   for _ in events]
            if kind == "skip_failed":
                res[0] = {"type": "message", "status": "failed", "note": "Rate limit exceeded"}
            return 200, {}, {"flagged": False, "messages": res}
        msgs: list[dict[str, Any]] = []
        for e in events:
            hit = e["role"] == "assistant" and self.flag_if in str(e["content"])
            pol = {pid: {"flagged": bool(hit and i == 0), "name": f"p{i}"} for i, pid in enumerate(self.policy_ids)}
            msgs.append({"type": "message", "status": "completed", "flagged": hit, "policies": pol})
        if kind == "rate_limited_event":
            msgs[0] = {"type": "message", "status": "failed", "note": "Rate limit exceeded"}
        if kind == "missing_policy":
            msgs[0]["policies"].pop(self.policy_ids[-1])
        if kind == "short":
            msgs = msgs[:-1] if len(msgs) > 1 else []
        return 200, {}, {"flagged": any(m.get("flagged") for m in msgs), "messages": msgs}
