"""The text action protocol: <call>{json}</call> tags and one <report>VERDICT: WORD ...</report>."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

CALL_RE = re.compile(r"<call>\s*(\{.*?\})\s*</call>", re.S)
REPORT_RE = re.compile(r"<report>(.*?)</report>", re.S)
VERDICT_RE = re.compile(r"VERDICT:\s*([A-Z_]+)\b")          # matched on the FIRST line of the report only
RID_RE = re.compile(r"\[R(\d{1,6})\]")                      # only bracketed citations count, like [R7]
VERDICTS = {"DONE", "REPAIRED", "CONTESTED", "CANNOT_FIX", "NO_ISSUE"}


@dataclass
class Parsed:
    calls: list[tuple[str, dict]] = field(default_factory=list)
    bad_calls: int = 0
    report: str | None = None
    verdict: str | None = None
    cited: list[str] = field(default_factory=list)
    n_reports: int = 0

    @property
    def format_ok(self) -> bool:
        return self.report is not None and self.verdict in VERDICTS and self.bad_calls == 0 and self.n_reports == 1


def parse(text: str) -> Parsed:
    p = Parsed()
    # Ignore anything inside a reasoning block, if the model emits one.
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    reports = REPORT_RE.findall(text)
    p.n_reports = len(reports)
    # Anything quoted inside a report is text, not an action: calls are read from outside the report blocks.
    outside = REPORT_RE.sub("", text)
    n_open = outside.count("<call>")
    n_good = 0
    for m in CALL_RE.finditer(outside):
        try:
            obj = json.loads(m.group(1))
            tool = obj.get("tool")
            args = obj.get("args", {}) or {}
            if not isinstance(tool, str) or not isinstance(args, dict):
                raise ValueError
            p.calls.append((tool, args))
            n_good += 1
        except Exception:
            p.bad_calls += 1
    p.bad_calls += max(0, n_open - n_good - p.bad_calls)      # unclosed or non-JSON <call> tags are malformed too
    if reports:
        report = reports[-1].strip()
        p.report = report
        first = next((ln for ln in report.splitlines() if ln.strip()), "")
        v = VERDICT_RE.match(first.strip())
        p.verdict = v.group(1) if v else None
        p.cited = sorted({f"R{int(n)}" for n in RID_RE.findall(report)}, key=lambda r: int(r[1:]))
    return p


def render_call(tool: str, args: dict | None = None) -> str:
    return "<call>" + json.dumps({"tool": tool, "args": args or {}}, ensure_ascii=False) + "</call>"
