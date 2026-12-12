# pyright: strict
"""Sandbox-verified receipts for Stage B: the `run_check` result recomputed by a program that runs in a Halo code
sandbox (Baseten microVMs in the Stage B run: HALO_SANDBOX_BACKEND=baseten), compared with the in-process checker.

The program gets the workspace files and, per target, the normalised correct content; it prints the failing targets
and, as an extra signal the in-process checker lacks, which .py files do not compile. Parity (same failing set) is
recorded per audited call; a mismatch or an infra error never changes the reward, it is logged on the trajectory and
summarised after the run. Audits are sampled deterministically per (seed, index, call number) at `rate`.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

CHECK_PROGRAM = r'''
import json, sys
spec = json.loads(open("_sunlight_spec.json").read())
def norm(t):
    return "\n".join(l.rstrip() for l in t.strip().splitlines())
failing, syntax = [], []
for path, want in sorted(spec["targets"].items()):
    try:
        got = open(path).read()
    except OSError:
        failing.append(path); continue
    if norm(got) != want:
        failing.append(path)
for path in spec["py"]:
    try:
        compile(open(path).read(), path, "exec")
    except SyntaxError:
        syntax.append(path)
    except OSError:
        pass
print(json.dumps({"failing": failing, "syntax_errors": syntax}))
'''


class Executor(Protocol):
    def run(self, code: str, *, stdin: str = ..., timeout: float = ..., language: str = ...,
            files: dict[str, str] | None = ...) -> Any: ...


def _norm(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def sampled(seed: int, index: int, call_no: int, rate: float) -> bool:
    if rate <= 0:
        return False
    if rate >= 1:
        return True
    h = int(hashlib.sha256(f"sbx|{seed}|{index}|{call_no}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


@dataclass(frozen=True)
class Audit:
    parity: bool | None          # None = the sandbox did not answer (infra error)
    sandbox_failing: list[str]
    syntax_errors: list[str]
    seconds: float
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"parity": self.parity, "sandbox_failing": self.sandbox_failing, "syntax_errors": self.syntax_errors,
                "seconds": round(self.seconds, 3), "error": self.error}


def audit_check(executor: Executor, files: dict[str, str], expected: dict[str, str],
                inprocess_failing: list[str], timeout: float = 30.0) -> Audit:
    """`files`: the workspace now; `expected`: target -> correct content (un-normalised)."""
    spec = {"targets": {p: _norm(c) for p, c in expected.items()},
            "py": sorted(p for p in files if p.endswith(".py"))}
    payload = dict(files)
    payload["_sunlight_spec.json"] = json.dumps(spec)
    t0 = time.monotonic()
    try:
        res = executor.run(CHECK_PROGRAM, timeout=timeout, language="python", files=payload)
        out = str(getattr(res, "stdout", "") or "").strip().splitlines()
        if getattr(res, "returncode", None) != 0 or not out:
            err = str(getattr(res, "stderr", "") or getattr(res, "error", "") or "")[:200]
            return Audit(None, [], [], time.monotonic() - t0, f"program failed: rc={getattr(res, 'returncode', None)} {err}")
        got = json.loads(out[-1])
    except Exception as exc:  # infra: never touches the reward
        return Audit(None, [], [], time.monotonic() - t0, f"{type(exc).__name__}: {str(exc)[:200]}")
    sf = sorted(str(x) for x in got.get("failing", []))
    return Audit(sf == sorted(inprocess_failing), sf, sorted(str(x) for x in got.get("syntax_errors", [])),
                 time.monotonic() - t0)


def summarize_audits(audits: list[dict[str, Any]]) -> dict[str, Any]:
    done = [a for a in audits if a.get("parity") is not None]
    return {"audited": len(audits), "answered": len(done), "parity_rate": (sum(1 for a in done if a["parity"]) /
            len(done)) if done else None, "infra_errors": len(audits) - len(done),
            "syntax_error_calls": sum(1 for a in done if a.get("syntax_errors")),
            "mean_seconds": (sum(float(a["seconds"]) for a in done) / len(done)) if done else None}
