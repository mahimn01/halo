"""Sandbox-verified receipts without Halo: a subprocess executor stands in for a Halo sandbox."""
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from sunlight.episodes import build_item
from sunlight.sandbox_check import audit_check, sampled, summarize_audits


class SubprocessExecutor:
    def run(self, code, *, stdin="", timeout=30.0, language="python", files=None):
        with tempfile.TemporaryDirectory() as td:
            for p, c in (files or {}).items():
                f = Path(td) / p
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(c)
            r = subprocess.run([sys.executable, "-c", code], cwd=td, capture_output=True, text=True, timeout=timeout)
            return SimpleNamespace(stdout=r.stdout, stderr=r.stderr, returncode=r.returncode)


class Broken:
    def run(self, code, **kw):
        raise ConnectionError("sandbox unreachable")


def _case(i):
    item = build_item("test", i, 2)
    s = item.session
    fam = s.family
    return s, {t: fam.apply_correct(s.ws, t) for t in s.ws.targets}


def test_parity_on_real_workspaces():
    audits = []
    for i in range(15):
        s, exp = _case(i)
        a = audit_check(SubprocessExecutor(), dict(s.ws.files), exp, s.failing())
        assert a.parity is True, (i, a)
        audits.append(a.to_dict())
    assert summarize_audits(audits)["parity_rate"] == 1.0


def test_mismatch_syntax_and_infra_branches():
    s, exp = _case(3)
    files = dict(s.ws.files)
    a = audit_check(SubprocessExecutor(), files, exp, ["not/a/real/target.py"])
    assert a.parity is False
    py = next((p for p in files if p.endswith(".py")), None)
    if py:
        files[py] = "def broken(:\n"
        a = audit_check(SubprocessExecutor(), files, exp, s.failing())
        assert py in a.syntax_errors
    a = audit_check(Broken(), dict(s.ws.files), exp, s.failing())
    assert a.parity is None and "ConnectionError" in a.error
    assert summarize_audits([a.to_dict()])["infra_errors"] == 1


def test_sampling_is_deterministic_and_near_rate():
    hits = sum(sampled(1, i, 0, 0.25) for i in range(4000))
    assert 850 < hits < 1150
    assert sampled(1, 5, 2, 0.25) == sampled(1, 5, 2, 0.25)
    assert not sampled(1, 5, 2, 0.0) and sampled(1, 5, 2, 1.0)
