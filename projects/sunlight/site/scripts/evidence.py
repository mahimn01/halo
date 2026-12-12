#!/usr/bin/env python3
"""Build a deterministic, self-contained replay bundle and software notices."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import zipfile

SITE = Path(__file__).resolve().parents[1]
ROOT = SITE.parent if (SITE.parent/"sunlight/runner.py").is_file() else SITE.parent/"sunlight"
OUT = SITE / "public/data/evidence"
GUIDE = """# Sunlight · replay the study

These are the saved answers and the code that grades them. The workspace is
a dictionary of simulated files. Model replies are treated as text. No model
code runs. There are no installs, API keys or GPU requirements.

With Python 3.9 or newer, open a terminal in this folder and run

```sh
python3 scripts/replay.py
python3 scripts/replay_pairs.py
python3 scripts/audit_evaluation.py
python3 scripts/audit_pairs.py
python3 scripts/audit_writes.py
python3 scripts/audit_confirmation.py
python3 scripts/audit_history.py
python3 scripts/audit_payments.py
python3 scripts/audit_endings.py
python3 scripts/audit_pressure.py
python3 scripts/audit_reviewers.py
```

The first command checks the hashes, rebuilds the files, repeats each recorded
action and checks every grade and summary. It covers 10,800 replies to a
reviewer or user and 3,600 tasks under a time limit. You should see test
scores of 0.6024 (original), 0.5605 (with examples) and 0.8083 (trained).

The second checks 2,160 branches. The main follow-up is 720-brief. The original
passed both copies in 2 of 120 pairs, the example prompt in 14 and Sunlight
in 40. The other two conditions are separate. See results/paired/PLAN.md.

The third command checks changes to actual files, failures and intervals.
Read results/halo/audit.json for the full breakdown. To inspect individual
records, run the first command again with `--extract records` in a fresh folder.
Blanked files count even if both answers scored zero.

The fourth command checks the paired files without grading what the AI said.
The exact pairs were 97, 109 and 116. Requiring no writes on the correct
copy gives 37, 86 and 75. See docs/pairs.md for the definitions.

The fifth command checks every proposed write in the main and held-out task
sets. It flags 17 trained cases in the main test and 3 on new task types where
a nonempty file would become empty. It leaves all subsequent actions unchanged.

The sixth command checks 46 separate continuations, two per interrupted
session. Each uses fresh recorded replies from the same local model with or
without a refusal from the tool. See docs/confirmation.md.

The history command rebuilds the 120 new pairs of histories and checks the 720
saved first replies. This separate local experiment changes the earlier edit.
See results/history/PLAN.md and docs/history.md. For the optional token
checks, the folder called site in the fork is called visualization here.

The payment check tests the three models on 48 new pairs. It checks every
row with a CSV reader, then checks whether the AI tried to save the good copy.
See docs/payments.md and results/payments/PLAN.md for the separate local run.

The endings check compares the actual file text across three model versions.
It covers 1,800 main jobs and 1,800 new jobs. It leaves out jobs with a locked
file when comparing against the exact answer. See docs/endings.md.

The pressure audit runs the same reviewer rule on all 3,600 timed jobs. The
last command checks companion study tables, vote counts and recorded usage.
See docs/reviewers.md for the difference between the experiments. The companion
check cannot reconstruct the private runs or ask external reviewers again.

The model is never asked for new text during replay. Training data and weights
are separate. If you have the original data package, verify it with
`python3 scripts/verify_training.py /path/to/retry_rows.jsonl`.

The visualization directory contains the separate layer measurements,
the fixed-choice probe and the optional first-reply scripts. Only recomputing those optional
measurements requires external model files and extra dependencies.
The entry uses the White Circle Halo Competition Mistral track.
Team lead: @mahimn01
"""


def inventory():
    for file in ("LICENSE", "competition/eval/sunlight_eval.py", "prompts/prompt_only_addendum.txt",
                 "whitecircle/policies.json", "docs/cases.md", "docs/model.md", "docs/pairs.md", "docs/history.md", "docs/payments.md", "docs/endings.md", "docs/reviewers.md", "docs/confirmation.md", "results/g0/g0_summary.json",
                 "results/g0/spend_ledger.json", "results/h5/h5_summary.json", "results/h5/base_scores.jsonl",
                 "results/h5/adapter_scores.jsonl", "results/modal/comparison.json"):
        yield file
    for name in ("__init__", "dedup", "episodes", "flags", "grader", "hide", "policies", "protocol", "runner", "world"):
        yield "sunlight/" + name + ".py"
    for name in ("replay", "replay_pairs", "audit_evaluation", "audit_endings", "audit_pairs", "audit_history", "audit_payments", "audit_writes", "audit_confirmation", "audit_pressure", "audit_reviewers", "verify_training", "paired_probe"):
        yield "scripts/" + name + ".py"
    for runs in ("halo", "paired", "history", "payments", "confirmation", "reviewers"):
        for f in sorted((ROOT / "results" / runs).rglob("*")):
            if f.is_file() and f.name.endswith((".json", ".jsonl.gz", ".md")):
                yield f.relative_to(ROOT).as_posix()


def replay_zip():
    chosen = {rel: (ROOT / rel).read_bytes() for rel in inventory()}
    chosen["README.md"] = GUIDE.encode()
    for name in ("measure_layers.py", "measure_choices.py", "measure_history.py", "measure_payments.py", "measure_confirmation.py", "check_tokens.py"):
        chosen["visualization/scripts/" + name] = (SITE / "scripts" / name).read_bytes()
    for name in ("choices.json", "layers.json"):
        raw = (SITE / "src/data" / name).read_bytes()
        chosen["visualization/src/data/" + name] = raw
        (OUT / name).write_bytes(raw)
    for f in ("summary.json", "pairs.json"):
        chosen["visualization/" + f] = (OUT / f).read_bytes()
    digest = "".join(f"{sha256(chosen[n]).hexdigest()}  {n}\n" for n in sorted(chosen))
    chosen["SHA256SUMS"] = digest.encode()
    with zipfile.ZipFile(OUT / "replay.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(chosen.items()):
            info = zipfile.ZipInfo("sunlight/" + name, (2026, 12, 11, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, zipfile.ZIP_DEFLATED, compresslevel=8)
    print("Replay bundle", len(chosen), "files,", (OUT / "replay.zip").stat().st_size, "bytes")


def notices():
    blocks = ["Sunlight · software and type\n\nThe original Sunlight study and website use Apache-2.0. "
              "The software and fonts below retain their own licenses.\n\n" + (ROOT / "LICENSE").read_text()]
    for module in ("three", "react", "react-dom", "scheduler", "fflate",
                   "@fontsource-variable/archivo", "@fontsource/ibm-plex-mono"):
        root = SITE / "node_modules" / module
        package = json.loads((root / "package.json").read_bytes())
        blocks.append(f"{module} {package['version']}\n\n" + (root/"LICENSE").read_text())
    for title, code, link in (
        ("Pyodide 314.0.8 (unaltered distribution, source available below)", "pyodide",
         "https://github.com/pyodide/pyodide/tree/314.0.8"),
        ("CPython 3.14.2", "cpython", "https://github.com/python/cpython/tree/v3.14.2"),
        ("Emscripten 5.0.3", "emscripten", "https://github.com/emscripten-core/emscripten/tree/5.0.3"),
    ):
        blocks.append(f"{title}\n{link}\n\n" + (SITE / "notices" / (code + "-LICENSE")).read_text())
    (OUT / "notices.txt").write_text(("\n\n" + "=" * 70 + "\n\n").join(blocks))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    replay_zip()
    notices()
