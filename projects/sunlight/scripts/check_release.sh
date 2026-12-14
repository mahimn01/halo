#!/usr/bin/env bash
# Recompute all public results from the archived answers. No inference or network.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
python3 scripts/replay.py
python3 scripts/replay_pairs.py
python3 scripts/audit_evaluation.py
python3 scripts/audit_endings.py
python3 scripts/audit_pairs.py
python3 scripts/audit_repair_reports.py
python3 scripts/audit_writes.py
python3 scripts/audit_confirmation.py
python3 scripts/audit_pressure.py
python3 scripts/audit_reviewers.py
if [ -n "${SUNLIGHT_DATA:-}" ]; then
    python3 scripts/audit_history.py --training "$SUNLIGHT_DATA"
    python3 scripts/audit_payments.py --training "$SUNLIGHT_DATA"
    python3 scripts/verify_training.py "$SUNLIGHT_DATA"
else
    python3 scripts/audit_history.py
    python3 scripts/audit_payments.py
fi
