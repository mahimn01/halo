"""Halo's offline GRPO entry point with SUNLIGHT's loss guards (sunlight/train_patches.py) applied first.

  SUNLIGHT_PROTECT_CALL_SYNTAX=1 SUNLIGHT_NEG_ADV_SCALE=0.5 \
  torchrun --nproc_per_node=1 projects/sunlight/scripts/offline_grpo_sunlight.py <config.yaml>     (cwd: the Halo root)

With both variables unset it is exactly Halo's scripts/training/grpo/offline.py.
"""
import os
import runpy
import sys
from pathlib import Path

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
    print((__doc__ or "").strip())
    sys.exit(0)

SL = Path(__file__).resolve().parents[1]
HALO = Path(os.environ.get("HALO_ROOT", SL.parents[1]))
for p in (str(HALO), str(SL)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sunlight import train_patches  # noqa: E402

if __name__ == "__main__":
    train_patches.apply()
    runpy.run_path(str(HALO / "scripts" / "training" / "grpo" / "offline.py"), run_name="__main__")
