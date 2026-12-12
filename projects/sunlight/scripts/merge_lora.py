# pyright: strict
"""usage: merge_lora.py BASE_DIR ADAPTER_DIR OUT_DIR [--backend torch|mlx] [--device cpu|cuda]

Folds a PEFT LoRA into the base safetensors (sunlight/lora_merge.py). Idempotent: an OUT_DIR with merge_report.json is
reused."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sunlight.lora_merge import Backend, MlxBackend, TorchBackend, merge_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base_dir")
    ap.add_argument("adapter_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--backend", choices=("torch", "mlx"), default="torch")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    backend: Backend = TorchBackend(a.device) if a.backend == "torch" else MlxBackend()
    report = merge_dir(Path(a.base_dir), Path(a.adapter_dir), Path(a.out_dir), backend)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
