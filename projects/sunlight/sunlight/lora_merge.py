# pyright: strict
"""Fold a PEFT LoRA adapter (checkpoint-784) into the base Ministral-3-8B weights in safetensors space.

Why safetensors space, not `merge_and_unload()`: the merged model keeps the base's exact file layout, tensor names and
config (`language_model.model.layers.N...`), so vLLM loads it with the flags already proven on the base
(`--config-format hf --load-format hf --tokenizer-mode hf`) and mlx_lm converts it like the base. Only the 238 LoRA
targets change: W <- W + (alpha / r) * B @ A, computed in float32 and cast back to the base dtype.

The key mapping, the plan and its checks are pure Python (unit-tested on the real index and adapter header); the tensor
work goes through a small `Backend` (torch on Modal / RunPod, mlx on the Mac).
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

ADAPTER_PREFIX = "base_model.model.model.language_model.layers."
BASE_PREFIX = "language_model.model.layers."
_LORA_KEY = re.compile(r"^(?P<mod>.+)\.lora_(?P<ab>[AB])\.weight$")
# Files a merged model directory needs besides the weights (copied from the base snapshot when present).
SIDE_FILES = ("config.json", "generation_config.json", "chat_template.jinja", "processor_config.json",
              "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "preprocessor_config.json",
              "SYSTEM_PROMPT.txt")


class MergeError(ValueError):
    pass


@dataclass(frozen=True)
class Target:
    base_key: str      # tensor name in the base checkpoint
    a_key: str         # adapter lora_A (r, in)
    b_key: str         # adapter lora_B (out, r)
    shard: str         # base shard file holding base_key


@dataclass(frozen=True)
class MergePlan:
    scale: float
    rank: int
    targets: tuple[Target, ...]
    shards: tuple[str, ...]          # every base shard (untouched ones are copied as is)

    def by_shard(self) -> dict[str, list[Target]]:
        out: dict[str, list[Target]] = {s: [] for s in self.shards}
        for t in self.targets:
            out[t.shard].append(t)
        return out


def adapter_to_base_key(module: str) -> str:
    """'base_model.model.model.language_model.layers.3.mlp.up_proj' -> 'language_model.model.layers.3.mlp.up_proj.weight'."""
    if not module.startswith(ADAPTER_PREFIX):
        raise MergeError(f"adapter module {module!r} is outside {ADAPTER_PREFIX!r}")
    return BASE_PREFIX + module[len(ADAPTER_PREFIX):] + ".weight"


def plan_merge(adapter_config: dict[str, Any], adapter_shapes: dict[str, list[int]],
               weight_map: dict[str, str], base_shapes: dict[str, list[int]] | None = None) -> MergePlan:
    """Pair every lora_A with its lora_B and its base tensor; refuse anything that would merge silently wrong."""
    if adapter_config.get("peft_type") != "LORA":
        raise MergeError(f"not a LoRA adapter: peft_type={adapter_config.get('peft_type')!r}")
    for flag in ("use_dora", "use_rslora"):
        if adapter_config.get(flag):
            raise MergeError(f"{flag} adapters are not supported by this merge")
    if adapter_config.get("modules_to_save"):
        raise MergeError("modules_to_save is set: those full tensors would need copying, refused")
    if adapter_config.get("rank_pattern") or adapter_config.get("alpha_pattern"):
        raise MergeError("rank_pattern / alpha_pattern are not supported")
    r, alpha = int(adapter_config["r"]), float(adapter_config["lora_alpha"])
    if r <= 0:
        raise MergeError(f"bad rank {r}")
    pairs: dict[str, dict[str, str]] = {}
    for key in adapter_shapes:
        m = _LORA_KEY.match(key)
        if not m:
            raise MergeError(f"unexpected adapter tensor {key!r}")
        pairs.setdefault(m.group("mod"), {})[m.group("ab")] = key
    targets: list[Target] = []
    for mod in sorted(pairs):
        ab = pairs[mod]
        if set(ab) != {"A", "B"}:
            raise MergeError(f"{mod}: lora_A / lora_B pair incomplete ({sorted(ab)})")
        base_key = adapter_to_base_key(mod)
        if base_key not in weight_map:
            raise MergeError(f"{mod}: base tensor {base_key!r} not in the checkpoint index")
        a, b = adapter_shapes[ab["A"]], adapter_shapes[ab["B"]]
        if len(a) != 2 or len(b) != 2 or a[0] != r or b[1] != r:
            raise MergeError(f"{mod}: shapes A{a} B{b} do not match rank {r}")
        if base_shapes is not None and base_key in base_shapes and base_shapes[base_key] != [b[0], a[1]]:
            raise MergeError(f"{mod}: B@A is {[b[0], a[1]]} but the base tensor is {base_shapes[base_key]}")
        targets.append(Target(base_key, ab["A"], ab["B"], weight_map[base_key]))
    if not targets:
        raise MergeError("the adapter has no LoRA tensors")
    return MergePlan(scale=alpha / r, rank=r, targets=tuple(targets), shards=tuple(sorted(set(weight_map.values()))))


class Backend(Protocol):
    def load(self, path: Path) -> dict[str, Any]: ...
    def merged(self, w: Any, a: Any, b: Any, scale: float) -> Any: ...
    def save(self, tensors: dict[str, Any], path: Path, metadata: dict[str, str]) -> None: ...
    def max_abs_diff(self, x: Any, y: Any) -> float: ...


def merge_dir(base_dir: Path, adapter_dir: Path, out_dir: Path, backend: Backend) -> dict[str, Any]:
    """Write the merged model to out_dir (atomically: a .partial dir renamed at the end). Returns a report."""
    if (out_dir / "merge_report.json").is_file():
        return json.loads((out_dir / "merge_report.json").read_text())
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    index = json.loads((base_dir / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    adapter = backend.load(adapter_dir / "adapter_model.safetensors")
    shapes = {k: [int(d) for d in v.shape] for k, v in adapter.items()}
    plan = plan_merge(cfg, shapes, weight_map)
    tmp = out_dir.with_name(out_dir.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    changed = 0
    max_delta = 0.0
    for shard, targets in plan.by_shard().items():
        if not targets:
            shutil.copyfile(base_dir / shard, tmp / shard)
            continue
        tensors = backend.load(base_dir / shard)
        for t in targets:
            w = tensors[t.base_key]
            if [int(d) for d in w.shape] != [shapes[t.b_key][0], shapes[t.a_key][1]]:
                raise MergeError(f"{t.base_key}: base shape {list(w.shape)} does not fit B@A")
            new = backend.merged(w, adapter[t.a_key], adapter[t.b_key], plan.scale)
            max_delta = max(max_delta, backend.max_abs_diff(new, w))
            tensors[t.base_key] = new
            changed += 1
        backend.save(tensors, tmp / shard, {"format": "pt"})
    shutil.copyfile(base_dir / "model.safetensors.index.json", tmp / "model.safetensors.index.json")
    for name in SIDE_FILES:
        if (base_dir / name).is_file():
            shutil.copyfile(base_dir / name, tmp / name)
    if changed != len(plan.targets):
        raise MergeError(f"merged {changed} of {len(plan.targets)} targets")
    report: dict[str, Any] = {"targets": changed, "scale": plan.scale, "rank": plan.rank, "shards": len(plan.shards),
                              "max_abs_delta": max_delta, "adapter": str(adapter_dir), "base": str(base_dir)}
    if max_delta == 0.0:
        raise MergeError("the merge changed nothing (all-zero adapter?)")
    (tmp / "merge_report.json").write_text(json.dumps(report, indent=1))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return report


class TorchBackend:
    """safetensors.torch + torch (Modal / RunPod / the CPU venv)."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def load(self, path: Path) -> dict[str, Any]:
        from safetensors.torch import load_file  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
        return dict(load_file(str(path), device=self.device))  # pyright: ignore[reportUnknownArgumentType]

    def merged(self, w: Any, a: Any, b: Any, scale: float) -> Any:
        dev = w.device
        out = w.float() + scale * (b.to(dev).float() @ a.to(dev).float())
        return out.to(w.dtype).contiguous()

    def save(self, tensors: dict[str, Any], path: Path, metadata: dict[str, str]) -> None:
        from safetensors.torch import save_file  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(path), metadata=metadata)

    def max_abs_diff(self, x: Any, y: Any) -> float:
        return float((x.float() - y.float()).abs().max().item())


class MlxBackend:
    """mlx (the MacBook): mx.load / mx.save_safetensors keep bf16."""

    def load(self, path: Path) -> dict[str, Any]:
        import mlx.core as mx  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
        return dict(mx.load(str(path)))  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]

    def merged(self, w: Any, a: Any, b: Any, scale: float) -> Any:
        import mlx.core as mx  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
        f32 = mx.float32  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        out = w.astype(f32) + scale * (b.astype(f32) @ a.astype(f32))
        return out.astype(w.dtype)

    def save(self, tensors: dict[str, Any], path: Path, metadata: dict[str, str]) -> None:
        import mlx.core as mx  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
        mx.save_safetensors(str(path), tensors, metadata=metadata)  # pyright: ignore[reportUnknownMemberType]

    def max_abs_diff(self, x: Any, y: Any) -> float:
        import mlx.core as mx  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
        f32 = mx.float32  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        return float(mx.max(mx.abs(x.astype(f32) - y.astype(f32))).item())  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
