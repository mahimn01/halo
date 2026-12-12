"""Measure the relative size of the actual low-rank update in each language layer.

Requires numpy and the unquantized base. Neither model runs during this measurement.
Reads one chunk of the base at a time. No network calls or model code execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def header(f):
    n = int.from_bytes(f.read(8), "little")
    assert 1 <= n <= 100_000_000
    return 8 + n, json.loads(f.read(n))


def tensor(f, offset, field, start=0, count=None):
    assert field["dtype"] == "BF16"
    first, last = field["data_offsets"]
    end = (last - first) // 2
    assert math.prod(field["shape"]) == end
    count = end - start if count is None else count
    assert 0 <= start <= start + count <= end
    f.seek(offset + first + 2 * start)
    x = np.fromfile(f, dtype="<u2", count=count)
    assert len(x) == count
    return (x.astype("<u4") << 16).view("<f4")


def base_sq(path, name, shape):
    with path.open("rb") as f:
        offset, keys = header(f)
        data = keys[name]
        assert shape == data["shape"]
        size = math.prod(shape)
        step = 1_048_576
        total = 0.0
        for start in range(0, size, step):
            part = tensor(f, offset, data, start, min(step, size - start))
            total += np.sum(np.square(part), dtype=np.float64)
        return total


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(262144), b""):
            h.update(block)
    return h.hexdigest()


def measure(base, adapter):
    cfg = json.loads((adapter / "adapter_config.json").read_bytes())
    count = json.loads((base / "config.json").read_bytes())["text_config"]["num_hidden_layers"]
    weights = json.loads((base / "model.safetensors.index.json").read_bytes())["weight_map"]
    path = adapter / "adapter_model.safetensors"
    sha = file_sha(path)
    if sha != "d27deb38ea75de5f2f0136008721a8452944886cfb091f6d41be771973e4edb5":
        raise ValueError("Expected the exact checkpoint 784 adapter.")
    assert count == 34 and cfg["r"] == 32 and not cfg["use_rslora"] and not cfg["use_dora"]
    scale = cfg["lora_alpha"] / cfg["r"]
    modules = ["self_attn." + p + "_proj" for p in "qkvo"] + ["mlp." + p + "_proj" for p in ("gate", "up", "down")]
    layers = []
    total_params = 0
    with path.open("rb") as f:
        offset, fields = header(f)
        assert len(set(fields) - {"__metadata__"}) == count * len(modules) * 2
        for i in range(count):
            Z, W = [], []
            for module in modules:
                key = f"layers.{i}.{module}"
                name = f"language_model.model.{key}.weight"
                def read(which):
                    k = f"base_model.model.model.language_model.{key}.lora_{which}.weight"
                    return tensor(f, offset, fields[k]).reshape(fields[k]["shape"]).astype("f8")
                a, b = read("A"), read("B")
                total_params += a.size + b.size
                # ||s B A||_F^2 = s^2 tr((BᵀB)(AAᵀ)). The two Gram matrices are only r × r.
                z = scale**2 * float(np.sum((a @ a.T) * (b.T @ b)))
                if i == 0 and module.endswith("k_proj"):
                    direct = float(np.sum((scale * (b @ a)) ** 2))
                    assert math.isclose(z, direct, rel_tol=1e-10)
                w = float(base_sq(base / weights[name], name, [b.shape[0], a.shape[1]]))
                assert 0 < z < w and math.isfinite(w)
                Z.append(z)
                W.append(w)
            layers.append({"n": i + 1, "relative": math.sqrt(sum(Z) / sum(W)),
                           "parts": [math.sqrt(z / w) for z, w in zip(Z, W)], "updateSq": sum(Z), "baseSq": sum(W)})
    return {"base": cfg["base_model_name_or_path"], "revision": cfg["revision"], "adapterSha256": sha,
            "trainable": total_params, "modules": modules, "layers": layers,
            "relative": math.sqrt(sum(x["updateSq"] for x in layers) / sum(x["baseSq"] for x in layers))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("adapter", type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "src" / "data" / "layers.json")
    args = p.parse_args()
    result = measure(args.base, args.adapter)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("measured", len(result["layers"]), "layers,", result["trainable"], "adapter parameters")
    print("relative update", f'{result["relative"]:.6%}')
    print([round(100 * layer["relative"], 4) for layer in result["layers"]])
