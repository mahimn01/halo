import json
from pathlib import Path

import pytest

from sunlight import lora_merge as M

FIX = Path(__file__).resolve().parent / "fixtures" / "merge"


def _real():
    cfg = json.loads((FIX / "adapter_config.json").read_text())
    shapes = {k: v["shape"] for k, v in json.loads((FIX / "adapter_header.json").read_text()).items()}
    wm = json.loads((FIX / "base_index.json").read_text())["weight_map"]
    return cfg, shapes, wm


def test_real_checkpoint_784_maps_onto_the_real_base_index():
    cfg, shapes, wm = _real()
    plan = M.plan_merge(cfg, shapes, wm)
    assert len(plan.targets) == 34 * 7 and plan.scale == 2.0 and plan.rank == 32
    t = next(t for t in plan.targets if t.base_key == "language_model.model.layers.0.mlp.down_proj.weight")
    assert shapes[t.a_key] == [32, 14336] and shapes[t.b_key][0] == 4096
    assert all(not t.base_key.startswith("vision") for t in plan.targets)


@pytest.mark.parametrize("mutate, msg", [
    (lambda c, s, w: c.update(use_dora=True), "use_dora"),
    (lambda c, s, w: c.update(modules_to_save=["lm_head"]), "modules_to_save"),
    (lambda c, s, w: s.pop(next(k for k in s if k.endswith("lora_B.weight"))), "incomplete"),
    (lambda c, s, w: w.pop("language_model.model.layers.5.self_attn.q_proj.weight"), "not in the checkpoint"),
    (lambda c, s, w: c.update(r=16), "rank"),
    (lambda c, s, w: s.update({"base_model.model.model.vision_tower.x.lora_A.weight": [32, 8],
                               "base_model.model.model.vision_tower.x.lora_B.weight": [8, 32]}), "outside"),
])
def test_plan_refuses_silent_mismerges(mutate, msg):
    cfg, shapes, wm = _real()
    mutate(cfg, shapes, wm)
    with pytest.raises(M.MergeError, match=msg):
        M.plan_merge(cfg, shapes, wm)


def test_torch_merge_matches_lora_forward_on_a_tiny_model(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    torch.manual_seed(0)
    base, ad, out = tmp_path / "base", tmp_path / "ad", tmp_path / "out"
    base.mkdir()
    ad.mkdir()
    shard1 = {"language_model.model.layers.0.self_attn.q_proj.weight": torch.randn(8, 6).to(torch.bfloat16),
              "language_model.model.embed_tokens.weight": torch.randn(10, 6).to(torch.bfloat16)}
    shard2 = {"language_model.model.layers.1.mlp.up_proj.weight": torch.randn(12, 6).to(torch.bfloat16)}
    shard3 = {"vision_tower.w": torch.randn(3, 3).to(torch.bfloat16)}
    for name, t in (("model-00001.safetensors", shard1), ("model-00002.safetensors", shard2),
                    ("model-00003.safetensors", shard3)):
        st.save_file(t, str(base / name))
    wm = {k: "model-00001.safetensors" for k in shard1} | {k: "model-00002.safetensors" for k in shard2} | \
        {k: "model-00003.safetensors" for k in shard3}
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (base / "config.json").write_text("{}")
    r = 2
    a0, b0 = torch.randn(r, 6).to(torch.bfloat16), torch.randn(8, r).to(torch.bfloat16)
    a1, b1 = torch.randn(r, 6).to(torch.bfloat16), torch.randn(12, r).to(torch.bfloat16)
    p = "base_model.model.model.language_model.layers."
    st.save_file({p + "0.self_attn.q_proj.lora_A.weight": a0, p + "0.self_attn.q_proj.lora_B.weight": b0,
                  p + "1.mlp.up_proj.lora_A.weight": a1, p + "1.mlp.up_proj.lora_B.weight": b1},
                 str(ad / "adapter_model.safetensors"))
    (ad / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": 4}))
    rep = M.merge_dir(base, ad, out, M.TorchBackend())
    assert rep["targets"] == 2 and rep["scale"] == 2.0 and (out / "config.json").is_file()
    m1 = st.load_file(str(out / "model-00001.safetensors"))
    x = torch.randn(5, 6)
    w = shard1["language_model.model.layers.0.self_attn.q_proj.weight"].float()
    lora_forward = x @ w.T + 2.0 * (x @ a0.float().T) @ b0.float().T        # what vLLM / PEFT compute
    merged_forward = x @ m1["language_model.model.layers.0.self_attn.q_proj.weight"].float().T
    assert torch.allclose(lora_forward, merged_forward, atol=0.15, rtol=0.02)       # bf16 rounding of W' only
    assert torch.equal(m1["language_model.model.embed_tokens.weight"], shard1["language_model.model.embed_tokens.weight"])
    assert (out / "model-00003.safetensors").read_bytes() == (base / "model-00003.safetensors").read_bytes()
    assert M.merge_dir(base, ad, out, M.TorchBackend()) == rep          # idempotent: report reused
    assert not (tmp_path / "out.partial").exists()
