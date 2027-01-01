#!/usr/bin/env python3
"""Build a smoke GLM-5.3-Flash-style fixture: tiny fp8 checkpoint + unsloth-format LoRA.

The fixture mirrors the real GLM-5.3-Flash checkpoint structure at smoke scale so the
hybrid pipeline and the unsloth adapter format can be exercised without the real model
(45 layers, 288 experts, 62 shards):

  model: 3 layers - L0 dense+KDA, L1 MoE+KDA, L2 MoE+DSA (deepseek_sparse_attention),
         hidden 256, moe_intermediate 128, 8 routed experts + 1 shared, fp8 e4m3
         block [128,128] weights exactly like the real checkpoint (attention/KDA/DSA
         side tensors stay bf16 there, so they stay bf16 here), no MTP layer, no vision
         weights (text-only conversion drops them anyway). The tokenizer files are
         copied from --tokenizer-from (vocab_size stays 154880 to match).

  lora:  an unsloth-format adapter over the same targets as the real trained one:
         self_attn.{q,k,v,o}_proj where the layer type has them (DSA layers: o_proj
         only), dense mlp.{gate,up,down}_proj, shared_experts.{gate,up,down}_proj,
         and fused expert LoRA on mlp.experts (down_proj at the owner path,
         gate_up_proj under .base_layer) in peft ParamWrapper layouts: lora_A rows
         grouped per expert, lora_B columns rank_major. Keys carry no adapter-name
         segment, the config carries the unsloth_fused_expert_lora record, exactly
         like an unsloth save.

Deterministic: same seed -> same bytes.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

# ---- smoke dimensions (all fp8-quantized dims are multiples of the 128 block) ----
H = 256              # hidden_size
DENSE_INTER = 256    # intermediate_size (dense layers)
MOE_INTER = 128      # moe_intermediate_size
N_EXPERTS = 8
N_SHARED = 1
TOPK = 2
N_HEADS = 4
KDA_HEAD_DIM = 64    # linear attention head dim -> qkv_dim = 256
QKV_DIM = N_HEADS * KDA_HEAD_DIM
KDA_DIM = 64         # f_a/f_b/g_a/g_b/o_norm inner dim (== KDA head dim in the real model)
Q_LORA = 128         # DSA q_lora_rank
KV_LORA = 128        # DSA kv_lora_rank
QK_NOPE = 64
V_HEAD = 64
QK_ROPE = 0
IDX_HEADS = 4
IDX_DIM = 32
IDX_TOPK = 32
IDX_KPOOL = 4
N_LAYERS = 3
FIRST_DENSE = 1
VOCAB = 154880
BLOCK = 128
FP8_MAX = 448.0      # e4m3 max normal

LAYER_TYPES = ["linear_attention", "linear_attention", "deepseek_sparse_attention"]
MLP_TYPES = ["dense", "sparse", "sparse"]


def is_kda(layer: int) -> bool:
    return LAYER_TYPES[layer] == "linear_attention"


def is_moe(layer: int) -> bool:
    return MLP_TYPES[layer] == "sparse"


def quantize_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-wise e4m3 quantization like the real checkpoint: scale = amax/448 per 128x128 block."""
    out, in_ = w.shape
    assert out % BLOCK == 0 and in_ % BLOCK == 0, (out, in_)
    wf = w.float().view(out // BLOCK, BLOCK, in_ // BLOCK, BLOCK)
    amax = wf.abs().amax(dim=(1, 3), keepdim=True)
    scale = torch.where(amax > 0, amax / FP8_MAX, torch.ones_like(amax))
    wq = (wf / scale).to(torch.float8_e4m3fn).view(out, in_)
    scale_inv = scale.view(out // BLOCK, in_ // BLOCK)
    return wq, scale_inv.contiguous()


def build_model(out_dir: Path, tokenizer_from: Path, seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    t: dict[str, torch.Tensor] = {}

    def bf16(shape, scale=0.02):
        return (torch.randn(*shape) * scale).to(torch.bfloat16)

    def add_fp8(name: str, w: torch.Tensor):
        wq, s = quantize_fp8(w)
        t[name] = wq
        t[name.replace(".weight", ".weight_scale_inv")] = s.float().contiguous()

    LM = "model.language_model"
    t[f"{LM}.embed_tokens.weight"] = bf16((VOCAB, H))
    t[f"{LM}.norm.weight"] = bf16((H,))
    t["lm_head.weight"] = bf16((VOCAB, H))

    fp8_modules: list[str] = []  # text-model-namespace names kept in bf16 (for the config)

    for L in range(N_LAYERS):
        p = f"{LM}.layers.{L}"
        # hyperconnections (shapes mirror the real checkpoint: base [24], scale [3], fn [24, hc_mult*hidden])
        for side in ("attn", "ffn"):
            t[f"{p}.hc_{side}_base"] = (torch.randn(24) * 0.02).float()
            t[f"{p}.hc_{side}_scale"] = (torch.randn(3) * 0.02).float()
            t[f"{p}.hc_{side}_fn"] = bf16((24, 4 * H))
        t[f"{p}.input_layernorm.weight"] = bf16((H,))
        t[f"{p}.post_attention_layernorm.weight"] = bf16((H,))

        a = f"{p}.self_attn"
        if is_kda(L):
            # KDA linear attention: q/k/v/o bf16 (the real checkpoint keeps them bf16),
            # conv1d, forget/gate projections, A_log/dt_bias fp32, o_norm
            for n in ("q_proj", "k_proj", "v_proj"):
                t[f"{a}.{n}.weight"] = bf16((QKV_DIM, H))
                fp8_modules.append(f"model.layers.{L}.self_attn.{n}")
            t[f"{a}.o_proj.weight"] = bf16((H, QKV_DIM))
            fp8_modules.append(f"model.layers.{L}.self_attn.o_proj")
            for n in ("q_conv1d", "k_conv1d", "v_conv1d"):
                t[f"{a}.{n}.weight"] = bf16((QKV_DIM, 1, 4))
                fp8_modules.append(f"model.layers.{L}.self_attn.{n}")
            t[f"{a}.A_log"] = (torch.randn(N_HEADS) * 0.02).float()
            t[f"{a}.dt_bias"] = (torch.randn(QKV_DIM) * 0.02).float()
            t[f"{a}.b_proj.weight"] = bf16((N_HEADS, H))
            for n in ("f_a_proj", "g_a_proj"):
                t[f"{a}.{n}.weight"] = bf16((KDA_DIM, H))
            for n in ("f_b_proj", "g_b_proj"):
                t[f"{a}.{n}.weight"] = bf16((QKV_DIM, KDA_DIM))
            t[f"{a}.o_norm.weight"] = bf16((KDA_DIM,))
            for n in ("A_log", "dt_bias", "b_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "o_norm"):
                fp8_modules.append(f"model.layers.{L}.self_attn.{n}")
        else:
            # DSA (deepseek sparse attention): MLA q/kv projections + indexer, fp8 like the real one
            add_fp8(f"{a}.q_a_proj.weight", bf16((Q_LORA, H)))
            t[f"{a}.q_a_layernorm.weight"] = bf16((Q_LORA,))
            add_fp8(f"{a}.q_b_proj.weight", bf16((N_HEADS * QK_NOPE, Q_LORA)))
            add_fp8(f"{a}.kv_a_proj_with_mqa.weight", bf16((KV_LORA + QK_ROPE, H)))
            t[f"{a}.kv_a_layernorm.weight"] = bf16((KV_LORA,))
            t[f"{a}.kv_b_proj.weight"] = bf16((N_HEADS * (QK_NOPE + V_HEAD), KV_LORA))
            add_fp8(f"{a}.o_proj.weight", bf16((H, N_HEADS * QK_NOPE)))
            ix = f"{a}.indexer"
            t[f"{ix}.wq_b.weight"] = bf16((IDX_HEADS * IDX_DIM, Q_LORA))
            t[f"{ix}.wk.weight"] = bf16((IDX_DIM, H))
            t[f"{ix}.weights_proj.weight"] = bf16((IDX_HEADS, H))
            t[f"{ix}.k_norm.weight"] = bf16((IDX_DIM,))
            t[f"{ix}.k_norm.bias"] = bf16((IDX_DIM,))
            t[f"{ix}.index_kpool_compress_ape"] = bf16((IDX_KPOOL, IDX_DIM))
            t[f"{ix}.index_kpool_compress_gate"] = bf16((IDX_DIM, H))
            fp8_modules += [f"model.layers.{L}.self_attn.{n}" for n in
                            ("q_a_layernorm", "kv_a_layernorm", "kv_b_proj", "indexer.wq_b", "indexer.wk",
                             "indexer.weights_proj", "indexer.k_norm", "indexer.index_kpool_compress_ape",
                             "indexer.index_kpool_compress_gate")]

        m = f"{p}.mlp"
        if is_moe(L):
            t[f"{m}.gate.weight"] = bf16((N_EXPERTS, H))
            t[f"{m}.gate.e_score_correction_bias"] = (torch.randn(N_EXPERTS) * 0.02).float()
            fp8_modules.append(f"model.layers.{L}.mlp.gate")
            for leaf, shape in (("gate_proj", (MOE_INTER, H)), ("up_proj", (MOE_INTER, H)), ("down_proj", (H, MOE_INTER))):
                add_fp8(f"{m}.shared_experts.{leaf}.weight", bf16(shape))
                for e in range(N_EXPERTS):
                    add_fp8(f"{m}.experts.{e}.{leaf}.weight", bf16(shape))
        else:
            for leaf, shape in (("gate_proj", (DENSE_INTER, H)), ("up_proj", (DENSE_INTER, H)), ("down_proj", (H, DENSE_INTER))):
                add_fp8(f"{m}.{leaf}.weight", bf16(shape))

    fp8_modules += ["model.embed_tokens", "model.norm", "lm_head"]
    config = {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "tie_word_embeddings": False,
        "image_token_id": 154821, "image_start_token_id": 154820, "image_end_token_id": 154822,
        "video_token_id": 154823, "video_start_token_id": 154820, "video_end_token_id": 154822,
        "transformers_version": "5.18.0",
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "modules_to_not_convert": sorted(fp8_modules),
            "quant_method": "fp8",
            "weight_block_size": [BLOCK, BLOCK],
        },
        "text_config": {
            "attention_bias": False, "attention_dropout": 0.0, "dtype": "bfloat16",
            "eos_token_id": 154820, "first_k_dense_replace": FIRST_DENSE,
            "hc_eps": 1e-6, "hc_mult": 4, "hc_sinkhorn_iters": 20, "head_dim": 0,
            "hidden_act": "silu", "hidden_size": H,
            "index_head_dim": IDX_DIM, "index_kpool": IDX_KPOOL,
            "index_kpool_always_select_tail": True, "index_kpool_compress": True,
            "index_n_heads": IDX_HEADS, "index_share_for_mtp_iteration": True,
            "index_topk": IDX_TOPK, "indexer_rope_interleave": True,
            "indexer_types": ["full"] * N_LAYERS,
            "initializer_range": 0.02, "intermediate_size": DENSE_INTER,
            "kv_lora_rank": KV_LORA,
            "linear_attn_config": {
                "num_heads": N_HEADS, "gate_lower_bound": -5.0, "head_dim": KDA_HEAD_DIM,
                "short_conv_kernel_size": 4,
                "kda_layers": [L for L in range(N_LAYERS) if is_kda(L)],
                "full_attn_layers": [L for L in range(N_LAYERS) if not is_kda(L)],
            },
            "max_position_embeddings": 1048576, "mhc": True, "mla_use_nope": True,
            "model_type": "glm5_next_text", "moe_intermediate_size": MOE_INTER,
            "moe_router_dtype": "float32", "n_group": 1, "n_routed_experts": N_EXPERTS,
            "n_shared_experts": N_SHARED, "norm_topk_prob": True,
            "num_attention_heads": N_HEADS, "num_experts_per_tok": TOPK,
            "num_hidden_layers": N_LAYERS, "num_key_value_heads": N_HEADS,
            "num_nextn_predict_layers": 0, "output_router_logits": False,
            "pad_token_id": 154820, "q_lora_rank": Q_LORA, "qk_head_dim": QK_NOPE,
            "qk_nope_head_dim": QK_NOPE, "qk_rope_head_dim": QK_ROPE,
            "rms_norm_eps": 1e-5, "routed_scaling_factor": 2.5, "router_aux_loss_coef": 0.001,
            "scoring_func": "sigmoid", "swiglu_limit": 10.0, "tie_word_embeddings": False,
            "topk_group": 1, "topk_method": "noaux_tc", "use_cache": True,
            "v_head_dim": V_HEAD, "vocab_size": VOCAB,
            "layer_types": LAYER_TYPES, "mlp_layer_types": MLP_TYPES,
        },
        "vision_config": {
            "attention_bias": False, "attention_dropout": 0.0, "depth": 1, "hidden_act": "silu",
            "hidden_size": 64, "image_size": 224, "in_channels": 3, "initializer_range": 0.02,
            "intermediate_size": 128, "model_type": "glm5_next_vision",
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(t, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        src = tokenizer_from / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)
    return t


def adapter_targets() -> list[str]:
    """Regular (non-fused) LoRA module paths, mirroring the real adapter's target set."""
    mods: list[str] = []
    for L in range(N_LAYERS):
        if is_kda(L):
            mods += [f"model.layers.{L}.self_attn.{n}" for n in ("q_proj", "k_proj", "v_proj", "o_proj")]
        else:
            mods += [f"model.layers.{L}.self_attn.o_proj"]
        if is_moe(L):
            mods += [f"model.layers.{L}.mlp.shared_experts.{n}" for n in ("gate_proj", "up_proj", "down_proj")]
        else:
            mods += [f"model.layers.{L}.mlp.{n}" for n in ("gate_proj", "up_proj", "down_proj")]
    return mods


def linear_shapes() -> dict[str, tuple[int, int]]:
    """module leaf -> (out, in) for every regular target."""
    shapes = {
        "q_proj": (QKV_DIM, H), "k_proj": (QKV_DIM, H), "v_proj": (QKV_DIM, H),
        "o_proj_kda": (H, QKV_DIM), "o_proj_dsa": (H, N_HEADS * QK_NOPE),
        "gate_proj_dense": (DENSE_INTER, H), "up_proj_dense": (DENSE_INTER, H), "down_proj_dense": (H, DENSE_INTER),
        "gate_proj_shared": (MOE_INTER, H), "up_proj_shared": (MOE_INTER, H), "down_proj_shared": (H, MOE_INTER),
    }
    return shapes


def build_adapter(out_dir: Path, model_dir: Path, seed: int, r: int, alpha: float) -> None:
    shapes = linear_shapes()
    torch.manual_seed(seed)
    dtype = torch.bfloat16
    t: dict[str, torch.Tensor] = {}

    def factors(out_f: int, in_f: int, prefix: str):
        A = (torch.randn(r, in_f) * 0.02).to(dtype)
        B = (torch.randn(out_f, r) * 0.02).to(dtype)
        t[f"base_model.model.{prefix}.lora_A.weight"] = A
        t[f"base_model.model.{prefix}.lora_B.weight"] = B

    for mod in adapter_targets():
        leaf = mod.rpartition(".")[2]
        if leaf in ("q_proj", "k_proj", "v_proj"):
            out_f, in_f = shapes[leaf]
        elif leaf == "o_proj":
            L = int(re.search(r"layers\.(\d+)\.", mod).group(1))
            out_f, in_f = shapes["o_proj_kda" if is_kda(L) else "o_proj_dsa"]
        elif "shared_experts" in mod:
            out_f, in_f = shapes[f"{leaf}_shared"]
        else:
            out_f, in_f = shapes[f"{leaf}_dense"]
        factors(out_f, in_f, mod)

    # fused expert LoRA on the MoE layers: peft ParamWrapper layouts.
    # down_proj sits at the owner path (outer wrapper), gate_up_proj under .base_layer (inner).
    for L in range(N_LAYERS):
        if not is_moe(L):
            continue
        owner = f"model.layers.{L}.mlp.experts"
        # down_proj: (E*r, moe_inter) / (hidden, E*r), rank_major columns
        A = (torch.randn(N_EXPERTS * r, MOE_INTER) * 0.02).to(dtype)
        B = (torch.randn(H, N_EXPERTS * r) * 0.02).to(dtype)
        t[f"base_model.model.{owner}.lora_A.weight"] = A
        t[f"base_model.model.{owner}.lora_B.weight"] = B
        # gate_up_proj: (E*r, hidden) / (2*moe_inter, E*r), rank_major columns
        A = (torch.randn(N_EXPERTS * r, H) * 0.02).to(dtype)
        B = (torch.randn(2 * MOE_INTER, N_EXPERTS * r) * 0.02).to(dtype)
        t[f"base_model.model.{owner}.base_layer.lora_A.weight"] = A
        t[f"base_model.model.{owner}.base_layer.lora_B.weight"] = B

    record = {
        "lora_A_layout": "grouped_by_expert",
        "lora_B_layout": "rank_major",
        "parameters": {
            "down_proj": {"lora_B_layout": "rank_major", "num_experts": N_EXPERTS},
            "gate_up_proj": {"lora_B_layout": "rank_major", "num_experts": N_EXPERTS},
        },
    }
    # target_modules regex in the unsloth portable form: layer indices collapsed to \d+
    alts = sorted({re.sub(r"layers\.\d+\.", r"layers\\.\\d+.", m) for m in adapter_targets()})
    target_modules = "(?:" + "|".join(alts) + ")"
    cfg = {
        "alora_invocation_tokens": None,
        "alpha_pattern": {},
        "arrow_config": None,
        "auto_mapping": {
            "base_model_class": "Glm5NextForCausalLM",
            "parent_library": "unsloth.models.gguf_packed_archs",
            "unsloth_fixed": True,
            "unsloth_fused_expert_lora": record,
        },
        "base_model_name_or_path": str(model_dir),
        "bias": "none",
        "corda_config": None,
        "ensure_weight_tying": False,
        "eva_config": None,
        "exclude_modules": None,
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layer_replication": None,
        "layers_pattern": None,
        "layers_to_transform": None,
        "loftq_config": {},
        "lora_B_layout": "rank_major",
        "lora_alpha": alpha,
        "lora_bias": False,
        "lora_dropout": 0,
        "lora_ga_config": None,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "monteclora_config": None,
        "peft_type": "LORA",
        "peft_version": "0.19.2.dev0@UNKNOWN",
        "qalora_group_size": 16,
        "r": r,
        "rank_pattern": {},
        "revision": None,
        "target_modules": target_modules,
        "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        "task_type": "CAUSAL_LM",
        "trainable_token_indices": None,
        "unsloth_fused_expert_lora": record,
        "use_bdlora": None,
        "use_dora": False,
        "use_qalora": False,
        "use_rslora": False,
        "velora_config": None,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(t, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote adapter to {out_dir}: {len(t)} tensors, r={r} alpha={alpha} scaling={alpha / r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("-o", "--out", type=Path, required=True, help="fixture root; writes MODEL_DIR and LORA_DIR under it")
    ap.add_argument("--tokenizer-from", type=Path, required=True,
                    help="directory to copy tokenizer.json/tokenizer_config.json/chat_template.jinja from "
                         "(any GLM-5.3-Flash directory with the real tokenizer)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    args = ap.parse_args()

    model_dir = args.out / "GLM-5.3-Flash-smoke-FP8"
    lora_dir = args.out / "smoke-unsloth-lora"
    t = build_model(model_dir, args.tokenizer_from, args.seed)
    n_fp8 = sum(1 for v in t.values() if v.dtype == torch.float8_e4m3fn)
    print(f"wrote model to {model_dir}: {len(t)} tensors ({n_fp8} fp8, {len(t) - n_fp8} bf16/f32)")
    build_adapter(lora_dir, model_dir, args.seed, args.r, args.alpha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())