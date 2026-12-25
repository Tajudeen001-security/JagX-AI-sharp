"""Count parameters in the proposed bias-free Llama-style JagX decoder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def count_parameters(config: dict[str, Any]) -> dict[str, int]:
    architecture = config["architecture"]
    vocab = int(architecture["vocab_size"])
    hidden = int(architecture["hidden_size"])
    intermediate = int(architecture["intermediate_size"])
    layers = int(architecture["num_hidden_layers"])
    heads = int(architecture["num_attention_heads"])
    kv_heads = int(architecture["num_key_value_heads"])
    tied = bool(architecture.get("tie_word_embeddings", False))
    if hidden % heads:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    if heads % kv_heads:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    head_dim = hidden // heads

    token_embeddings = vocab * hidden
    q_projection = hidden * hidden
    k_projection = hidden * kv_heads * head_dim
    v_projection = hidden * kv_heads * head_dim
    output_projection = hidden * hidden
    attention_per_layer = q_projection + k_projection + v_projection + output_projection
    mlp_per_layer = 3 * hidden * intermediate
    rms_norms_per_layer = 2 * hidden
    transformer_layers = layers * (
        attention_per_layer + mlp_per_layer + rms_norms_per_layer
    )
    final_norm = hidden
    lm_head = 0 if tied else vocab * hidden
    total = token_embeddings + transformer_layers + final_norm + lm_head

    return {
        "token_embeddings": token_embeddings,
        "attention_parameters_per_layer": attention_per_layer,
        "mlp_parameters_per_layer": mlp_per_layer,
        "transformer_layers_total": transformer_layers,
        "final_norm": final_norm,
        "lm_head": lm_head,
        "total_parameters": total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("training/configs/jagx-10b-proposal.json"),
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = count_parameters(config)
    estimate = config.get("parameter_estimate", {})
    result["within_target_range"] = (
        int(estimate.get("expected_min", 0))
        <= result["total_parameters"]
        <= int(estimate.get("expected_max", 0))
    )
    print(json.dumps(result, indent=2))
    return 0 if result["within_target_range"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
