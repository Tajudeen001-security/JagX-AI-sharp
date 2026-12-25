"""Estimate idealized dense-transformer training compute and accelerator cost."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from training.count_parameters import count_parameters


def estimate(
    parameters: int,
    training_tokens: int,
    gpu_count: int,
    peak_tflops: float,
    sustained_efficiency: float,
    hourly_cost_usd: float,
) -> dict[str, Any]:
    if min(parameters, training_tokens, gpu_count, peak_tflops, hourly_cost_usd) <= 0:
        raise ValueError("parameters, tokens, GPU count, throughput and hourly cost must be positive")
    if not 0 < sustained_efficiency <= 1:
        raise ValueError("sustained_efficiency must be in (0, 1]")

    # Rough dense-transformer forward+backward estimate; architecture-specific overhead excluded.
    total_flops = 6 * parameters * training_tokens
    sustained_flops_per_second = gpu_count * peak_tflops * 1e12 * sustained_efficiency
    hours = total_flops / sustained_flops_per_second / 3600
    return {
        "parameters": parameters,
        "training_tokens": training_tokens,
        "tokens_per_parameter": training_tokens / parameters,
        "training_flops_estimate": total_flops,
        "gpu_count": gpu_count,
        "peak_tflops_per_gpu": peak_tflops,
        "sustained_efficiency_assumption": sustained_efficiency,
        "sustained_cluster_tflops_assumption": gpu_count * peak_tflops * sustained_efficiency,
        "estimated_gpu_hours": hours,
        "estimated_wall_clock_days": hours / 24,
        "hourly_cluster_price_usd": hourly_cost_usd,
        "estimated_compute_cost_usd": hours * hourly_cost_usd,
        "limitations": [
            "compute-only estimate using approximately 6*N*D dense-transformer FLOPs",
            "assumes the stated sustained efficiency across the whole run",
            "excludes storage, data, evaluation, post-training, network overhead, restarts and engineering",
            "real distributed scaling and achieved throughput must be measured before budgeting",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/configs/jagx-10b-proposal.json"))
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--peak-tflops", type=float, required=True)
    parser.add_argument("--efficiency", type=float, default=0.35)
    parser.add_argument("--hourly-cost-usd", type=float, required=True)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    parameters = count_parameters(config)["total_parameters"]
    token_count = int(config["training"]["target_tokens"])
    print(json.dumps(estimate(
        parameters, token_count, args.gpus, args.peak_tflops,
        args.efficiency, args.hourly_cost_usd
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
