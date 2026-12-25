"""Experimental 10B from-scratch pretraining with Transformers Trainer + FSDP.

Launch under torchrun on a multi-GPU Linux host. Model weights are created from
LlamaConfig; this script does not load a pretrained model checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed,
)

from training.count_parameters import count_parameters


class TokenBlockDataset(Dataset):
    """Fixed-length non-overlapping blocks backed by a uint32 memory-mapped file."""

    def __init__(self, path: Path, sequence_length: int, max_samples: int | None = None):
        if sequence_length <= 1:
            raise ValueError("sequence_length must be greater than one")
        if not path.is_file() or path.stat().st_size % 4:
            raise ValueError(f"missing or invalid uint32 token stream: {path}")
        self.tokens = np.memmap(path, dtype=np.uint32, mode="r")
        self.sequence_length = sequence_length
        blocks = (len(self.tokens) - 1) // sequence_length
        self.length = min(blocks, max_samples) if max_samples is not None else blocks
        if self.length <= 0:
            raise ValueError(f"not enough tokens for one block in {path}")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= self.length:
            raise IndexError(index)
        start = index * self.sequence_length
        values = np.asarray(
            self.tokens[start : start + self.sequence_length], dtype=np.int64
        ).copy()
        input_ids = torch.from_numpy(values)
        return {"input_ids": input_ids, "labels": input_ids.clone()}


def load_architecture(path: Path) -> tuple[dict[str, Any], dict[str, Any], int]:
    config = json.loads(path.read_text(encoding="utf-8"))
    return (
        config["architecture"],
        config["parameter_estimate"],
        int(config["training"]["target_tokens"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/configs/jagx-10b-proposal.json"))
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/jagx-10b-checkpoints"))
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=0, help="0 derives steps from token budget")
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument("--max-eval-samples", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--minimum-gpus", type=int, default=4)
    parser.add_argument("--hub-model-repo", default=os.environ.get("JAGX_MODEL_REPO"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPUs are required for JagX 10B training.")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < args.minimum_gpus:
        raise RuntimeError(f"WORLD_SIZE={world_size}; use at least {args.minimum_gpus} GPUs.")
    architecture, parameter_limits, target_tokens = load_architecture(args.config)
    sequence_length = int(architecture["max_position_embeddings"])
    if args.per_device_batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("Batch size and gradient accumulation must be positive.")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    if len(tokenizer) != int(architecture["vocab_size"]):
        raise RuntimeError("Tokenizer vocabulary does not match the model architecture.")
    architecture.update({
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": False,
    })

    set_seed(42)
    model_config = LlamaConfig(**architecture)
    # Critical: create new parameters from config; never call from_pretrained().
    model = LlamaForCausalLM(model_config)
    actual_parameters = sum(parameter.numel() for parameter in model.parameters())
    estimated_parameters = count_parameters({"architecture": architecture})["total_parameters"]
    if actual_parameters != estimated_parameters:
        raise RuntimeError(
            f"Parameter count mismatch: instantiated={actual_parameters}, counted={estimated_parameters}"
        )
    if not (
        int(parameter_limits["expected_min"])
        <= actual_parameters
        <= int(parameter_limits["expected_max"])
    ):
        raise RuntimeError("Instantiated model is outside the approved 10B target interval.")

    train_dataset = TokenBlockDataset(args.data_dir / "train.bin", sequence_length)
    eval_dataset = TokenBlockDataset(
        args.data_dir / "validation.bin", sequence_length, args.max_eval_samples
    )
    tokens_per_update = (
        sequence_length * args.per_device_batch_size
        * args.gradient_accumulation_steps * world_size
    )
    derived_steps = math.ceil(target_tokens / tokens_per_update)
    max_steps = args.max_steps or derived_steps
    args.output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        max_steps=max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(max_steps * 0.02)),
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        tf32=True,
        fsdp="full_shard auto_wrap",
        fsdp_config={
            "transformer_layer_cls_to_wrap": "LlamaDecoderLayer",
            "use_orig_params": True,
        },
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        logging_steps=10,
        logging_first_step=True,
        report_to=[],
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        seed=42,
        data_seed=42,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    evaluation = trainer.evaluate()
    final_dir = args.output_dir / "final"
    trainer.save_model(str(final_dir))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(final_dir)
        report = {
            "model": "JagX-10B-Base",
            "training_method": "random initialization via LlamaForCausalLM(config)",
            "pretrained_model_weights_loaded": False,
            "parameter_count": actual_parameters,
            "world_size": world_size,
            "sequence_length": sequence_length,
            "tokens_per_update": tokens_per_update,
            "target_training_tokens": target_tokens,
            "derived_max_steps": derived_steps,
            "actual_max_steps": max_steps,
            "train_metrics": train_result.metrics,
            "evaluation": evaluation,
            "release_status": "requires_independent_evaluation_and_human_review",
        }
        (final_dir / "training_report.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        if args.hub_model_repo:
            hub_token = os.environ.get("HF_TOKEN")
            if not hub_token:
                raise RuntimeError("HF_TOKEN must be provided as a secret to upload model artifacts.")
            from huggingface_hub import HfApi
            HfApi(token=hub_token).upload_folder(
                repo_id=args.hub_model_repo,
                repo_type="model",
                folder_path=str(final_dir),
                commit_message="Upload JagX 10B from-scratch training checkpoint",
            )
        print(json.dumps(report, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
