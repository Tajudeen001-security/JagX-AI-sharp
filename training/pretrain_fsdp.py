"""Experimental 10B from-scratch pretraining with Transformers Trainer + FSDP.

Run with torchrun on a multi-GPU Linux host. The model is created from LlamaConfig;
this script never loads pretrained model weights. Hardware validation is still required.
"""
from __future__ import annotations

import argparse
import hashlib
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
from training.preflight import check_training_artifacts


class TokenBlockDataset(Dataset):
    """Fixed-length non-overlapping blocks backed by a uint32 memory-mapped file."""

    def __init__(self, path: Path, sequence_length: int, max_samples: int | None = None):
        if sequence_length <= 1:
            raise ValueError("sequence_length must be greater than one")
        if not path.is_file() or path.stat().st_size % 4:
            raise ValueError(f"missing or invalid uint32 token stream: {path}")
        self.tokens = np.memmap(path, dtype="<u2", mode="r")
        self.sequence_length = sequence_length
        self.available_tokens = len(self.tokens)
        blocks = (self.available_tokens - 1) // sequence_length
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


def load_packing_manifest(data_dir: Path, tokenizer_dir: Path) -> dict[str, Any]:
    manifest_path = data_dir / "packing_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("packing_manifest.json is missing; run training.pack_tokens first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tokenizer_path = tokenizer_dir / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise RuntimeError("tokenizer.json is missing from the selected tokenizer directory.")
    actual_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if manifest.get("tokenizer_sha256") != actual_hash:
        raise RuntimeError("Token streams were packed with a different tokenizer.")
    if manifest.get("dtype") != "uint16_le":
        raise RuntimeError("Expected little-endian uint16 token streams.")
    files = manifest.get("files")
    if not isinstance(files, dict) or any(split not in files for split in ("train", "validation", "test")):
        raise RuntimeError("Packing manifest must contain train, validation and test files.")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/configs/jagx-10b-proposal.json"))
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/jagx-10b-checkpoints"))
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=0, help="0 derives steps from token budget")
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument("--max-eval-samples", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--resume-latest", action="store_true")
    parser.add_argument("--minimum-gpus", type=int, default=4)
    parser.add_argument("--allow-repeat-data", action="store_true")
    parser.add_argument("--hub-model-repo", default=os.environ.get("JAGX_MODEL_REPO"))
    args = parser.parse_args()

    preflight_report = check_training_artifacts(
        args.config, args.tokenizer_dir, args.data_dir, args.corpus_manifest
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPUs are required for JagX 10B training.")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size < args.minimum_gpus:
        raise RuntimeError(f"WORLD_SIZE={world_size}; use at least {args.minimum_gpus} GPUs.")
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} CUDA device(s) exist."
        )
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This training recipe requires a GPU with BF16 support.")
    if args.per_device_batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("Batch size and gradient accumulation must be positive.")
    if args.max_steps < 0 or args.save_steps < 1 or args.eval_steps < 1:
        raise ValueError("Step counts must be non-negative; save/eval steps must be positive.")
    if args.max_eval_samples < 1 or args.learning_rate <= 0:
        raise ValueError("Evaluation sample count and learning rate must be positive.")
    if args.hub_model_repo and not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN must be available as a secret before starting an upload-enabled run.")

    architecture, parameter_limits, target_tokens = load_architecture(args.config)
    sequence_length = int(architecture["max_position_embeddings"])
    if int(architecture.get("vocab_size", 0)) <= 0:
        raise ValueError("Model vocabulary size is invalid.")

    packing_manifest = load_packing_manifest(args.data_dir, args.tokenizer_dir)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True)
    if len(tokenizer) != int(architecture["vocab_size"]):
        raise RuntimeError("Tokenizer vocabulary does not match the model architecture.")
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise RuntimeError("Tokenizer must define BOS and EOS token IDs.")
    architecture.update({
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": False,
    })

    train_dataset = TokenBlockDataset(args.data_dir / "train.bin", sequence_length)
    eval_dataset = TokenBlockDataset(
        args.data_dir / "validation.bin", sequence_length, args.max_eval_samples
    )
    test_dataset = TokenBlockDataset(
        args.data_dir / "test.bin", sequence_length, args.max_eval_samples
    )

    for split, dataset in (
        ("train", train_dataset),
        ("validation", eval_dataset),
        ("test", test_dataset),
    ):
        recorded = int(packing_manifest["files"][split]["tokens"])
        if recorded != dataset.available_tokens:
            raise RuntimeError(f"{split} token count does not match packing manifest.")

    tokens_per_update = (
        sequence_length * args.per_device_batch_size
        * args.gradient_accumulation_steps * world_size
    )
    derived_steps = math.ceil(target_tokens / tokens_per_update)
    max_steps = args.max_steps or derived_steps
    required_train_tokens = max_steps * tokens_per_update
    if train_dataset.available_tokens < required_train_tokens and not args.allow_repeat_data:
        raise RuntimeError(
            f"Training corpus has {train_dataset.available_tokens:,} tokens, but this run "
            f"requires {required_train_tokens:,}. Add reviewed data or explicitly pass "
            "--allow-repeat-data after documenting why repetition is acceptable."
        )

    set_seed(42)
    model_config = LlamaConfig(**architecture)
    # Use PyTorch SDPA to avoid materializing the full quadratic attention matrix where
    # the installed PyTorch/device combination supports memory-efficient kernels.
    model_config._attn_implementation = "sdpa"
    # Critical: new parameters from config; never call from_pretrained().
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
        bf16_full_eval=True,
        prediction_loss_only=True,
        tf32=True,
        fsdp="full_shard auto_wrap",
        fsdp_config={
            "transformer_layer_cls_to_wrap": "LlamaDecoderLayer",
            "use_orig_params": True,
            "sync_module_states": True,
            "limit_all_gathers": True,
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
    resume_checkpoint = args.resume_from_checkpoint
    if args.resume_latest:
        if resume_checkpoint:
            raise ValueError("Use either --resume-from-checkpoint or --resume-latest, not both.")
        checkpoints = []
        for candidate in args.output_dir.glob("checkpoint-*"):
            if candidate.is_dir():
                suffix = candidate.name.removeprefix("checkpoint-")
                if suffix.isdigit():
                    checkpoints.append((int(suffix), candidate))
        if not checkpoints:
            raise RuntimeError(f"--resume-latest requested but no checkpoint-* directories exist in {args.output_dir}.")
        resume_checkpoint = str(max(checkpoints, key=lambda item: item[0])[1])

    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    validation_metrics = trainer.evaluate()
    test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")

    # Restore the inference cache setting before exporting the checkpoint.
    model.config.use_cache = True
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
            "requested_training_tokens": required_train_tokens,
            "available_training_tokens": train_dataset.available_tokens,
            "allow_repeat_data": args.allow_repeat_data,
            "tokenizer_sha256": packing_manifest["tokenizer_sha256"],
            "train_metrics": train_result.metrics,
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "artifact_preflight": preflight_report,
            "release_status": "requires_independent_evaluation_and_human_review",
            "torch_version": torch.__version__,
        }
        status = {
            "model_id": "jagwax/JagX-10B-Base",
            "status": "trained_pending_independent_evaluation",
            "parameter_count": actual_parameters,
            "training_method": "random_initialization",
            "pretrained_checkpoint_loaded": False,
            "training_started": True,
            "training_completed": True,
            "weights_uploaded": False,
            "production_ready": False,
            "training_report": "training_report.json",
        }
        model_card = (
            "# JagX 10B Base\n\n"
            "**BY JAGX & JRILICENSE**\n\n"
            "A JagX base-model checkpoint trained from random initialization. "
            "This checkpoint is pending independent evaluation and is not approved for production.\n\n"
            f"- Parameters: {actual_parameters:,}\n"
            f"- Training steps: {max_steps:,}\n"
            f"- Distributed world size: {world_size}\n"
            "- Third-party pretrained weights loaded: no\n"
            "- Production-ready: no\n\n"
            "Review training_report.json and repeat held-out, safety and human evaluations "
            "before any deployment. The model does not provide vision, audio, video or robot "
            "actuation by itself; those require separately evaluated JagX components.\n"
        )
        (final_dir / "training_report.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        status_path = final_dir / "training_status.json"
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        (final_dir / "README.md").write_text(model_card, encoding="utf-8")

        if args.hub_model_repo:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ["HF_TOKEN"])
            api.upload_folder(
                repo_id=args.hub_model_repo,
                repo_type="model",
                folder_path=str(final_dir),
                commit_message="Upload JagX 10B from-scratch training checkpoint",
            )
            status["weights_uploaded"] = True
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            api.upload_file(
                repo_id=args.hub_model_repo,
                repo_type="model",
                path_or_fileobj=str(status_path),
                path_in_repo="training_status.json",
                commit_message="Mark JagX 10B checkpoint uploaded for evaluation",
            )
        print(json.dumps({"report": report, "status": status}, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
