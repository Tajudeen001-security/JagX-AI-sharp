"""Train a small JagX reasoning/coding specialisation model from random weights.

This is a supervised capability experiment, not 10B base-model pretraining.
It uses pinned human-authored GSM8K and MBPP training splits plus JagX-authored
curriculum examples. No pretrained model or teacher-model output is loaded.
"""
from __future__ import annotations  # noqa: I001

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import WeightedRandomSampler
from datasets import Dataset, load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (
    DataCollatorForSeq2Seq,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    set_seed,
)

from training.ingest_hf_text import require_source
from training.reasoning_data import (
    mask_prompt_tokens,
    render_training_text,
    source_balanced_sample_weights,
)
from training.train_from_scratch import build_corpus


SEED = 42
GSM8K_REPOSITORY = "openai/gsm8k"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_SOURCE_ID = "openai-gsm8k-main"
MBPP_REPOSITORY = "google-research-datasets/mbpp"
MBPP_REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
MBPP_SOURCE_ID = "google-mbpp-full"
REGISTRY_PATH = Path("training/data-sources.json")
OUTPUT_DIR = Path(os.getenv("JAGX_OUTPUT_DIR", "/kaggle/working/jagx-reasoning-seed"))
MAX_STEPS = int(os.getenv("JAGX_MAX_STEPS", "1000"))
SAVE_STEPS = int(os.getenv("JAGX_SAVE_STEPS", "100"))
EVAL_STEPS = int(os.getenv("JAGX_EVAL_STEPS", "100"))
MAX_LENGTH = int(os.getenv("JAGX_MAX_LENGTH", "512"))
VOCAB_SIZE = int(os.getenv("JAGX_VOCAB_SIZE", "8192"))
LAYERS = int(os.getenv("JAGX_REASONING_LAYERS", "8"))
HIDDEN_SIZE = int(os.getenv("JAGX_REASONING_HIDDEN_SIZE", "512"))
ATTENTION_HEADS = int(os.getenv("JAGX_REASONING_ATTENTION_HEADS", "8"))


class SourceBalancedTrainer(Trainer):
    """Draw a controlled share of training examples from each approved source."""

    def __init__(self, *args, sample_weights: list[float], **kwargs):
        self.sample_weights = torch.as_tensor(sample_weights, dtype=torch.double)
        super().__init__(*args, **kwargs)

    def _get_train_sampler(self, train_dataset=None):
        dataset = train_dataset if train_dataset is not None else self.train_dataset
        if dataset is None:
            return None
        if len(dataset) != len(self.sample_weights):
            raise ValueError("Source sampling weights do not match the encoded training dataset.")
        return WeightedRandomSampler(
            self.sample_weights,
            num_samples=len(dataset),
            replacement=True,
        )


def _example(prompt: str, answer: str, source_id: str, license_id: str, domain: str) -> dict[str, str]:
    prompt = prompt.strip()
    answer = answer.strip()
    if not prompt or not answer:
        raise ValueError("Training examples require non-empty prompts and answers.")
    return {
        "prompt": prompt,
        "answer": answer,
        "source_id": source_id,
        "license": license_id,
        "domain": domain,
    }


def _deduplicate(examples: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    result = []
    for item in examples:
        key = hashlib.sha256(
            (item["prompt"].strip().casefold() + "\0" + item["answer"].strip()).encode("utf-8")
        ).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def load_reasoning_examples() -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    """Load only the explicitly approved, pinned training and validation splits."""
    require_source(REGISTRY_PATH, GSM8K_SOURCE_ID, "mit", GSM8K_REPOSITORY, GSM8K_REVISION)
    require_source(REGISTRY_PATH, MBPP_SOURCE_ID, "cc-by-4.0", MBPP_REPOSITORY, MBPP_REVISION)

    gsm8k_train_source = load_dataset(
        GSM8K_REPOSITORY, name="main", split="train", revision=GSM8K_REVISION
    )
    gsm8k_parts = gsm8k_train_source.train_test_split(test_size=0.05, seed=SEED)
    gsm8k_train = gsm8k_parts["train"]
    gsm8k_validation = gsm8k_parts["test"]

    mbpp_train = load_dataset(
        MBPP_REPOSITORY, name="full", split="train", revision=MBPP_REVISION
    )
    mbpp_validation = load_dataset(
        MBPP_REPOSITORY, name="full", split="validation", revision=MBPP_REVISION
    )

    train_examples: list[dict[str, str]] = []
    validation_examples: list[dict[str, str]] = []

    for row in gsm8k_train:
        if isinstance(row.get("question"), str) and isinstance(row.get("answer"), str):
            train_examples.append(
                _example(
                    "Solve this word problem. Show the key reasoning steps and put the final "
                    "numeric answer on a line beginning with ####.\n\n" + row["question"],
                    row["answer"], GSM8K_SOURCE_ID, "mit", "multi_step_mathematics",
                )
            )
    for row in gsm8k_validation:
        if isinstance(row.get("question"), str) and isinstance(row.get("answer"), str):
            validation_examples.append(
                _example(
                    "Solve this word problem. Show the key reasoning steps and put the final "
                    "numeric answer on a line beginning with ####.\n\n" + row["question"],
                    row["answer"], GSM8K_SOURCE_ID, "mit", "multi_step_mathematics",
                )
            )

    for row in mbpp_train:
        task, code = row.get("text"), row.get("code")
        if isinstance(task, str) and isinstance(code, str) and len(code.strip()) >= 10:
            train_examples.append(
                _example(
                    "Write a correct Python solution for this programming task. Return a "
                    "complete function or class implementation.\n\n" + task,
                    code.strip(), MBPP_SOURCE_ID, "cc-by-4.0", "python_programming",
                )
            )
    for row in mbpp_validation:
        task, code = row.get("text"), row.get("code")
        if isinstance(task, str) and isinstance(code, str) and len(code.strip()) >= 10:
            validation_examples.append(
                _example(
                    "Write a correct Python solution for this programming task. Return a "
                    "complete function or class implementation.\n\n" + task,
                    code.strip(), MBPP_SOURCE_ID, "cc-by-4.0", "python_programming",
                )
            )

    authored = build_corpus()
    random.Random(SEED).shuffle(authored)
    split_at = int(len(authored) * 0.92)
    for row in authored[:split_at]:
        train_examples.append(
            _example(
                row["prompt"], row["answer"], "jagx-original", "custom-jagx",
                str(row.get("topic", "general")),
            )
        )
    for row in authored[split_at:]:
        validation_examples.append(
            _example(
                row["prompt"], row["answer"], "jagx-original", "custom-jagx",
                str(row.get("topic", "general")),
            )
        )

    train_examples = _deduplicate(train_examples)
    validation_examples = _deduplicate(validation_examples)
    train_prompts = {item["prompt"].casefold() for item in train_examples}
    validation_examples = [
        item for item in validation_examples if item["prompt"].casefold() not in train_prompts
    ]
    random.Random(SEED).shuffle(train_examples)
    random.Random(SEED + 1).shuffle(validation_examples)

    if len(train_examples) < 5_000:
        raise RuntimeError(
            f"Expected at least 5,000 approved train examples; found {len(train_examples)}."
        )
    if not validation_examples:
        raise RuntimeError("No independent validation examples were prepared.")

    manifest = {
        "training_method": "supervised instruction training from random initialization",
        "pretrained_checkpoint_loaded": False,
        "teacher_model_outputs_used": False,
        "sources": [
            {
                "source_id": GSM8K_SOURCE_ID,
                "repository": GSM8K_REPOSITORY,
                "revision": GSM8K_REVISION,
                "license": "MIT",
                "train_split": "main/train only; 5% internal holdout for validation",
                "official_test_split_used_for_training": False,
                "citation": "Cobbe et al. (2021), Training Verifiers to Solve Math Word Problems, arXiv:2110.14168",
            },
            {
                "source_id": MBPP_SOURCE_ID,
                "repository": MBPP_REPOSITORY,
                "revision": MBPP_REVISION,
                "license": "CC-BY-4.0",
                "train_split": "full/train only",
                "validation_split": "full/validation",
                "official_test_split_used_for_training": False,
                "citation": "Austin et al. (2021), Program Synthesis with Large Language Models, arXiv:2108.07732",
            },
            {
                "source_id": "jagx-original",
                "repository": "JagX-authored curriculum in training/train_from_scratch.py",
                "revision": "repository commit",
                "license": "custom-jagx",
                "split": "deterministic 92/8 train/validation split",
            },
        ],
        "test_policy": "GSM8K main/test and MBPP full/test are excluded from all training and validation.",
        "data_quality_notes": [
            "GSM8K's dataset card reports possible residual answer disagreements and ambiguities; review remains necessary.",
            "MBPP is a small entry-level Python problem set; it does not measure broad software engineering.",
            "These datasets provide targeted reasoning/code supervision, not broad web-scale base-model pretraining.",
        ],
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "train_source_counts": dict(Counter(item["source_id"] for item in train_examples)),
        "validation_source_counts": dict(Counter(item["source_id"] for item in validation_examples)),
        "train_domain_counts": dict(Counter(item["domain"] for item in train_examples)),
        "validation_domain_counts": dict(Counter(item["domain"] for item in validation_examples)),
    }
    return train_examples, validation_examples, manifest


def _encode_dataset(
    examples: list[dict[str, str]], tokenizer: PreTrainedTokenizerFast, max_length: int
) -> Dataset:
    dataset = Dataset.from_list(examples)

    def encode_batch(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        output = {"input_ids": [], "attention_mask": [], "labels": []}
        for prompt, answer in zip(batch["prompt"], batch["answer"], strict=True):
            prefix, full_text = render_training_text(prompt, answer)
            full = tokenizer(
                full_text, truncation=True, max_length=max_length, add_special_tokens=False
            )
            prefix_ids = tokenizer(
                prefix, truncation=True, max_length=max_length, add_special_tokens=False
            )["input_ids"]
            input_ids = full["input_ids"]
            labels = mask_prompt_tokens(input_ids, len(prefix_ids))
            output["input_ids"].append(input_ids)
            output["attention_mask"].append(full["attention_mask"])
            output["labels"].append(labels)
        return output

    return dataset.map(
        encode_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenize examples and mask prompt loss",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("A Kaggle GPU is required. Enable GPU in Notebook Settings.")
    if args.max_steps < 100 or args.max_length < 256:
        raise ValueError("Use at least 100 training steps and context length of at least 256.")
    if HIDDEN_SIZE % ATTENTION_HEADS:
        raise ValueError("Hidden size must be divisible by attention head count.")
    if SAVE_STEPS != EVAL_STEPS:
        raise ValueError("SAVE_STEPS must equal EVAL_STEPS for best-checkpoint loading.")

    started = time.time()
    set_seed(SEED)
    random.seed(SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("Loading pinned datasets and assembling JagX reasoning curriculum...", flush=True)
    train_examples, validation_examples, manifest = load_reasoning_examples()
    target_source_mix = {
        GSM8K_SOURCE_ID: 0.55,
        MBPP_SOURCE_ID: 0.15,
        "jagx-original": 0.30,
    }
    sample_weights, normalized_source_mix = source_balanced_sample_weights(
        (item["source_id"] for item in train_examples),
        target_source_mix,
    )
    manifest["sampling_policy"] = {
        "method": "weighted random sampling with replacement",
        "target_source_mix": normalized_source_mix,
        "purpose": "Prevent the smaller Python source from being overwhelmed by the larger maths source.",
    }

    raw = Tokenizer(models.BPE(unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(
        (render_training_text(item["prompt"], item["answer"])[1] for item in train_examples),
        trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=2,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[USER]", "[ASSISTANT]"],
        ),
    )
    raw.save(str(args.output_dir / "tokenizer.json"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(args.output_dir / "tokenizer.json"),
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        additional_special_tokens=["[USER]", "[ASSISTANT]"],
    )
    tokenizer.model_max_length = args.max_length
    tokenizer.save_pretrained(args.output_dir)

    train_dataset = _encode_dataset(train_examples, tokenizer, args.max_length)
    validation_dataset = _encode_dataset(validation_examples, tokenizer, args.max_length)

    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=args.max_length,
        n_ctx=args.max_length,
        n_embd=HIDDEN_SIZE,
        n_layer=LAYERS,
        n_head=ATTENTION_HEADS,
        n_inner=4 * HIDDEN_SIZE,
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        tie_word_embeddings=True,
        use_cache=False,
    )
    model = GPT2LMHeadModel(config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        json.dumps(
            {
                "event": "randomly_initialized_reasoning_model",
                "parameter_count": parameter_count,
                "layers": LAYERS,
                "hidden_size": HIDDEN_SIZE,
                "attention_heads": ATTENTION_HEADS,
                "context_length": args.max_length,
                "pretrained_checkpoint_loaded": False,
                "gpu": torch.cuda.get_device_name(0),
                "train_examples": len(train_examples),
                "validation_examples": len(validation_examples),
                "tokenizer_vocab": len(tokenizer),
            }
        ),
        flush=True,
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        max_steps=args.max_steps,
        learning_rate=2e-4,
        warmup_steps=max(20, min(100, args.max_steps // 20)),
        weight_decay=0.1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        logging_steps=25,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        gradient_checkpointing=True,
        report_to="none",
        dataloader_num_workers=0,
        seed=SEED,
        data_seed=SEED,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        logging_first_step=True,
        disable_tqdm=False,
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )
    trainer = SourceBalancedTrainer(
        sample_weights=sample_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
    )
    training_result = trainer.train()
    evaluation = trainer.evaluate()
    model.config.use_cache = True
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(args.output_dir)

    manifest["model"] = {
        "family": "GPT-2-style decoder",
        "parameter_count": parameter_count,
        "layers": LAYERS,
        "hidden_size": HIDDEN_SIZE,
        "attention_heads": ATTENTION_HEADS,
        "context_length": args.max_length,
        "vocabulary_size": len(tokenizer),
        "weights_initialization": "random",
        "pretrained_checkpoint_loaded": False,
    }
    manifest_path = args.output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = {
        "experiment_id": "jagx-reasoning-coding-seed-v0.2",
        "status": "completed",
        "training_method": "supervised instruction training from random initialization",
        "pretrained_checkpoint_loaded": False,
        "teacher_model_outputs_used": False,
        "parameter_count": parameter_count,
        "architecture": manifest["model"],
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "train_source_counts": manifest["train_source_counts"],
        "sampling_policy": manifest["sampling_policy"],
        "validation_source_counts": manifest["validation_source_counts"],
        "train_domain_counts": manifest["train_domain_counts"],
        "validation_domain_counts": manifest["validation_domain_counts"],
        "requested_steps": args.max_steps,
        "completed_steps": int(trainer.state.global_step),
        "training_loss": float(training_result.training_loss),
        "evaluation": evaluation,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_seconds": round(time.time() - started, 2),
        "dataset_manifest": str(manifest_path),
        "test_policy": manifest["test_policy"],
        "limitations": [
            "This is a small targeted reasoning/coding specialisation experiment, not the JagX 10B base model.",
            "GSM8K covers grade-school multi-step arithmetic; it does not establish advanced mathematics ability.",
            "MBPP covers entry-level Python problems; it does not establish production software engineering ability.",
            "The JagX-authored curriculum and these two datasets are far smaller than a broad pretraining corpus.",
            "No GSM8K test or MBPP test example was used for training or validation.",
            "The small model may overfit; held-out evaluation and human review are required.",
        ],
    }
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    (args.output_dir / "README.md").write_text(
        "# JagX Reasoning and Coding Seed v0.2\n\n"
        "A small decoder initialized from random weights and trained on pinned, "
        "license-recorded maths and Python instruction data plus JagX-authored examples. "
        "No pretrained model checkpoint or teacher-model output was used. This is a "
        "targeted experiment, not the 10B foundation model. See training_report.json "
        "and dataset_manifest.json for exact provenance and metrics.\n",
        encoding="utf-8",
    )
    print(json.dumps({"event": "reasoning_training_complete", **report}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
