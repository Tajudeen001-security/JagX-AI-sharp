"""Evaluate the JagX reasoning seed on a held-out GSM8K test sample."""
from __future__ import annotations  # noqa: I001

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from training.reasoning_data import extract_gsm8k_final_answer, make_prompt_prefix


GSM8K_REPOSITORY = "openai/gsm8k"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--output", type=Path, default=Path("gsm8k-eval-report.json"))
    args = parser.parse_args()
    if args.max_samples < 1 or args.max_new_tokens < 16:
        raise ValueError("Use at least one evaluation sample and 16 new tokens.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, local_files_only=True)
    model.to(device)
    model.eval()
    test_dataset = load_dataset(
        GSM8K_REPOSITORY,
        name="main",
        split="test",
        revision=GSM8K_REVISION,
    )
    sample_count = min(args.max_samples, len(test_dataset))
    started = time.time()
    correct = 0
    records: list[dict[str, Any]] = []

    for index in range(sample_count):
        row = test_dataset[index]
        prompt = (
            "Solve this word problem. Show the key reasoning steps and put the final "
            "numeric answer on a line beginning with ####.\n\n" + row["question"]
        )
        prefix = make_prompt_prefix(prompt) + "\n"
        inputs = tokenizer(prefix, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(
            output[0, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        predicted = extract_gsm8k_final_answer(generated)
        expected = extract_gsm8k_final_answer(row["answer"])
        is_correct = predicted is not None and expected is not None and predicted == expected
        correct += int(is_correct)
        records.append(
            {
                "index": index,
                "expected": expected,
                "predicted": predicted,
                "correct": is_correct,
                "completion": generated[:4000],
            }
        )
        if (index + 1) % 10 == 0:
            print(
                f"Evaluated {index + 1}/{sample_count}; "
                f"exact-match accuracy={correct / (index + 1):.4f}",
                flush=True,
            )

    report = {
        "benchmark": "GSM8K main/test",
        "dataset_repository": GSM8K_REPOSITORY,
        "dataset_revision": GSM8K_REVISION,
        "split": "test",
        "training_data_overlap_by_split": False,
        "samples_evaluated": sample_count,
        "correct": correct,
        "exact_match_accuracy": correct / sample_count,
        "device": device,
        "elapsed_seconds": round(time.time() - started, 2),
        "note": "This is an initial small-model diagnostic, not a broad intelligence score. Only the held-out test split is scored.",
        "examples": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "examples"}, indent=2))
    print(f"Detailed evaluation saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
