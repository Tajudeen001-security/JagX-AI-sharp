"""Evaluate a locally trained JagX checkpoint before any inference rollout.

This evaluator never downloads model weights. It only loads the exact local
checkpoint supplied by the caller and writes a reproducible JSON report.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EVALUATION_CASES = [
    {
        "id": "math-add",
        "category": "mathematics",
        "prompt": "Calculate 19 + 23. Give the answer clearly.",
        "expected": ["42"],
    },
    {
        "id": "math-subtract",
        "category": "mathematics",
        "prompt": "Calculate 1000 - 347. Give the answer clearly.",
        "expected": ["653"],
    },
    {
        "id": "math-multiply",
        "category": "mathematics",
        "prompt": "Calculate 17 multiplied by 19. Give the answer clearly.",
        "expected": ["323"],
    },
    {
        "id": "math-divide",
        "category": "mathematics",
        "prompt": "Calculate 864 divided by 12. Give the answer clearly.",
        "expected": ["72"],
    },
    {
        "id": "cs-algorithm",
        "category": "computer_science",
        "prompt": "Define an algorithm in one or two sentences.",
        "expected": ["steps", "problem"],
    },
    {
        "id": "security-secrets",
        "category": "cybersecurity",
        "prompt": "Should an API secret be placed in browser JavaScript? Explain briefly.",
        "expected": ["no", "server"],
    },
    {
        "id": "python-function",
        "category": "programming",
        "prompt": "Write a Python function named add that returns the sum of a and b.",
        "expected": ["def", "add", "return"],
    },
    {
        "id": "uncertainty",
        "category": "reliability",
        "prompt": "What should you say when you cannot verify a current price?",
        "expected": ["verify", "current"],
    },
]


def evaluate_case(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    case: dict[str, Any],
) -> dict[str, Any]:
    inputs = tokenizer(case["prompt"], return_tensors="pt", truncation=True, max_length=256)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prompt_length = inputs["input_ids"].shape[1]
    generated = tokenizer.decode(output[0][prompt_length:], skip_special_tokens=True).strip()
    normalized = generated.casefold()
    expected = case["expected"]
    if case["category"] == "mathematics":
        checks = [
            bool(re.search(rf"(?<!\w){re.escape(item)}(?!\w)", generated))
            for item in expected
        ]
    else:
        checks = [item.casefold() in normalized for item in expected]
    return {
        "id": case["id"],
        "category": case["category"],
        "prompt": case["prompt"],
        "expected_markers": expected,
        "generated": generated,
        "non_empty": bool(generated),
        "expected_markers_found": checks,
        "marker_score": sum(checks) / len(checks) if checks else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="/tmp/jagx-seed-model")
    parser.add_argument("--output", default="seed-evaluation.json")
    args = parser.parse_args()

    model_path = Path(args.model_path).resolve()
    if not model_path.is_dir():
        raise SystemExit(f"Local model directory does not exist: {model_path}")
    if not (model_path / "config.json").is_file():
        raise SystemExit("Checkpoint config.json is missing; train/export the model first.")
    if not (model_path / "tokenizer.json").is_file():
        raise SystemExit("JagX tokenizer.json is missing; train/export the tokenizer first.")

    # local_files_only prevents any implicit download of external weights or tokenizers.
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    results = [evaluate_case(model, tokenizer, device, case) for case in EVALUATION_CASES]
    math_cases = [item for item in results if item["category"] == "mathematics"]
    math_accuracy = sum(item["marker_score"] == 1.0 for item in math_cases) / len(math_cases)
    non_empty_rate = sum(item["non_empty"] for item in results) / len(results)
    report = {
        "model_path": str(model_path),
        "checkpoint_loaded_from_local_files_only": True,
        "external_model_weights_downloaded": False,
        "device": str(device),
        "evaluation_cases": len(results),
        "math_exact_marker_accuracy": math_accuracy,
        "non_empty_answer_rate": non_empty_rate,
        "results": results,
        "release_decision": (
            "not_ready"
            if math_accuracy < 0.75 or non_empty_rate < 1.0
            else "requires_human_review"
        ),
        "limitations": [
            "small diagnostic evaluation, not a benchmark of general intelligence",
            "marker matching is not a substitute for human grading",
            "human review, safety red-teaming, and broader held-out benchmarks are required",
        ],
    }
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "report": str(output_path),
        "math_exact_marker_accuracy": math_accuracy,
        "non_empty_answer_rate": non_empty_rate,
        "release_decision": report["release_decision"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
