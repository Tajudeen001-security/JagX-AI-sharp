"""Verify JagX training corpus, tokenizer and token-stream artifacts before GPU spend."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from training.count_parameters import count_parameters

SPLITS = ("train", "validation", "test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_training_artifacts(
    config_path: Path,
    tokenizer_dir: Path,
    data_dir: Path,
    corpus_manifest_path: Path,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    architecture = config["architecture"]
    expected_range = config["parameter_estimate"]
    parameter_count = count_parameters(config)["total_parameters"]
    parameter_count_ok = (
        int(expected_range["expected_min"])
        <= parameter_count
        <= int(expected_range["expected_max"])
    )

    corpus = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    if corpus.get("ready_for_training") is not True:
        raise ValueError("Corpus manifest is not marked ready_for_training.")
    if corpus.get("validation_errors"):
        raise ValueError("Corpus manifest contains validation errors.")
    corpus_counts = corpus.get("split_counts", {})
    if any(int(corpus_counts.get(split, 0)) <= 0 for split in SPLITS):
        raise ValueError("Corpus must contain non-empty train, validation and test splits.")
    if int(corpus.get("unique_records", 0)) != sum(int(corpus_counts[split]) for split in SPLITS):
        raise ValueError("Corpus unique_records does not match its split counts.")

    tokenizer_path = tokenizer_dir / "tokenizer.json"
    tokenizer_manifest_path = tokenizer_dir / "tokenizer_training_manifest.json"
    packing_manifest_path = data_dir / "packing_manifest.json"
    for path in (tokenizer_path, tokenizer_manifest_path, packing_manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required training artifact is missing: {path}")

    tokenizer_manifest = json.loads(tokenizer_manifest_path.read_text(encoding="utf-8"))
    tokenizer_hash = sha256_file(tokenizer_path)
    if tokenizer_manifest.get("trained_from_scratch") is not True:
        raise ValueError("Tokenizer manifest does not confirm from-scratch tokenizer training.")
    if tokenizer_manifest.get("validation_and_test_excluded") is not True:
        raise ValueError("Tokenizer must be trained on the train split only.")
    if int(tokenizer_manifest.get("vocabulary_size", -1)) != int(architecture["vocab_size"]):
        raise ValueError("Tokenizer vocabulary size does not match the model architecture.")
    if tokenizer_manifest.get("tokenizer_sha256") != tokenizer_hash:
        raise ValueError("Tokenizer manifest hash does not match tokenizer.json.")
    if int(tokenizer_manifest.get("train_records", -1)) != int(corpus_counts["train"]):
        raise ValueError("Tokenizer was not trained on every accepted training record.")

    packing = json.loads(packing_manifest_path.read_text(encoding="utf-8"))
    if packing.get("dtype") != "uint16_le":
        raise ValueError("Expected little-endian uint16 token streams.")
    if packing.get("tokenizer_sha256") != tokenizer_hash:
        raise ValueError("Token streams were packed with a different tokenizer.")
    packed_files = packing.get("files")
    if not isinstance(packed_files, dict):
        raise TypeError("Packing manifest files must be an object.")

    file_reports: dict[str, Any] = {}
    for split in SPLITS:
        entry = packed_files.get(split)
        if not isinstance(entry, dict):
            raise TypeError(f"Packing manifest entry for {split} must be an object.")
        name = entry.get("path")
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError(f"Invalid token stream filename for {split}.")
        stream_path = data_dir / name
        if not stream_path.is_file():
            raise FileNotFoundError(f"Token stream file is missing: {stream_path}")
        actual_bytes = stream_path.stat().st_size
        token_count = int(entry.get("tokens", -1))
        document_count = int(entry.get("documents", -1))
        expected_bytes = token_count * 2
        if actual_bytes != expected_bytes or int(entry.get("bytes", -1)) != actual_bytes:
            raise ValueError(f"{split} byte count does not match uint16 token count.")
        if document_count != int(corpus_counts[split]):
            raise ValueError(f"{split} document count does not match the corpus manifest.")
        if token_count <= 0:
            raise ValueError(f"{split} token stream is empty.")
        file_reports[split] = {
            "path": str(stream_path),
            "documents": document_count,
            "tokens": token_count,
            "bytes": actual_bytes,
        }

    target_tokens = int(config["training"]["target_tokens"])
    train_tokens = int(file_reports["train"]["tokens"])
    if train_tokens < target_tokens:
        raise ValueError(
            f"Training stream contains {train_tokens:,} tokens but target requires "
            f"{target_tokens:,}; refusing to repeat data silently."
        )
    if not parameter_count_ok:
        raise ValueError("Calculated parameter count is outside the proposed 10B range.")

    total_stream_bytes = sum(item["bytes"] for item in file_reports.values())
    return {
        "status": "artifacts_preflight_passed_hardware_smoke_test_still_required",
        "model": config.get("model_name", "JagX-10B-Base"),
        "parameter_count": parameter_count,
        "target_training_tokens": target_tokens,
        "tokenizer_sha256": tokenizer_hash,
        "tokenizer_vocabulary_size": int(tokenizer_manifest["vocabulary_size"]),
        "token_stream_dtype": packing["dtype"],
        "split_files": file_reports,
        "total_token_stream_bytes": total_stream_bytes,
        "total_token_stream_gib": round(total_stream_bytes / (1024 ** 3), 3),
        "bf16_parameter_bytes_lower_bound": parameter_count * 2,
        "corpus_records": int(corpus["unique_records"]),
        "hardware_validation_required": True,
        "production_ready": False,
        "note": "This CPU preflight verifies files/manifests only. It does not train or certify the model.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/configs/jagx-10b-proposal.json"))
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("results/training-preflight.json"))
    args = parser.parse_args()

    result = check_training_artifacts(
        args.config, args.tokenizer_dir, args.data_dir, args.corpus_manifest
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
