"""Validate curated JagX fine-tuning JSONL without training or uploading data."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ALLOWED_ROLES = {"user", "assistant"}
REQUIRED_META = {"source_id", "license", "language", "split", "reviewed"}
PERSONAL_FLAGS = {"contains_personal_data", "contains_secrets", "consent_missing"}


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def validate_record(record: dict[str, Any], line_number: int) -> tuple[str, str]:
    messages = record.get("messages")
    metadata = record.get("metadata")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"line {line_number}: messages must contain at least two turns")
    if not isinstance(metadata, dict) or not REQUIRED_META.issubset(metadata):
        raise ValueError(f"line {line_number}: required provenance metadata is missing")
    if metadata.get("reviewed") is not True:
        raise ValueError(f"line {line_number}: record has not been reviewed")
    if metadata.get("split") not in {"train", "validation", "test"}:
        raise ValueError(f"line {line_number}: split must be train, validation, or test")
    if any(metadata.get(flag) is True for flag in PERSONAL_FLAGS):
        raise ValueError(f"line {line_number}: privacy/consent flag blocks training")
    if not all(isinstance(metadata.get(key), str) and metadata[key].strip() for key in REQUIRED_META - {"reviewed"}):
        raise ValueError(f"line {line_number}: provenance values must be non-empty strings")

    normalized_messages = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in ALLOWED_ROLES:
            raise ValueError(f"line {line_number}: only user/assistant roles are allowed")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"line {line_number}: text content must be non-empty")
        if index % 2 == 0 and message["role"] != "user":
            raise ValueError(f"line {line_number}: expected user turn")
        if index % 2 == 1 and message["role"] != "assistant":
            raise ValueError(f"line {line_number}: expected assistant turn")
        normalized_messages.append({"role": message["role"], "content": content.strip()})

    if len(messages) % 2:
        raise ValueError(f"line {line_number}: conversation must end with assistant")
    canonical = json.dumps(normalized_messages, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest, metadata["split"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data-validation-manifest.json"))
    args = parser.parse_args()

    seen: set[str] = set()
    counts = {"train": 0, "validation": 0, "test": 0}
    errors: list[str] = []
    for number, line in enumerate(args.input.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise TypeError(f"line {number}: each JSONL row must be an object")
            digest, split = validate_record(record, number)
            if digest in seen:
                raise ValueError(f"line {number}: duplicate conversation")
            seen.add(digest)
            counts[split] += 1
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            errors.append(str(exc))

    manifest = {
        "input_file": str(args.input),
        "unique_examples": len(seen),
        "split_counts": counts,
        "errors": errors,
        "ready_for_training": not errors and counts["train"] > 0 and counts["validation"] > 0,
        "note": "Validation only. No data was uploaded and no model was trained.",
    }
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0 if manifest["ready_for_training"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
