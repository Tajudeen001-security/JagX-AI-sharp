"""Stream and audit JagX pretraining JSONL before it reaches a tokenizer or trainer.

Input rows contain text and metadata with source/license, privacy review, language,
domain, document identity and an explicit train/validation/test split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

REQUIRED_METADATA = {
    "source_id", "document_id", "license", "language", "domain", "split",
    "reviewed", "rights_confirmed", "privacy_reviewed",
    "contains_personal_data", "contains_secrets", "consent_missing",
}
BLOCKED_PRIVACY_FLAGS = ("contains_personal_data", "contains_secrets", "consent_missing")
ALLOWED_SPLITS = {"train", "validation", "test"}


def normalize_text(value: str) -> str:
    """Normalize whitespace without deleting punctuation or changing Unicode."""
    return re.sub(r"\\s+", " ", value).strip()


def load_source_registry(path: Path) -> tuple[dict[str, dict[str, Any]], set[str]]:
    registry = json.loads(path.read_text(encoding="utf-8"))
    policy = registry.get("policy")
    sources = registry.get("sources")
    if not isinstance(policy, dict) or not isinstance(sources, list):
        raise ValueError("source registry must contain policy and sources")
    allowed = policy.get("allowed_licenses")
    if not isinstance(allowed, list) or not all(isinstance(x, str) for x in allowed):
        raise ValueError("source registry policy.allowed_licenses must be a string list")
    indexed: dict[str, dict[str, Any]] = {}
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("each source registry entry must be an object")
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source registry entry is missing source_id")
        if source_id in indexed:
            raise ValueError(f"duplicate source_id in registry: {source_id}")
        indexed[source_id] = source
    return indexed, {item.strip().lower() for item in allowed}


def validate_record(
    record: Any,
    line_number: int,
    sources: dict[str, dict[str, Any]],
    allowed_licenses: set[str],
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError(f"line {line_number}: each JSONL row must be an object")
    text = record.get("text")
    metadata = record.get("metadata")
    if not isinstance(text, str) or len(text.strip()) < 40:
        raise ValueError(f"line {line_number}: text must contain at least 40 non-whitespace characters")
    if not isinstance(metadata, dict) or not REQUIRED_METADATA.issubset(metadata):
        missing = sorted(REQUIRED_METADATA - set(metadata or {}))
        raise ValueError(f"line {line_number}: required metadata missing: {', '.join(missing)}")
    for flag in ("reviewed", "rights_confirmed", "privacy_reviewed"):
        if metadata.get(flag) is not True:
            raise ValueError(f"line {line_number}: {flag} must be true")
    for flag in BLOCKED_PRIVACY_FLAGS:
        if metadata.get(flag) is not False:
            raise ValueError(f"line {line_number}: {flag} must be explicitly false")

    source_id = metadata["source_id"]
    if not isinstance(source_id, str) or source_id not in sources:
        raise ValueError(f"line {line_number}: source_id is not in the reviewed source registry")
    source = sources[source_id]
    if source.get("status") != "approved":
        raise ValueError(f"line {line_number}: source {source_id} is not approved for training")

    license_value = metadata["license"]
    registry_license_value = source.get("license")
    if not isinstance(license_value, str) or not isinstance(registry_license_value, str):
        raise ValueError(f"line {line_number}: source and record license identifiers must be strings")
    license_id = license_value.strip().lower()
    registry_license = registry_license_value.strip().lower()
    if not license_id or license_id != registry_license:
        raise ValueError(f"line {line_number}: record license must match the source registry")
    if license_id not in allowed_licenses:
        raise ValueError(f"line {line_number}: license {license_id or '(missing)'} is not allowlisted")

    for field in ("document_id", "language", "domain", "split"):
        value = metadata[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"line {line_number}: metadata.{field} must be a non-empty string")
    split = metadata["split"]
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"line {line_number}: split must be train, validation or test")

    normalized = normalize_text(text)
    if len(normalized) < 40:
        raise ValueError(f"line {line_number}: normalized text is too short")
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    clean_metadata = {key: metadata[key] for key in sorted(REQUIRED_METADATA)}
    return {
        "text": normalized,
        "metadata": clean_metadata,
        "content_sha256": digest,
        "split": split,
    }


def prepare_corpus(
    input_path: Path,
    output_path: Path,
    manifest_path: Path,
    registry_path: Path,
) -> dict[str, Any]:
    sources, allowed_licenses = load_source_registry(registry_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output_path.with_suffix(output_path.suffix + ".tmp")
    errors: list[str] = []
    counts: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    accepted_count = 0

    # On-disk SQLite deduplication avoids holding every content hash in RAM.
    with tempfile.TemporaryDirectory(prefix="jagx-corpus-audit-") as temp_dir:
        db = sqlite3.connect(Path(temp_dir) / "audit.sqlite3")
        db.execute(
            "CREATE TABLE documents (source_id TEXT, document_id TEXT, split TEXT, "
            "PRIMARY KEY (source_id, document_id))"
        )
        db.execute("CREATE TABLE hashes (digest TEXT PRIMARY KEY)")
        try:
            with input_path.open("r", encoding="utf-8") as source_file, temp_output.open(
                "w", encoding="utf-8"
            ) as accepted:
                for line_number, raw_line in enumerate(source_file, start=1):
                    if not raw_line.strip():
                        continue
                    try:
                        record = validate_record(
                            json.loads(raw_line), line_number, sources, allowed_licenses
                        )
                        metadata = record["metadata"]
                        document_key = (metadata["source_id"], metadata["document_id"])
                        existing = db.execute(
                            "SELECT split FROM documents WHERE source_id=? AND document_id=?",
                            document_key,
                        ).fetchone()
                        if existing and existing[0] != record["split"]:
                            raise ValueError(
                                f"line {line_number}: document appears in both {existing[0]} "
                                f"and {record['split']} splits"
                            )
                        db.execute(
                            "INSERT OR IGNORE INTO documents VALUES (?, ?, ?)",
                            (*document_key, record["split"]),
                        )
                        try:
                            db.execute("INSERT INTO hashes VALUES (?)", (record["content_sha256"],))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(f"line {line_number}: duplicate content") from exc

                        accepted.write(
                            json.dumps(
                                {"text": record["text"], "metadata": metadata},
                                ensure_ascii=False,
                            ) + "\\n"
                        )
                        counts[record["split"]] += 1
                        languages[metadata["language"]] += 1
                        domains[metadata["domain"]] += 1
                        licenses[metadata["license"]] += 1
                        accepted_count += 1
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        errors.append(str(exc))
                        if len(errors) >= 200:
                            errors.append("stopped after 200 validation errors")
                            break
                db.commit()
        finally:
            db.close()

    ready = (
        not errors
        and counts["train"] > 0
        and counts["validation"] > 0
        and counts["test"] > 0
    )
    if ready:
        os.replace(temp_output, output_path)
    elif temp_output.exists():
        temp_output.unlink()

    manifest = {
        "schema_version": 1,
        "input_file": str(input_path),
        "output_file": str(output_path) if ready else None,
        "unique_records": accepted_count,
        "split_counts": {name: counts[name] for name in sorted(ALLOWED_SPLITS)},
        "language_counts": dict(sorted(languages.items())),
        "domain_counts": dict(sorted(domains.items())),
        "license_counts": dict(sorted(licenses.items())),
        "validation_errors": errors,
        "ready_for_training": ready,
        "note": (
            "Validated and deduplicated only. No tokenizer was trained and no model was trained. "
            "A passing audit is not a legal opinion or a substitute for source-specific review."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("corpus-manifest.json"))
    parser.add_argument(
        "--source-registry", type=Path, default=Path("training/data-sources.json")
    )
    args = parser.parse_args()
    report = prepare_corpus(args.input, args.output, args.manifest, args.source_registry)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ready_for_training"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
