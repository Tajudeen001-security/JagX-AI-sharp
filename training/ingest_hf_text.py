"""Stream one reviewed Hugging Face text dataset revision into quarantine JSONL.

This utility does not approve a source or mark records as privacy-reviewed. A source
must be explicitly approved in training/data-sources.json and pinned to a full
40-character commit SHA. Output remains quarantined until a separate review process
sets the required review/privacy flags.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def require_source(
    registry_path: Path, source_id: str, license_id: str, repository: str, revision: str
) -> dict[str, Any]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    for item in registry.get("sources", []):
        if item.get("source_id") == source_id:
            if item.get("status") != "approved":
                raise PermissionError(f"Source {source_id} is not approved.")
            if str(item.get("license", "")).lower() != license_id.lower():
                raise ValueError("CLI license does not match the approved source registry.")
            if item.get("repository") != repository:
                raise ValueError("CLI repository does not match the approved source registry.")
            approved_revisions = item.get("approved_revisions")
            if (
                not isinstance(approved_revisions, list)
                or revision not in approved_revisions
            ):
                raise PermissionError(
                    "Dataset revision is not explicitly approved in the source registry."
                )
            return item
    raise KeyError(f"Source {source_id} is absent from approved registry sources.")


def stable_document_id(
    source_id: str, revision: str, config: str, row: dict[str, Any], text: str
) -> str:
    row_id = row.get("id") or row.get("document_id") or row.get("doc_id")
    if row_id is None or not str(row_id).strip():
        row_id = hashlib.sha256(text.encode("utf-8")).hexdigest()
    key = "\0".join((source_id, revision, config, str(row_id)))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def quarantine_metadata(
    source_id: str, document_id: str, license_id: str, language: str, domain: str, split: str
) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "document_id": document_id,
        "license": license_id,
        "language": language,
        "domain": domain,
        "split": split,
        "reviewed": False,
        "rights_confirmed": False,
        "privacy_reviewed": False,
        "contains_personal_data": None,
        "contains_secrets": None,
        "consent_missing": None,
        "quarantine_status": "pending_content_and_privacy_review",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, help="Exact Hugging Face dataset ID owner/name.")
    parser.add_argument("--revision", required=True, help="Full 40-character dataset commit SHA.")
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--registry", type=Path, default=Path("training/data-sources.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-records", type=int, default=0, help="0 means all rows in the selected source split.")
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("--revision must be a full 40-character lowercase commit SHA.")
    if args.max_records < 0:
        raise ValueError("--max-records must be zero or a positive integer.")

    require_source(args.registry, args.source_id, args.license, args.repository, args.revision)

    from datasets import load_dataset

    dataset = load_dataset(
        args.repository,
        name=args.config,
        split=args.source_split,
        revision=args.revision,
        streaming=True,
        token=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    skipped = 0
    with args.output.open("w", encoding="utf-8") as stream:
        for row in dataset:
            text = row.get(args.text_column)
            if not isinstance(text, str) or len(text.strip()) < 40:
                skipped += 1
                continue
            document_id = stable_document_id(
                args.source_id, args.revision, args.config or "", row, text
            )
            item = {
                "text": text.strip(),
                "metadata": quarantine_metadata(
                    args.source_id, document_id, args.license, args.language, args.domain, args.split
                ),
            }
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
            if args.max_records and count >= args.max_records:
                break

    report = {
        "repository": args.repository,
        "revision": args.revision,
        "source_id": args.source_id,
        "rows_quarantined": count,
        "rows_skipped": skipped,
        "output": str(args.output),
        "status": "quarantine_only_not_ready_for_training",
        "note": "Content/privacy review must set required flags before prepare_corpus can accept these records.",
    }
    report_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
