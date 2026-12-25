import json
from pathlib import Path

import pytest

from training.count_parameters import count_parameters
from training.estimate_compute import estimate
from training.prepare_corpus import prepare_corpus, validate_record


def registry():
    sources = {
        "jagx-original": {
            "source_id": "jagx-original",
            "license": "custom-jagx",
            "status": "approved",
        }
    }
    licenses = {"custom-jagx", "cc0-1.0", "cc-by-4.0", "mit", "apache-2.0"}
    return sources, licenses


def row(document_id: str, split: str, text: str | None = None):
    return {
        "text": text or f"This is a reviewed JagX training document with enough words for {document_id}.",
        "metadata": {
            "source_id": "jagx-original",
            "document_id": document_id,
            "license": "custom-jagx",
            "language": "en",
            "domain": "education",
            "split": split,
            "reviewed": True,
            "rights_confirmed": True,
            "privacy_reviewed": True,
            "contains_personal_data": False,
            "contains_secrets": False,
            "consent_missing": False,
        },
    }


def test_corpus_record_requires_reviewed_registry_source():
    sources, licenses = registry()
    assert validate_record(row("a", "train"), 1, sources, licenses)["split"] == "train"
    blocked = row("b", "train")
    blocked["metadata"]["reviewed"] = False
    with pytest.raises(ValueError, match="reviewed must be true"):
        validate_record(blocked, 2, sources, licenses)


def test_corpus_record_rejects_non_allowlisted_license():
    sources, licenses = registry()
    bad = row("b", "train")
    bad["metadata"]["license"] = "unknown-license"
    with pytest.raises(ValueError, match="match the source registry"):
        validate_record(bad, 2, sources, licenses)


def test_corpus_record_rejects_personal_data():
    sources, licenses = registry()
    bad = row("b", "train")
    bad["metadata"]["contains_personal_data"] = True
    with pytest.raises(ValueError, match="contains_personal_data"):
        validate_record(bad, 2, sources, licenses)


def test_corpus_split_leakage_fails_atomically(tmp_path: Path):
    registry_path = tmp_path / "sources.json"
    registry_path.write_text(json.dumps({
        "policy": {"allowed_licenses": ["custom-jagx"]},
        "sources": [{"source_id": "jagx-original", "license": "custom-jagx", "status": "approved"}],
    }), encoding="utf-8")
    input_path = tmp_path / "input.jsonl"
    rows = [row("same-doc", "train"), row("same-doc", "validation"), row("heldout", "test")]
    input_path.write_text("".join(json.dumps(item) + "\\n" for item in rows), encoding="utf-8")
    output = tmp_path / "accepted.jsonl"
    report = prepare_corpus(input_path, output, tmp_path / "manifest.json", registry_path)
    assert report["ready_for_training"] is False
    assert not output.exists()
    assert any("appears in both" in error for error in report["validation_errors"])


def test_corpus_requires_all_three_splits(tmp_path: Path):
    registry_path = tmp_path / "sources.json"
    registry_path.write_text(json.dumps({
        "policy": {"allowed_licenses": ["custom-jagx"]},
        "sources": [{"source_id": "jagx-original", "license": "custom-jagx", "status": "approved"}],
    }), encoding="utf-8")
    input_path = tmp_path / "input.jsonl"
    rows = [row("train-doc", "train"), row("valid-doc", "validation")]
    input_path.write_text("".join(json.dumps(item) + "\\n" for item in rows), encoding="utf-8")
    report = prepare_corpus(input_path, tmp_path / "accepted.jsonl", tmp_path / "manifest.json", registry_path)
    assert report["ready_for_training"] is False


def test_10b_architecture_parameter_count():
    config = json.loads(Path("training/configs/jagx-10b-proposal.json").read_text(encoding="utf-8"))
    result = count_parameters(config)
    assert result["total_parameters"] == 10_133_803_008
    assert config["parameter_estimate"]["expected_min"] <= result["total_parameters"] <= config["parameter_estimate"]["expected_max"]


def test_compute_estimate_is_assumption_based():
    result = estimate(10_000_000_000, 200_000_000_000, 8, 312, 0.5, 20)
    assert result["tokens_per_parameter"] == 20
    assert round(result["estimated_wall_clock_days"]) == 111
    assert 53_000 < result["estimated_compute_cost_usd"] < 54_000
