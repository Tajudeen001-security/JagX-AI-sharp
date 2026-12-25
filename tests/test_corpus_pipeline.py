import json
import sys
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.count_parameters import count_parameters
from training.estimate_compute import estimate
from training.ingest_hf_text import quarantine_metadata, require_source, stable_document_id
from training.pack_tokens import pack_corpus
from training.preflight import check_training_artifacts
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


def write_registry(path: Path):
    path.write_text(json.dumps({
        "policy": {"allowed_licenses": ["custom-jagx"]},
        "sources": [{"source_id": "jagx-original", "license": "custom-jagx", "status": "approved"}],
    }), encoding="utf-8")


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
    write_registry(registry_path)
    input_path = tmp_path / "input.jsonl"
    rows = [row("same-doc", "train"), row("same-doc", "validation"), row("heldout", "test")]
    input_path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
    output = tmp_path / "accepted.jsonl"
    report = prepare_corpus(input_path, output, tmp_path / "manifest.json", registry_path)
    assert report["ready_for_training"] is False
    assert not output.exists()
    assert any("appears in both" in error for error in report["validation_errors"])


def test_corpus_duplicate_content_is_rejected(tmp_path: Path):
    registry_path = tmp_path / "sources.json"
    write_registry(registry_path)
    input_path = tmp_path / "input.jsonl"
    shared = "This exact reviewed paragraph must never appear in two corpus splits or documents."
    rows = [row("a", "train", shared), row("b", "validation", shared), row("c", "test")]
    input_path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
    report = prepare_corpus(
        input_path, tmp_path / "accepted.jsonl", tmp_path / "manifest.json", registry_path
    )
    assert report["ready_for_training"] is False
    assert any("duplicate content" in error for error in report["validation_errors"])


def test_valid_three_way_corpus_writes_output_and_manifest(tmp_path: Path):
    registry_path = tmp_path / "sources.json"
    write_registry(registry_path)
    input_path = tmp_path / "input.jsonl"
    rows = [row("train-doc", "train"), row("valid-doc", "validation"), row("test-doc", "test")]
    input_path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
    output = tmp_path / "accepted.jsonl"
    manifest_path = tmp_path / "manifest.json"
    report = prepare_corpus(input_path, output, manifest_path, registry_path)
    assert report["ready_for_training"] is True
    assert output.exists()
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["unique_records"] == 3


def test_corpus_requires_all_three_splits(tmp_path: Path):
    registry_path = tmp_path / "sources.json"
    write_registry(registry_path)
    input_path = tmp_path / "input.jsonl"
    rows = [row("train-doc", "train"), row("valid-doc", "validation")]
    input_path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
    report = prepare_corpus(
        input_path, tmp_path / "accepted.jsonl", tmp_path / "manifest.json", registry_path
    )
    assert report["ready_for_training"] is False


def test_10b_architecture_parameter_count():
    config = json.loads(
        Path("training/configs/jagx-10b-proposal.json").read_text(encoding="utf-8")
    )
    result = count_parameters(config)
    assert result["total_parameters"] == 10_133_803_008
    assert config["training"]["target_tokens"] == result["total_parameters"] * 20
    assert (
        config["parameter_estimate"]["expected_min"]
        <= result["total_parameters"]
        <= config["parameter_estimate"]["expected_max"]
    )


def test_compute_estimate_matches_exact_10b_configuration():
    config = json.loads(
        Path("training/configs/jagx-10b-proposal.json").read_text(encoding="utf-8")
    )
    parameters = count_parameters(config)["total_parameters"]
    token_count = config["training"]["target_tokens"]
    result = estimate(parameters, token_count, 8, 312, 0.5, 20)
    assert result["tokens_per_parameter"] == 20
    assert round(result["estimated_wall_clock_days"]) == 114
    assert 54_000 < result["estimated_compute_cost_usd"] < 55_000


def test_hf_dataset_ingestion_rejects_pending_source(tmp_path: Path):
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps({
        "sources": [],
        "pending_source_candidates": [{
            "source_id": "candidate",
            "repository": "owner/dataset",
            "license": "cc-by-4.0",
            "status": "pending",
        }],
    }), encoding="utf-8")
    with pytest.raises(KeyError, match="absent from approved registry"):
        require_source(registry_path, "candidate", "cc-by-4.0", "owner/dataset", "a" * 40)


def test_hf_dataset_ingestion_requires_exact_repository_and_license(tmp_path: Path):
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps({
        "sources": [{
            "source_id": "approved",
            "repository": "owner/dataset",
            "license": "cc-by-4.0",
            "approved_revisions": ["a" * 40],
            "status": "approved",
        }],
    }), encoding="utf-8")
    require_source(registry_path, "approved", "cc-by-4.0", "owner/dataset", "a" * 40)
    with pytest.raises(PermissionError, match="revision is not explicitly approved"):
        require_source(registry_path, "approved", "cc-by-4.0", "owner/dataset", "b" * 40)
    with pytest.raises(ValueError, match="license does not match"):
        require_source(registry_path, "approved", "mit", "owner/dataset", "a" * 40)
    with pytest.raises(ValueError, match="repository does not match"):
        require_source(registry_path, "approved", "cc-by-4.0", "owner/other", "a" * 40)


def test_hf_ingestion_document_ids_are_revision_pinned_and_split_independent():
    row_data = {"id": "doc-123"}
    first = stable_document_id("source", "a" * 40, "yor", row_data, "text")
    repeat = stable_document_id("source", "a" * 40, "yor", row_data, "text")
    changed = stable_document_id("source", "b" * 40, "yor", row_data, "text")
    assert first == repeat
    assert first != changed


def test_hf_ingestion_records_remain_quarantined():
    metadata = quarantine_metadata(
        "source", "doc", "cc-by-4.0", "yo", "speech", "train"
    )
    assert metadata["rights_confirmed"] is False
    assert metadata["reviewed"] is False
    assert metadata["privacy_reviewed"] is False
    assert metadata["contains_personal_data"] is None
    assert metadata["contains_secrets"] is None
    assert metadata["consent_missing"] is None
    with pytest.raises(ValueError, match="reviewed must be true"):
        validate_record({"text": "A sufficiently long sample text for quarantine review testing.", "metadata": metadata}, 1,
                        {"source": {"source_id": "source", "license": "cc-by-4.0", "status": "approved"}},
                        {"cc-by-4.0"})


def write_preflight_artifacts(tmp_path: Path, target_tokens: int = 4):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "training/configs/jagx-10b-proposal.json").read_text(encoding="utf-8"))
    config["training"]["target_tokens"] = target_tokens
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    tokenizer_json = tokenizer_dir / "tokenizer.json"
    tokenizer_json.write_text('{"test":"tokenizer"}', encoding="utf-8")
    import hashlib
    token_hash = hashlib.sha256(tokenizer_json.read_bytes()).hexdigest()
    (tokenizer_dir / "tokenizer_training_manifest.json").write_text(json.dumps({
        "train_records": 1,
        "vocabulary_size": 65536,
        "max_length": 8192,
        "trained_from_scratch": True,
        "validation_and_test_excluded": True,
        "tokenizer_sha256": token_hash,
    }), encoding="utf-8")

    data_dir = tmp_path / "streams"
    data_dir.mkdir()
    files = {}
    for split in ("train", "validation", "test"):
        path = data_dir / f"{split}.bin"
        path.write_bytes(b"\x01\x00" * 4)
        files[split] = {"path": path.name, "bytes": path.stat().st_size, "documents": 1, "tokens": 4}
    (data_dir / "packing_manifest.json").write_text(json.dumps({
        "tokenizer_sha256": token_hash,
        "vocabulary_size": 65536,
        "dtype": "uint16_le",
        "files": files,
    }), encoding="utf-8")

    corpus_manifest = tmp_path / "corpus-manifest.json"
    corpus_manifest.write_text(json.dumps({
        "unique_records": 3,
        "split_counts": {"train": 1, "validation": 1, "test": 1},
        "validation_errors": [],
        "ready_for_training": True,
    }), encoding="utf-8")
    return config_path, tokenizer_dir, data_dir, corpus_manifest


def test_cpu_preflight_accepts_matching_training_artifacts(tmp_path: Path):
    paths = write_preflight_artifacts(tmp_path, target_tokens=4)
    result = check_training_artifacts(*paths)
    assert result["parameter_count"] == 10_133_803_008
    assert result["status"].startswith("artifacts_preflight_passed")
    assert result["production_ready"] is False


def test_cpu_preflight_rejects_short_training_stream(tmp_path: Path):
    paths = write_preflight_artifacts(tmp_path, target_tokens=5)
    with pytest.raises(ValueError, match="refusing to repeat data silently"):
        check_training_artifacts(*paths)


def test_cpu_preflight_rejects_tokenizer_hash_mismatch(tmp_path: Path):
    paths = list(write_preflight_artifacts(tmp_path, target_tokens=4))
    manifest_path = paths[2] / "packing_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tokenizer_sha256"] = "bad"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="different tokenizer"):
        check_training_artifacts(*paths)



def test_token_packer_writes_little_endian_uint16_streams(tmp_path: Path, monkeypatch):
    class FakeTokenizer:
        bos_token_id = 1
        eos_token_id = 2

        def __len__(self):
            return 65536

        def encode(self, text, add_special_tokens=False):
            return [10, 20]

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, local_files_only=True):
            return FakeTokenizer()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=FakeAutoTokenizer))
    input_path = tmp_path / "accepted.jsonl"
    rows = [
        {"text": f"sample {split}", "metadata": {"split": split}}
        for split in ("train", "validation", "test")
    ]
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.json").write_text("fake tokenizer", encoding="utf-8")

    output_dir = tmp_path / "packed"
    report = pack_corpus(input_path, tokenizer_dir, output_dir)
    assert report["dtype"] == "uint16_le"
    for split in ("train", "validation", "test"):
        file_info = report["files"][split]
        assert file_info["tokens"] == 4
        assert file_info["bytes"] == 8
        assert (output_dir / file_info["path"]).stat().st_size == 8
        values = array("H")
        with (output_dir / file_info["path"]).open("rb") as stream:
            values.fromfile(stream, 4)
        assert list(values) == [1, 10, 20, 2]
