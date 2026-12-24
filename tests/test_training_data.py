import json

import pytest

from scripts.validate_training_data import validate_record


def valid_record():
    return {
        "messages": [
            {"role": "user", "content": "Explain voltage."},
            {"role": "assistant", "content": "Voltage is potential difference."},
        ],
        "metadata": {
            "source_id": "authored-001",
            "license": "CC0-1.0",
            "language": "en",
            "split": "train",
            "reviewed": True,
        },
    }


def test_valid_training_record_returns_hash_and_split():
    digest, split = validate_record(valid_record(), 1)
    assert len(digest) == 64
    assert split == "train"


def test_unreviewed_record_is_rejected():
    record = valid_record()
    record["metadata"]["reviewed"] = False
    with pytest.raises(ValueError, match="not been reviewed"):
        validate_record(record, 2)


def test_personal_data_flag_is_rejected():
    record = valid_record()
    record["metadata"]["contains_personal_data"] = True
    with pytest.raises(ValueError, match="privacy/consent"):
        validate_record(record, 3)


def test_incomplete_turn_sequence_is_rejected():
    record = valid_record()
    record["messages"].append({"role": "user", "content": "Another question"})
    with pytest.raises(ValueError, match="end with assistant"):
        validate_record(record, 4)
