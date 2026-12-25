"""Build a fresh BPE tokenizer from accepted train-split text only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from collections.abc import Iterator


def train_texts(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("metadata", {}).get("split") == "train":
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"line {number}: empty train text")
                yield text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/jagx-tokenizer"))
    parser.add_argument("--vocab-size", type=int, default=65536)
    parser.add_argument("--max-length", type=int, default=8192)
    args = parser.parse_args()

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(models.BPE(unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    count = 0

    def stream() -> Iterator[str]:
        nonlocal count
        for text in train_texts(args.input):
            count += 1
            yield text

    raw.train_from_iterator(
        stream(),
        trainer=trainers.BpeTrainer(
            vocab_size=args.vocab_size,
            min_frequency=2,
            special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    actual_vocab = raw.get_vocab_size(with_added_tokens=True)
    if actual_vocab != args.vocab_size:
        raise RuntimeError(
            f"Tokenizer produced {actual_vocab} tokens; expected {args.vocab_size}."
        )
    if count == 0:
        raise RuntimeError("No train-split text was found.")

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="[PAD]",
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    tokenizer.model_max_length = args.max_length
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(args.output_dir)
    token_path = args.output_dir / "tokenizer.json"
    manifest = {
        "train_records": count,
        "vocabulary_size": len(tokenizer),
        "max_length": args.max_length,
        "trained_from_scratch": True,
        "validation_and_test_excluded": True,
        "tokenizer_sha256": hashlib.sha256(token_path.read_bytes()).hexdigest(),
    }
    (args.output_dir / "tokenizer_training_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
