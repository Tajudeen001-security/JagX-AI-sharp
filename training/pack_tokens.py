"""Pack accepted corpus text into train/validation/test uint32 token streams."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from array import array
from pathlib import Path
from typing import Any

SPLITS = ("train", "validation", "test")
FLUSH_TOKENS = 1_000_000


def pack_corpus(input_path: Path, tokenizer_dir: Path, output_dir: Path) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define BOS and EOS.")
    if array("H").itemsize != 2:
        raise RuntimeError("Expected a two-byte unsigned integer type.")
    if sys.byteorder != "little":
        raise RuntimeError("Token packing requires a little-endian host.")

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = {split: output_dir / f"{split}.bin.tmp" for split in SPLITS}
    final = {split: output_dir / f"{split}.bin" for split in SPLITS}
    buffers = {split: array("H") for split in SPLITS}
    counts = {split: {"documents": 0, "tokens": 0} for split in SPLITS}
    handles = {split: temporary[split].open("wb") for split in SPLITS}

    def flush(split: str) -> None:
        if buffers[split]:
            buffers[split].tofile(handles[split])
            buffers[split] = array("H")

    try:
        with input_path.open("r", encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                metadata = row.get("metadata", {})
                split, text = metadata.get("split"), row.get("text")
                if split not in SPLITS or not isinstance(text, str) or not text.strip():
                    raise ValueError(f"line {number}: invalid split or text")
                ids = [tokenizer.bos_token_id]
                ids.extend(tokenizer.encode(text, add_special_tokens=False))
                ids.append(tokenizer.eos_token_id)
                if max(ids) >= len(tokenizer) or max(ids) > 65535:
                    raise ValueError(f"line {number}: token ID exceeds uint16/tokenizer range")
                buffers[split].extend(ids)
                counts[split]["documents"] += 1
                counts[split]["tokens"] += len(ids)
                if len(buffers[split]) >= FLUSH_TOKENS:
                    flush(split)
        for split in SPLITS:
            flush(split)
    except Exception:
        for handle in handles.values():
            handle.close()
        for path in temporary.values():
            path.unlink(missing_ok=True)
        raise
    else:
        for handle in handles.values():
            handle.close()

    if any(counts[split]["documents"] == 0 for split in SPLITS):
        for path in temporary.values():
            path.unlink(missing_ok=True)
        raise RuntimeError("All train, validation and test splits must contain documents.")
    for split in SPLITS:
        os.replace(temporary[split], final[split])

    tokenizer_hash = hashlib.sha256((tokenizer_dir / "tokenizer.json").read_bytes()).hexdigest()
    report = {
        "tokenizer_sha256": tokenizer_hash,
        "vocabulary_size": len(tokenizer),
        "dtype": "uint16_le",
        "files": {
            split: {
                "path": final[split].name,
                "bytes": final[split].stat().st_size,
                **counts[split],
            }
            for split in SPLITS
        },
        "note": "Token streams packed; no model training performed.",
    }
    (output_dir / "packing_manifest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/jagx-token-streams"))
    args = parser.parse_args()
    print(json.dumps(pack_corpus(args.input, args.tokenizer_dir, args.output_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
