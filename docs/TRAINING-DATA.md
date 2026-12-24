# JagX fine-tuning data format and governance

The data pipeline accepts curated JSONL conversations. Each line must be an object with:

~~~json
{
  "messages": [
    {"role": "user", "content": "Explain the difference between voltage and current."},
    {"role": "assistant", "content": "Voltage is electrical potential difference..."}
  ],
  "metadata": {
    "source_id": "public-dataset-or-internal-authored-id",
    "license": "license-identifier",
    "language": "en",
    "split": "train",
    "reviewed": true
  }
}
~~~

Allowed roles are user and assistant. Do not put hidden chain-of-thought, passwords, private keys, personal records, scraped private messages, or unconsented user uploads in the training set. Keep system prompts out of the examples.

The validator rejects:
- missing source, license, language, split or review metadata;
- examples not marked reviewed;
- private/personal data flags;
- unsupported roles and malformed message sequences;
- exact duplicate conversations.

## Candidate public corpora

- `Sayari-ai/AfricanLanguagesCorpusfinal_v1` declares CC-BY-SA-4.0. Review attribution, ShareAlike and model-weight obligations with counsel before use.
- `google/WaxalNLP` includes multiple component licenses (CC-BY-4.0 and CC-BY-SA-4.0). Inspect individual configurations before use.
- `VelkroLM/african-languages-corpus` declares CC0 but is derived from HPLT web-corpus shards. The upstream source terms and provenance must be reviewed; do not treat the mirror's declared license as a blanket clearance.
- The African Languages Lab `multi-open` dataset currently requires gated access for this account. Do not bypass the gate.

No candidate corpus has been copied into this repository or used for training. The dataset manifest is a review queue, not an assertion that rights are cleared.

## Split policy

Create train, validation and held-out test splits by source/document, not by random line, to reduce leakage. Preserve source IDs and hashes. Keep the public benchmark and final blind evaluation examples out of training.
