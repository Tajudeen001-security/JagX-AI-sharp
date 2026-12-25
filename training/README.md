# JagX 10B foundation-model training programme

This programme targets JagX's own approximately **10-billion-parameter** foundation model trained from random initialization. The independent production profile must be able to run with third-party foundation-model routes disabled.

## Honest current status

- The 10B architecture is a calculated proposal at **10,133,803,008 parameters**, checked by `training/count_parameters.py`.
- No 10B training job has started and no 10B checkpoint or weights exist.
- The 11.5M-parameter GPT-2-style script `train_from_scratch.py` is a small pipeline smoke test only. It is not the 10B model and is not a useful assistant.
- The connected Hugging Face account is Free/non-PRO. No Hugging Face Jobs are currently active. Previously attempted paid Jobs were rejected with HTTP 402 because a positive compute-credit balance is required.
- The current full-scale data corpus has not yet been collected. The source registry presently admits only project-authored material; external datasets remain pending rights review.

## Architecture proposal

Machine-readable proposal: [configs/jagx-10b-proposal.json](configs/jagx-10b-proposal.json)

- Decoder family: Llama-style causal decoder.
- Hidden size: 4,096.
- Layers: 44.
- Attention: 32 query heads and 8 key/value heads (GQA).
- MLP intermediate size: 14,336 with SwiGLU.
- Vocabulary target: 65,536.
- Context proposal: 8,192 tokens.
- Untied token embeddings and LM head.
- BF16 training target, sharded checkpoints, gradient checkpointing, and FSDP/ZeRO-3-class distributed sharding.

The parameter-count estimator includes token embeddings, attention projections, MLP projections, RMSNorm parameters, final norm, and the untied LM head. The proposal is not frozen until the exact implementation is instantiated and checked. Context length, tokenizer, sequence packing, architecture and parameter count require benchmarking before the full run.

Check it:

~~~bash
python training/count_parameters.py
~~~

## Corpus policy and quality gates

Before training, every pretraining row must contain:
- `text` and metadata for source ID, document ID, license, language, domain and split.
- Explicit content review, rights confirmation and privacy review.
- Explicit false values for personal-data, secret and missing-consent flags.
- A source registered as approved in `training/data-sources.json`, with an allowlisted license matching the record.
- A stable document-level train/validation/test split.

The corpus preparer streams JSONL, verifies provenance, deduplicates exact text with a disk-backed SQLite index, prevents a document from crossing splits, records language/domain/license counts and writes output atomically only when all three splits pass.

~~~bash
python training/prepare_corpus.py \
  --input data/pretraining-candidate.jsonl \
  --output data/pretraining-accepted.jsonl \
  --manifest results/pretraining-manifest.json \
  --source-registry training/data-sources.json
~~~

The file `training/data-sources.json` intentionally contains no approved third-party corpora yet. Add a source only after verifying its exact dataset and underlying-work terms, attribution, commercial-use rights, consent, privacy, and relevant law. A license allowlist is a screening tool, not legal advice. Do not train on private conversations, secrets, personal records or scraped data with unclear rights.

The smoke corpus currently authored in `train_from_scratch.py` is not representative of the final corpus. It must not be scaled by simply generating more repetitive examples.

## Training stages

1. Build a diverse, licensed corpus and isolate independent validation and test sets.
2. Build a tokenizer from the accepted training split only; record vocabulary coverage and language distribution.
3. Implement and test the exact architecture from random initialization.
4. Benchmark data throughput, sequence packing, memory, GPU utilization, sustained tokens/second and checkpoint recovery on the target cluster.
5. Validate FSDP/ZeRO sharding, mixed precision, gradient checkpointing, optimizer state sharding, restart recovery and experiment tracking.
6. Pretrain the full 10B base model using the secured token budget and funded multi-GPU compute.
7. Run separate instruction, reasoning/math, coding/software-engineering, multilingual, tool-use, safety and preference-optimization stages.
8. Build JagX-owned vision, speech/audio, video, spatial/perception, VLA/robotics, embedding and generation components. These are distinct systems; a text-only checkpoint does not automatically acquire them.
9. Integrate tools and persistent agents behind deterministic authorization, audit and safety layers.
10. Run held-out evaluations, red-team tests and human review before deployment.

## Compute estimate tool

Use the machine-readable model proposal and explicit hardware assumptions:

~~~bash
python training/estimate_compute.py \
  --gpus 8 \
  --peak-tflops 312 \
  --efficiency 0.35 \
  --hourly-cost-usd 20
~~~

This is a compute-only estimate. Replace the peak throughput, efficiency, GPU count and live hourly rate with measured provider values. The formula is approximately `6 × parameters × training_tokens`; it is not a performance guarantee.

## First smoke test (not the 10B model)

The existing small-run script is for verifying random initialization, tokenization, loss calculation and Hub upload mechanics only. It uses an 80-step setting on one T4 and a synthetic JagX-authored seed curriculum. Do not use it as the final training recipe or claim its output is the 10B model.

Never commit a Hugging Face token to GitHub. Do not launch paid hardware without a visible approved budget and positive compute credits.
