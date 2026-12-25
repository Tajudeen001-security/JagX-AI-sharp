# JagX 10B foundation-model training programme

This programme targets JagX's own approximately **10-billion-parameter** foundation model trained from random initialization. The independent production profile must run with third-party foundation-model routes disabled.

## Honest current status

- The proposed Llama-style architecture is calculated at **10,133,803,008 parameters**.
- The illustrative training target is exactly **202,676,060,160 tokens** (20 tokens per parameter for this configuration).
- No 10B training job has started; no 10B checkpoint or weights exist.
- The 11.5M-parameter GPT-2-style script `train_from_scratch.py` is a small pipeline smoke test only. It is not the 10B model or a useful general assistant.
- The connected Hugging Face account is Free/non-PRO. No Jobs are active, and prior paid Job attempts were rejected with HTTP 402 because the account needs a positive compute-credit balance.
- The full-scale corpus has not been collected. The source registry currently approves only project-authored material; third-party sources remain pending exact rights review.

## Architecture proposal

Machine-readable proposal: [configs/jagx-10b-proposal.json](configs/jagx-10b-proposal.json)

- Decoder family: Llama-style causal decoder.
- Hidden size: 4,096; 44 layers.
- Attention: 32 query heads and 8 key/value heads (GQA).
- MLP intermediate size: 14,336 using a gated SiLU/SwiGLU structure.
- Vocabulary target: 65,536; context proposal: 8,192 tokens.
- Untied token embeddings and language-model output head.
- BF16 training, sharded checkpoints, gradient checkpointing, FSDP full-shard, and memory-efficient PyTorch SDPA.

The parameter-count utility counts the embeddings, attention projections, gated MLP, RMSNorm parameters and untied output head. It is checked against the instantiated model inside the training script. Architecture/context/vocabulary and training efficiency still require profiling on the intended cluster before this proposal is frozen.

~~~bash
pip install -e ".[training,dev]"
python -m training.count_parameters
python -m training.estimate_compute --gpus 8 --peak-tflops 312 --efficiency 0.35 --hourly-cost-usd 20
~~~

## Corpus preparation and governance

Every pretraining JSONL record must contain:
- `text` and metadata for source ID, globally stable document ID, license, language, domain and split.
- Explicit content review, rights confirmation and privacy review.
- Explicit false values for personal-data, secret and missing-consent flags.
- A source approved in `training/data-sources.json`, with an allowlisted license that exactly matches the record.
- A document-level train/validation/test split.

The corpus preparer streams JSONL, verifies provenance, performs disk-backed exact-content deduplication, prevents the same source/document ID from crossing splits, records language/domain/license counts and writes output atomically only when all three splits pass.

~~~bash
python -m training.prepare_corpus \
  --input data/pretraining-candidate.jsonl \
  --output data/pretraining-accepted.jsonl \
  --manifest results/pretraining-manifest.json \
  --source-registry training/data-sources.json
~~~

The source registry intentionally contains no approved third-party corpora yet. Add each source only after reviewing its exact dataset and underlying-work terms, attribution, commercial-use rights, consent, privacy, and applicable law. A license allowlist is a screening tool, not legal advice. Do not train on private conversations, credentials, personal records or scraped material with unclear rights.

The seed corpus in `train_from_scratch.py` is not representative of the final corpus. Do not scale it by repeating arithmetic prompts or paraphrasing the same tiny dataset. Build broad, high-quality source-reviewed data across reasoning, STEM, programming, code repositories, cybersecurity, technical documentation, business, research, education, African languages, tool use and embodied AI.

## Build a new tokenizer

Only the accepted training split is used to learn the tokenizer. Validation/test data are excluded to avoid evaluation leakage.

~~~bash
python -m training.build_tokenizer \
  --input data/pretraining-accepted.jsonl \
  --output-dir artifacts/jagx-tokenizer \
  --vocab-size 65536 \
  --max-length 8192
~~~

The tokenizer script fails if the requested vocabulary cannot be produced from the available reviewed training material. Add appropriate data rather than silently changing the architecture vocabulary.

## Pack token streams

~~~bash
python -m training.pack_tokens \
  --input data/pretraining-accepted.jsonl \
  --tokenizer-dir artifacts/jagx-tokenizer \
  --output-dir artifacts/jagx-token-streams
~~~

This produces memory-mappable uint32 train/validation/test streams plus a manifest containing exact token counts and tokenizer hash. The trainer rejects streams packed with a different tokenizer.

## Distributed 10B pretraining

The experimental trainer requires Linux, CUDA, BF16-capable GPUs, and at least four GPUs by default. It creates the model from `LlamaConfig` with random weights; it does not call `from_pretrained()`.

A short **two-step distributed smoke run** is for checking FSDP wiring, token loading, checkpointing and Hub upload. It is not meaningful pretraining:

~~~bash
torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  --module training.pretrain_fsdp \
  --tokenizer-dir artifacts/jagx-tokenizer \
  --data-dir artifacts/jagx-token-streams \
  --output-dir artifacts/jagx-fsdp-smoke \
  --max-steps 2 \
  --save-steps 2 \
  --eval-steps 2
~~~

The full training run derives the optimizer-step count from the configured token budget, sequence length, batch size, gradient accumulation and distributed world size:

~~~bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  --module training.pretrain_fsdp \
  --tokenizer-dir artifacts/jagx-tokenizer \
  --data-dir artifacts/jagx-token-streams \
  --output-dir artifacts/jagx-10b-checkpoints \
  --hub-model-repo jagwax/JagX-10B-Base
~~~

Provide `HF_TOKEN` through the execution environment's secret manager, never as a command-line literal or committed file. The script checks that the token exists before starting an upload-enabled run. It also checks GPU count, BF16 support, parameter count, tokenizer hash, split files and available training tokens. It refuses to silently repeat a dataset; `--allow-repeat-data` exists only for explicitly justified experiments and should not be used for final pretraining.

This is an experimental FSDP trainer, not yet validated on a real multi-GPU cluster. Confirm Transformers/Accelerate versions, FSDP behavior, SDPA kernel selection, memory, throughput and restart/save/load on a funded cluster using the short smoke run before a long pretraining job.

## Post-training and JagX capabilities

After base pretraining, run separate measured stages for instruction following, reasoning/math, software engineering, multilingual/African language quality, tool use, safety, and preference optimization. Train or build separately evaluated JagX-owned vision, speech/audio, video, spatial/perception, VLA/robotics, embedding and media-generation components. A 10B text model does not automatically acquire those modalities.

Tool execution and physical robot control must stay behind deterministic authorization and safety layers. The model is never the sole controller for vehicles, robots or industrial machinery.

See [COMPUTE-BUDGET.md](COMPUTE-BUDGET.md) and [../docs/COMPUTE-ACCESS-PLAN.md](../docs/COMPUTE-ACCESS-PLAN.md) before reserving hardware.
