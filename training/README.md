# JagX 10B foundation-model training programme

This programme targets JagX's own approximately **10-billion-parameter** foundation model trained from random initialization. The independent production profile must run with third-party foundation-model routes disabled.

## Honest current status

- The proposed Llama-style architecture is calculated at **10,133,803,008 parameters**.
- The illustrative training target is exactly **202,676,060,160 tokens** (20 tokens per parameter for this configuration).
- No 10B training job has started; no 10B checkpoint or weights exist.
- The 11.5M-parameter GPT-2-style script `train_from_scratch.py` is a small pipeline smoke test only. It is not the 10B model or a useful general assistant.
- The connected Hugging Face account is Free/non-PRO. No Jobs are active, and prior paid Job attempts were rejected with HTTP 402 because the account needs a positive compute-credit balance.
- The full-scale corpus has not been collected. The registry approves GSM8K and MBPP only for the narrow maths/Python prototype, at exact pinned revisions and split scopes; broader third-party corpora remain pending rights and provenance review.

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

The source registry contains limited-scope approvals for GSM8K and MBPP used by the prototype; those approvals do not automatically extend to the 10B base corpus or other revisions/splits. Add further sources only after reviewing exact dataset and underlying-work terms, attribution, commercial-use rights, consent, privacy, and applicable law. A license allowlist is a screening tool, not legal advice. Do not train on private conversations, credentials, personal records or scraped material with unclear rights.

The seed corpus in `train_from_scratch.py` is not representative of the final corpus. Do not scale it by repeating arithmetic prompts or paraphrasing the same tiny dataset. Build broad, high-quality source-reviewed data across reasoning, STEM, programming, code repositories, cybersecurity, technical documentation, business, research, education, African languages, tool use and embodied AI.

## Ingest a pinned Hugging Face text dataset

Only a repository added to the approved `sources` list in `training/data-sources.json` can be ingested. Candidate datasets listed under `pending_source_candidates` are deliberately blocked. Pin a full 40-character dataset commit SHA and use a known text column:

~~~bash
python -m training.ingest_hf_text \
  --repository owner/dataset \
  --revision <40-character-commit-sha> \
  --source-id <approved-source-id> \
  --license <exact-approved-license> \
  --config <dataset-config> \
  --source-split train \
  --split train \
  --text-column text \
  --language en \
  --domain general \
  --output quarantine/source-train.jsonl
~~~

The ingester streams rather than downloading the entire dataset into RAM. It writes records into quarantine: content review and privacy flags remain unresolved, so `prepare_corpus` will reject the output until those reviews are completed. Do not set review flags to true merely to make a job run.

See [DATASET-SOURCING-PLAN.md](DATASET-SOURCING-PLAN.md) for inspected candidates, dataset-card licenses, usage restrictions and why every third-party source is still pending.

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

This produces memory-mappable little-endian uint16 train/validation/test streams plus a manifest containing exact token counts and tokenizer hash. Since the vocabulary has 65,536 entries, IDs 0–65,535 fit in 16 bits, halving storage and disk bandwidth compared with uint32. The trainer rejects streams packed with a different tokenizer.

## CPU-only artifact preflight (run before reserving GPUs)

After corpus preparation, tokenizer creation and token packing, verify all manifests and files without a GPU:

~~~bash
python -m training.preflight \
  --config training/configs/jagx-10b-proposal.json \
  --tokenizer-dir artifacts/jagx-tokenizer \
  --data-dir artifacts/jagx-token-streams \
  --corpus-manifest results/pretraining-manifest.json \
  --report results/training-preflight.json
~~~

This checks the exact parameter count, approved corpus manifest, three-way document counts, tokenizer hash/vocabulary, uint16 stream sizes and complete training token budget. A passing report means only that the data artifacts match; a multi-GPU hardware smoke test, throughput profile, checkpoint/restart validation and independent review are still mandatory.

## First completed zero-cost seed run

On 25 December 2026, the public GitHub Actions CPU workflow completed 80 steps from random initialization, with no pretrained model weights and no Hub upload. It trained an 11,532,288-parameter GPT-2-style seed model in 23.09 seconds using 2,248 JagX-authored training examples and 196 validation examples. The recorded evaluation loss was 1.83046 (validation perplexity 6.23673). This is a smoke-test result on a small synthetic/authored corpus and is not a measure of broad intelligence, production quality or 10B training.

- [Run log and status](https://github.com/Tajudeen001-security/JagX-AI-sharp/actions/runs/51762482364)
- [Download the 42.8 MB checkpoint artifact](https://github.com/Tajudeen001-security/JagX-AI-sharp/actions/runs/51762482364/artifacts/17839801131)
- Machine-readable report: [results/2026-12-25-seed-cpu.json](results/2026-12-25-seed-cpu.json)

The GitHub artifact expires on 1 January 2027. Download it before then if you need a local copy. It was not uploaded to the Hugging Face model repository.

## JagX reasoning and coding prototype (new Kaggle stage)

The Kaggle notebook now runs `training/train_reasoning_seed.py`, a larger approximately **30M-parameter** GPT-2-style decoder initialized entirely from random weights. It is a targeted supervised experiment, not the 10B base model.

The training mix is limited to:
- **GSM8K main/train**, pinned to revision `740312add88f781978c0658806c59bc2815b9866` (MIT), plus a deterministic 5% holdout of that training split for validation.
- **MBPP full/train**, pinned to revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c` (CC BY 4.0), with its official validation split used only for validation.
- JagX-authored seed examples, deterministically split 92/8 between training and validation.

The trainer checks each source against `training/data-sources.json` before loading. It learns a tokenizer from the training split only, masks user/prompt tokens from the loss, and computes loss on assistant answers. To prevent the larger maths set from overwhelming the small Python set, weighted sampling targets 55% GSM8K, 15% MBPP, and 30% JagX-authored examples; the actual mix is recorded in each run manifest. It does not load pretrained weights, use teacher-model outputs, or ingest the official GSM8K/MBPP test splits.

The notebook runs 1,000 optimizer steps by default and then scores 100 examples from the untouched GSM8K `main/test` split. This score is a narrow diagnostic, not a general intelligence benchmark. The MBPP test split is also kept untouched; generated Python is not executed inside the Kaggle notebook.

Run directly on Kaggle with the supplied notebook:
- [Reasoning/coding trainer](train_reasoning_seed.py)
- [Held-out maths evaluation](evaluate_reasoning_seed.py)
- [Prompt masking and answer parser](reasoning_data.py)
- [Pinned dataset provenance](data-sources.json)

A successful run still does not produce a broadly capable assistant. The corpus is tiny compared with a foundation-model pretraining corpus, the model is small, and GSM8K/MBPP cover only elementary multi-step maths and entry-level Python. Use the report to decide what to expand next; do not infer intelligence from lower training loss alone.

## Run the free Kaggle seed experiment

The importable Kaggle notebook is [JagX-Seed-Kaggle-GPU.ipynb](kaggle/JagX-Seed-Kaggle-GPU.ipynb). It uses Kaggle's free P100 GPU where available, runs a bounded 11.5M-parameter random-initialization smoke test, saves locally, and does not require HF_TOKEN or upload credentials. The notebook has not been executed on a connected Kaggle account yet. This is **not** 10B training and does not produce a production assistant. To connect its source and send run reports back to the GitHub repository for ChatGPT inspection, follow [Kaggle-to-ChatGPT connection guide](../docs/KAGGLE-CHATGPT-CONNECTION.md).

See [Zero-Budget Compute Access](../docs/ZERO-BUDGET-COMPUTE-ACCESS.md) and the [Research Compute Concept Note](../docs/RESEARCH-COMPUTE-CONCEPT-NOTE.md) for Kaggle, AISCA, AI Fund, AWS and Google research routes.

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

### Persistent checkpoints across separate HF Jobs

A private Hugging Face bucket has been created for checkpoint persistence: [JagX-10B-Training-Checkpoints](https://huggingface.co/buckets/jagwax/JagX-10B-Training-Checkpoints). It is currently empty.

Mount that bucket read-write in each training Job at `/training-outputs`, then use a stable run directory, for example:

~~~bash
--output-dir /training-outputs/jagx-10b-run
~~~

When a Job reaches its time limit or is preempted, the next Job should mount the same bucket, use the same config/tokenizer/data, and add `--resume-latest`. The trainer finds the greatest `checkpoint-{step}` directory and resumes optimizer/scheduler state, not just model weights. Keep `max_steps` set to the total target step count; do not change the architecture, tokenizer or training data between resumed attempts without creating a new run.

Example Job volume:
`hf://buckets/jagwax/JagX-10B-Training-Checkpoints:/training-outputs`

Hugging Face Jobs support mounted read-write buckets and per-job timeouts; a checkpoint bucket is the documented pattern for long-running training jobs. The actual free-account storage allowance is only 100 GB private storage. The 202.676B-token training stream alone requires about 405.4 GB as uint16, before validation/test streams, raw data and checkpoints. Therefore the current Free account cannot hold the complete corpus privately. Secure a storage grant/partner bucket or an approved storage budget before uploading large shards. The bucket being created does not mean that capacity has been funded.

## Post-training and JagX capabilities

After base pretraining, run separate measured stages for instruction following, reasoning/math, software engineering, multilingual/African language quality, tool use, safety, and preference optimization. Train or build separately evaluated JagX-owned vision, speech/audio, video, spatial/perception, VLA/robotics, embedding and media-generation components. A 10B text model does not automatically acquire those modalities.

Tool execution and physical robot control must stay behind deterministic authorization and safety layers. The model is never the sole controller for vehicles, robots or industrial machinery.

See [COMPUTE-BUDGET.md](COMPUTE-BUDGET.md) and [../docs/COMPUTE-ACCESS-PLAN.md](../docs/COMPUTE-ACCESS-PLAN.md) before reserving hardware. The exact volume layout, distributed smoke test, and checkpoint-resume commands are in [HF-JOBS-RUNBOOK.md](HF-JOBS-RUNBOOK.md).
