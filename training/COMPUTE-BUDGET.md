# JagX training compute and budget

Last reviewed: 2026-12-25. Hugging Face hardware prices and availability below were read from its live Jobs catalog during this session; they can change and are not reservations.

## A. Current blockers

- Hugging Face Jobs require a positive compute-credit balance. Jobs bill by the minute when Starting or Running; build time is not billed.
- The connected account is Free/non-PRO, has no active Jobs, and previous Job attempts returned HTTP 402.
- The connected OAuth scope does not expose billing-write; the current balance could not be read through the available connection.
- No paid job was started in this session, and no compute spend was incurred.
- Hugging Face Community GPU grants are for eligible public Spaces and demos, not a free multi-GPU Jobs training allocation. They may help with a later demo but are not the 10B pretraining solution.

Official references:
- https://huggingface.co/docs/hub/jobs-pricing
- https://huggingface.co/docs/hub/spaces-gpus

## B. Small pipeline smoke test (not the 10B model)

The older `training/train_from_scratch.py` script:
- 6 decoder layers, hidden size 384, 6 attention heads.
- Vocabulary target 2,048 and sequence length 256.
- Approximately 11.5 million parameters.
- 80 optimizer steps on one T4-small at $0.40/hour.

A 20-minute maximum timeout would cap GPU charges at approximately **$0.134**, assuming the full timeout is billable. This tests only tokenization/training/checkpoint/upload mechanics. It is not a quality baseline for a 10B model.

A $5 top-up is more than sufficient for that small smoke test, but it is not a meaningful deposit towards the full 10B training. No top-up is required for the local CPU-based validation utilities.

## C. Exact 10B architecture and token plan

Machine-readable config: `training/configs/jagx-10b-proposal.json`.

- 44-layer Llama-style decoder, hidden size 4,096, intermediate size 14,336.
- 32 query heads, 8 key/value heads.
- 65,536 vocabulary, 8,192 token context, untied embeddings and output head.
- Exact parameter estimate: **10,133,803,008**.
- Illustrative token target: 20 tokens per parameter = **202,676,060,160 tokens**.
- Approximate dense-transformer compute using 6ND: **1.2323 × 10²² FLOPs**.

Twenty tokens per parameter is a planning heuristic, not a universal rule. The optimal token budget depends on data quality, objective, architecture, compute and evaluation results.

## C.1 Storage requirements and current Hub limit

The packed token stream uses little-endian uint16 IDs, because a 65,536-entry vocabulary has IDs 0–65,535. For the exact 202,676,060,160-token training target:

- Training split alone: 405,352,120,320 bytes (about 405.4 GB decimal / 377.5 GiB).
- Validation/test streams are additional.
- BF16 model weights alone: about 20.3 GB, excluding optimizer state and training checkpoints.
- Optimizer state, sharded checkpoints, logs, raw/source documents and multiple rolling checkpoints require substantial additional capacity.

Hugging Face's current Free account private-storage allowance is 100 GB. The proposed training token stream alone exceeds it by roughly four times. Do not try to upload the complete dataset to the existing private model/dataset repositories or checkpoint bucket on the Free plan. Arrange an approved storage grant, research partner storage or an explicitly approved storage budget first. Public storage is not a workaround unless the entire dataset is legitimately redistributable and the Hub accepts its scale.

A private checkpoint bucket has been created but is empty: https://huggingface.co/buckets/jagwax/JagX-10B-Training-Checkpoints. Buckets are intended for mutable training outputs and can be mounted read-write in Jobs, but stored bytes are subject to storage limits/pricing. The bucket's existence is not proof of funded storage capacity.

## D. Current HF Jobs GPU catalogue

| Flavor | GPU memory | Cluster hourly price | Availability at check |
|---|---:|---:|---|
| 4 × A100 | 320 GB | $10.00 | available |
| 8 × A100 | 640 GB | $20.00 | low |
| 8 × RTX PRO 6000 | 768 GB | $22.00 | available |
| 8 × H200 | 1,128 GB | $40.00 | available |
| 4 × L4 | 96 GB | $3.80 | available |

These hardware configurations are not interchangeable. A100 FLOP assumptions cannot be copied to H200 or RTX PRO without using their true hardware specifications and measuring the actual software stack. Availability can change while queueing and does not reserve an accelerator.

## E. Illustrative A100 compute-only scenario

Assumptions: 10,133,803,008 parameters; 202,676,060,160 tokens; approximately 6ND FLOPs; 312 BF16 TFLOP/s peak per A100; sustained efficiency is a scenario, not measured JagX throughput.

| Cluster | Assumed sustained efficiency | Estimated wall time | Compute-only cost |
|---|---:|---:|---:|
| 8 × A100, $20/hour | 50% | about 114 days | about $54,858 |
| 8 × A100, $20/hour | 35% | about 163 days | about $78,368 |
| 4 × A100, $10/hour | 50% | about 229 days | about $54,858 |
| 4 × A100, $10/hour | 35% | about 327 days | about $78,368 |

At 8 A100s, the assumed scenarios represent about 21,943–31,347 accelerator-hours. At 4 A100s, the same accelerator-hours take roughly twice as long and have similar compute-only spend at the listed rate.

These estimates assume sustained peak efficiency and near-linear scaling. They exclude storage, tokenization, data processing, networking overhead, failed runs, checkpoint restart costs, evaluation, post-training, specialist multimodal models, inference hosting, engineering and safety validation. Real costs can be materially higher. Run measured throughput and memory profiling before approving any long job.

## F. Funding status and routes

- **AISCA (AI Skills and Compute Africa):** its Cohort 4 compute-grant application deadline was 30 September 2026, so that application round has passed. Its current waitlist form remains visible and explicitly says it is a notification list, not a formal application. It includes Nigeria, an AI Innovator track, a Research Team track and a “Large — pre-training / large-scale (5,000+ GPU-hours)” compute-need category. Registering does not guarantee compute. Waitlist: https://form.jotform.com/261203278408050
- **SGCI / STISA-2034:** the Nigeria-participating multilateral AI and digital technologies call closed on 25 September 2026. It required a consortium of a lead institution and two to four co-applicant institutions across eligible countries. Do not treat it as open now. Monitor future calls: https://sgciafrica.org/funding/
- **AWS Cloud Credits for Research:** potential faculty/researcher-led route subject to the current eligibility rules and review. A student should not assume individual eligibility; investigate with an eligible faculty/research collaborator. The credit programme is not guaranteed and a $5,000-scale award would still be only partial support.
- **NVIDIA Academic Grant Program:** the current programme page says it is not accepting new applications. Monitor rather than treating it as an available grant.
- **Hugging Face Spaces grants:** may support public inference demos, not multi-GPU Jobs pretraining.

Full strategy and project sponsor request: [COMPUTE-ACCESS-PLAN.md](../docs/COMPUTE-ACCESS-PLAN.md) and [COMPUTE-SPONSOR-PACKET.md](../docs/COMPUTE-SPONSOR-PACKET.md).

## G. Release gates

1. Complete the corpus provenance audit, document deduplication, language/domain coverage and strict split isolation.
2. Verify tokenizer size, hash and token distribution.
3. Run 10B architecture instantiation and a short distributed smoke test on funded hardware.
4. Measure sustained tokens/second, memory, GPU utilization, interconnect, checkpoint time and restart recovery.
5. Secure the full budget and funded cluster before full pretraining.
6. Run post-training, modality-specific evaluation, red-team tests and human review.

No full training job has started. A model is not useful or safe just because it has 10B parameters or a falling loss curve.
