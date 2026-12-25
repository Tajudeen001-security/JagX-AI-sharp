# JagX training compute and budget

Last reviewed: 2026-12-25. Hardware figures below were read from the connected Hugging Face Jobs hardware catalog during this review; availability and prices can change.

## A. Current blockers

- Hugging Face Jobs require a positive compute-credit balance. Jobs bill by the minute when Starting or Running; the build phase is not billed.
- The connected account is Free/non-PRO, no active Jobs were returned, and earlier Job requests received HTTP 402.
- The connected OAuth scope does not expose billing-write, and the current account balance could not be read through the available connection.
- No paid job was started in this review; no compute spend was incurred.
- Hugging Face Community GPU grants are for Spaces (public inference/demo apps), not a free multi-GPU training allocation for Jobs. They may help with a public JagX demo later, but they are not the 10B pretraining solution.

Official references:
- [Hugging Face Jobs pricing and billing](https://huggingface.co/docs/hub/jobs-pricing)
- [Hugging Face GPU Spaces and community grants](https://huggingface.co/docs/hub/spaces-gpus)
- [AWS Cloud Credits for Research](https://aws.amazon.com/grants/)

## B. Pipeline smoke-test cost

The current `training/train_from_scratch.py` script is a deliberately small pipeline check:
- 6 decoder layers, hidden size 384, 6 attention heads.
- Vocabulary target 2,048 and sequence length 256.
- Roughly 11.5 million parameters (depending on actual vocabulary).
- 80 optimizer steps, per-device batch 4, gradient accumulation 4.
- One T4-small, $0.40/hour (live Jobs catalog).

A planned 20-minute timeout would cap the T4 GPU charge at about **$0.134** if the entire timeout were billable. This does not include optional storage or any additional services. The earlier 5–12 minute wall-time estimate was a planning guess, not a measured result.

A $5 top-up, if the user chooses to purchase it, is enough for this small pipeline test. It is not remotely enough for full 10B pretraining. Do not enable automatic recharge.

## C. 10B architecture and token plan

Machine-readable proposal: `training/configs/jagx-10b-proposal.json`.

The proposed Llama-style decoder has:
- 44 layers, hidden size 4,096, MLP size 14,336.
- 32 query heads and 8 key/value heads.
- 65,536 vocabulary, 8,192 token context, untied embeddings/output head.
- Calculated total: **10,133,803,008 parameters** (counted by the repository script).

An illustrative starting target of 20 training tokens per parameter is **about 202.7 billion tokens** for this precise parameter count. This is a planning heuristic, not a universal rule. More or fewer tokens may be justified by data quality, model size and measured validation performance.

Approximate dense-transformer pretraining FLOPs using 6ND:

`6 × 10.1338B parameters × 202.676B tokens ≈ 1.23 × 10²² FLOPs`.

Reproduce estimates with `training/estimate_compute.py`.

## D. Live Hugging Face hardware options

Selected current Jobs catalog observations:
| Flavor | GPU memory | Hourly cluster price | Availability |
|---|---:|---:|---|
| 4 × A100 | 320 GB | $10.00 | available |
| 8 × A100 | 640 GB | $20.00 | low |
| 8 × RTX PRO 6000 | 768 GB | $22.00 | available |
| 8 × H200 | 1,128 GB | $40.00 | available |
| 4 × L4 | 96 GB | $3.80 | available |

Availability can change; “available” does not reserve hardware or guarantee a future queue position. These are not necessarily equivalent compute architectures. Do not apply A100 throughput assumptions to H200, RTX PRO or L40S without checking the actual device specification and benchmarking the training stack.

For a simple A100 illustration using 312 BF16 TFLOP/s peak per GPU and the 6ND estimate:
| Cluster | Sustained peak assumption | Idealized wall time | Compute-only cost |
|---|---:|---:|---:|
| 8 × A100 at $20/hour | 50% | about 111 days | about $53,000 |
| 8 × A100 at $20/hour | 35% | about 159 days | about $76,000 |
| 4 × A100 at $10/hour | 50% | about 222 days | about $53,000 |
| 4 × A100 at $10/hour | 35% | about 318 days | about $76,000 |

These are simplified compute-only scenarios assuming sustained peak efficiency and near-linear scaling. They exclude tokenization, storage, networking overhead, data processing, evaluation, post-training, engineering, failed runs, retries, inference hosting and safety validation. Real costs may be materially higher. Use a measured throughput benchmark before committing to a vendor or budget.

## E. Funding and compute access strategy

1. **Do not try to train 10B on a T4 or a phone/CPU cluster.** Use small jobs only for pipeline tests.
2. Prepare a reproducible public research artifact: dataset audit tool, model configuration, benchmark methodology, safety plan, small-scale run logs and public demo.
3. Seek multi-GPU credits or donated compute through research institutions, academic collaborations, cloud startup/research programs and compute-donation partners.
4. The AWS Cloud Credits for Research programme is global but currently defines eligible applicants as full-time faculty, full-time research staff or graduate/postgraduate/PhD students at accredited research institutions. Student awards may request up to $5,000; an official institution-issued email and AWS account are required. An undergraduate should not assume they qualify individually; a faculty-led institutional collaboration is the more realistic route to investigate.
5. Hugging Face Community GPU grants support eligible public Spaces; they are useful for a later inference/demo deployment, not direct financing of a 10B Jobs pretraining run.
6. Secure written credits, an approved budget ceiling, storage and restart plan before launching the full run.

## F. Exclusions and release gates

The estimates do not include:
- Data licensing, source review, acquisition, cleaning, deduplication, labelling or native-speaker review.
- Vision/audio/video/robotics/VLA specialist models and datasets.
- Instruction tuning, tool-use training, preference optimization and safety tuning.
- Evaluation infrastructure, red-teaming, inference hosting, monitoring and incident response.

No large training run should start until dataset provenance, architecture, throughput, GPU-hour estimate, checkpoint recovery, safety plan and funding have been reviewed. Falling training loss is not proof of useful intelligence or production readiness.
