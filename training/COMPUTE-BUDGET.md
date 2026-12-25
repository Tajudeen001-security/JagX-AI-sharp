# JagX training compute and budget

Last reviewed: 2026-12-25

This is a planning estimate, not a completed training result. Hugging Face Jobs has not started the initial pipeline smoke test because the connected account received HTTP 402 for the required compute billing/credit setup.

## A. Initial pipeline smoke test (not the target model)

Current script configuration:

- Newly initialized GPT-2-style decoder; no pretrained checkpoint.
- 6 transformer layers, hidden size 384, 6 attention heads.
- Vocabulary target 2,048; sequence length 256.
- Approximately 11.5 million parameters when the full vocabulary is reached.
- 80 optimizer steps, per-device batch 4, gradient accumulation 4, evaluation every 40 steps.
- One Hugging Face T4-small GPU.
- Private model and corpus repositories.

This test only validates the training pipeline. It is not the JagX foundation model and is not expected to replace a capable assistant.

### Time and cost ceiling

Planning estimate for a complete smoke-test job after it starts: approximately 5–12 minutes. Actual elapsed time depends on queue/startup, dependency setup, image pulls, and upload throughput. Hugging Face states that build time is not billed; Starting and Running are billed by the minute.

The Job is configured with a hard 20-minute timeout. At the listed T4-small rate of $0.40/hour:

- 5 minutes: about $0.033.
- 12 minutes: about $0.080.
- 20-minute timeout: about $0.134 maximum GPU compute for that job.

No exposed network port is requested, so the exposed-port surcharge does not apply. If the run fails or times out, inspect logs before retrying.

## B. Initial Hugging Face credit

The official Hugging Face credits-purchase API specifies a minimum purchase of $5. A $5 credit purchase is sufficient for the smoke test above, but it is **not** a meaningful deposit toward the 10B training run.

The connected account previously reported the Free (non-PRO) tier, and prior Job requests returned HTTP 402. The connected OAuth permissions do not include billing-write access. The user must personally add credits and confirm checkout. Do not assume a credit balance or initiate a purchase without explicit user action.

Do not buy credits for full-scale pretraining until the hardware strategy, measured throughput, data plan, and complete budget are approved.

## C. Approximately 10B-parameter model: illustrative compute scenario

Planning assumptions:

- 10 billion dense parameters.
- 20 training tokens per parameter as an illustrative starting point: approximately 200 billion training tokens.
- Dense-transformer training compute approximated by 6 × parameters × training tokens.
- Total idealized compute: approximately 1.2 × 10^22 FLOPs.
- One A100 GPU at an assumed published peak of 312 BF16 TFLOP/s.
- Hugging Face reference rate: $2.50 per A100 GPU-hour; eight A100 GPUs are approximately $20/hour at that rate.

Approximate compute-only estimates:

| Hardware | Sustained peak assumption | Wall-clock estimate | GPU compute cost |
|---|---:|---:|---:|
| 1 × A100 | 50% | 2.44 years | $53,400 |
| 1 × A100 | 35% | 3.48 years | $76,300 |
| 8 × A100 | 50% | 111 days | $53,400 |
| 8 × A100 | 35% | 159 days | $76,300 |

These are simplified mathematical estimates, **not a vendor quote, guarantee, or spending recommendation**. They assume sustained utilisation and near-linear multi-GPU scaling. Real-world distributed-training overhead, hardware availability, network performance, data preparation, failed runs, checkpoint storage, evaluation, post-training, inference hosting, and additional tokens can increase both time and cost substantially. Different recipes may use more or fewer than 20 tokens per parameter. Do a measured hardware benchmark and secure the dataset and infrastructure budget before committing.

An 8-GPU configuration has a shorter wall-clock time but similar idealized GPU spend when the total accelerator-hours are unchanged. It also requires an appropriate distributed-training setup and enough interconnect bandwidth.

## D. What is excluded from the estimate

The numbers above cover only approximate base-model pretraining compute. They do not include:

- Corpus acquisition, licensing, cleaning, deduplication, labelling, and data governance.
- Tokenizer research, architecture experiments, and engineering time.
- Multi-node networking, storage, checkpoint replication, and experiment tracking.
- Instruction tuning, reasoning, coding, tool-use, safety, and preference optimization.
- JagX-owned vision, audio, speech, video, embedding, and media-generation components.
- Evaluation infrastructure, red-teaming, inference hosting, monitoring, and incident response.

## E. Release gates

1. Verify the pipeline smoke test and its random initialization.
2. Confirm dataset provenance, deduplication, privacy protections, and isolated held-out evaluation data.
3. Finalize the 10B architecture, tokenizer, context length, token budget, and distributed-training implementation.
4. Measure sustained throughput on the target GPU configuration; update this budget using measured results.
5. Secure compute funding and infrastructure before starting full pretraining.
6. Run post-training, modality work, tool integration, safety review, and independent benchmarks before any public model claim.

A completed pretraining run or falling loss does not by itself prove that JagX is a useful, safe, or production-ready assistant.
