# JagX 10B compute access and funding plan

**Status:** preparation only; no grant submitted or training cluster reserved.

## Why paid Hugging Face Jobs are currently blocked

The connected account is Free/non-PRO and has no active Jobs. Previous training-job attempts returned HTTP 402. Hugging Face documents that Jobs require a positive compute-credit balance and charges per minute while a Job is Starting or Running. Build time is not charged. A $5 top-up can fund a short smoke test; it cannot fund full pretraining.

## Track 1 — research/academic collaboration

The AWS Cloud Credits for Research programme supports finite research projects that build public cloud-hosted tools, perform proofs of concept/benchmarks, or create shareable research solutions. Current published eligibility is full-time faculty, full-time research staff, or graduate/postgraduate/PhD students at accredited institutions; student applications may request up to $5,000. The programme requires an institutional email and an AWS account. It is global.

For an undergraduate-led project, the practical route is to find an eligible faculty/research-staff collaborator and frame the application as a finite research benchmark and open educational tool, with the 10B model as the longer-term research direction. Eligibility and award approval are not guaranteed.

Official page: https://aws.amazon.com/grants/
FAQ: https://aws.amazon.com/government-education/research-and-technical-computing/cloud-credit-for-research/faqs/

## Track 2 — Hugging Face public demo grant

Hugging Face documents community GPU grants for qualifying public Spaces (research demos, educational tools and showcases). The documented process is to create and get a Space running, then submit a grant application from Space Settings or a Community discussion. This can help host a later model/demo. It is not equivalent to a Jobs credit balance and must not be represented as funding the 10B pretraining cluster.

Official docs: https://huggingface.co/docs/hub/spaces-gpus

## Track 3 — cloud credits and donated accelerator time

Prepare a sponsor packet and approach:
- University AI, computer science, robotics or cybersecurity labs.
- Cloud-provider research and startup programmes.
- GPU vendors, HPC centres and compute donation programmes.
- Research collaborators interested in African language technology, accessible education, robotics and low-bandwidth AI.

Ask for an explicit GPU model/count, region, duration, storage, network bandwidth, restrictions, total credit value and expiry date. Do not accept credits that require a paid commitment without reviewing the terms.

## What the sponsor packet must contain

1. A public source repository and clear project lead/contact.
2. The 10B parameter proposal with exact parameter-count script and machine-readable config.
3. A data provenance registry and corpus audit showing licenses, privacy controls and held-out splits.
4. A measured small-scale throughput report, memory profile and checkpoint/restart test.
5. A reproducible compute request with hardware, GPU-hours, storage and maximum spend.
6. Public evaluation tasks for reasoning, code, math, African languages, tools and safety.
7. A safety case for embodied AI, keeping deterministic hardware control separate from the language model.
8. A public-benefit outcome: tools, benchmarks, educational artifacts and documented results.

## Funding integrity

Do not state that training has begun, that grants have been approved, or that credits are available until those outcomes are confirmed by the provider. The 10B target costs substantially more than the initial smoke test. Keep the model and corpus repositories private until data and model cards have been reviewed.
