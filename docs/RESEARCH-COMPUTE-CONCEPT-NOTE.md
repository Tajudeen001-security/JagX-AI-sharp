# Research concept note — JagX Open Foundation Model Infrastructure for African-Language STEM and Education

## Project status

This is a research proposal and technical plan. JagX-10B has not been trained, no full-scale pretraining corpus has been approved, and no grant or GPU allocation has been awarded.

## Problem and public benefit

African learners and developers need reliable AI support for STEM education, software engineering and research, including in African languages and low-bandwidth settings. Existing systems are often difficult to audit, locally evaluate or adapt to the education and linguistic context. JagX proposes to build an independently trained foundation-model research programme with transparent data provenance, reproducible training code and held-out evaluation.

## Objectives

1. Produce a documented, source-reviewed multilingual corpus pipeline with rights/privacy controls and document-level split isolation.
2. Benchmark from-scratch model training at small scale and measure real multi-GPU throughput, memory and checkpoint recovery.
3. Evaluate mathematics, science, programming, defensive cybersecurity and African-language capabilities using held-out sets and native-speaker review.
4. Subject the proposed 10B base model to staged pretraining only after compute and storage are secured.
5. Release reusable research artifacts such as corpus tooling, benchmarks, training configuration, data documentation and evaluation reports under terms approved by the relevant funder and data owners.

## Technical plan

The current architecture proposal is a 10,133,803,008-parameter Llama-style decoder with an illustrative 202,676,060,160-token training target. A CPU-verified codebase contains the parameter counter, corpus validation, BPE tokenizer builder, uint16 token packer, preflight utility, and an experimental FSDP trainer. The trainer creates weights from random initialization and does not load a third-party pretrained checkpoint.

The first requested allocation is a 50–100 GPU-hour distributed benchmark on four 80GB-class accelerators or equivalent. The team will validate model sharding, BF16 support, memory, tokens/second, GPU utilisation, network throughput, checkpoint save/load, restart recovery and held-out evaluation.

Only after this benchmark will the project ask for full pretraining. The current theoretical compute-only estimate is roughly 21,943–31,347 A100 GPU-hours at assumed sustained efficiencies of 50–35%, excluding data, storage, retries, post-training and specialist modalities. The final request will be recalculated from measured throughput and provider pricing.

## Data governance

No private user conversations, passwords, personal records, secrets or unlicensed data will be used. Each data source must be pinned to a revision and reviewed for its exact license, underlying work rights, attribution, commercial-use terms, consent, privacy and share-alike obligations. Speech, video and other biometric-adjacent resources require separate use restrictions and will not be repurposed for voice cloning or speaker identification when prohibited. Train, validation and test data will be isolated by source/document identity.

## Milestones

- M1 — complete data source review and corpus provenance pipeline.
- M2 — run free/low-cost seed pipeline experiments and publish reproducibility report.
- M3 — execute four-GPU distributed benchmark and checkpoint-resume test.
- M4 — publish measured compute plan and secure a full training allocation.
- M5 — pretrain and evaluate the base model if the full allocation is awarded.
- M6 — complete instruction tuning, safety evaluation, African-language human review and release assessment.

## Compute and storage requested

- Stage 1: 50–100 GPU-hours across a suitable four-GPU accelerator node or equivalent.
- Stage 2: full allocation based on a measured Stage 1 throughput report; current planning range 21,943–31,347 A100 GPU-hours.
- Storage: persistent high-throughput corpus and checkpoint storage. The uint16 training stream alone is approximately 405 GB; validation/test streams and checkpoints require additional capacity.
- Research mentoring: distributed training, data licensing and evaluation methodology.

## Expected limitations

The 10B target is ambitious and will not be completed by ordinary free notebook quotas. A successful small seed experiment is only pipeline validation and is not evidence that JagX-10B has been trained. Grant approvals, compute availability and performance are not guaranteed.

## Project artifacts

- GitHub: https://github.com/Tajudeen001-security/JagX-AI-sharp
- Training plan: https://github.com/Tajudeen001-security/JagX-AI-sharp/blob/main/training/README.md
- Dataset sourcing: https://github.com/Tajudeen001-security/JagX-AI-sharp/blob/main/training/DATASET-SOURCING-PLAN.md
- Compute sponsor brief: https://github.com/Tajudeen001-security/JagX-AI-sharp/blob/main/docs/COMPUTE-SPONSOR-PACKET.md
