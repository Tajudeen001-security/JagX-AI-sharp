# JagX 10B Foundation Model — Compute Sponsor Brief

**Applicant project:** JagX AI by JagX & JRILICENSE  
**Research direction:** independent foundation model and African-focused multimodal/embodied AI  
**Current status:** architecture and training infrastructure are under development; no 10B training job has started and no model weights exist.

## Executive request

JagX is preparing an independently trained approximately 10B-parameter foundation model with a separate family of specialized multimodal and embodied models. We seek a staged compute partnership to validate the distributed training system first, then evaluate a full pretraining allocation based on measured throughput and a reviewed dataset.

The objective is to create an auditable, independently evaluated African-developed AI system for education/STEM, software engineering, multilingual assistance, research, defensive cybersecurity and civilian robotics. The final production profile is intended to work without relying on external foundation-model APIs for ordinary inference.

## Technical readiness

- Exact proposed base-model count: 10,133,803,008 parameters.
- Architecture proposal: 44-layer Llama-style decoder, 4,096 hidden size, 14,336 MLP, GQA 32 query / 8 key-value heads, 65,536 vocabulary, 8,192 context.
- Illustrative pretraining target: 202,676,060,160 tokens.
- Training code: data provenance audit, BPE tokenizer training, uint32 token packing, parameter verification, compute estimator, experimental FSDP trainer.
- Model and dataset destinations: private Hugging Face repositories.
- Data policy: no private user conversations or secrets; all sources must have documented rights and privacy review.
- Current gap: full corpus, cluster benchmark and 10B pretraining have not yet been completed.

## Compute request — staged

**Stage 1: distributed benchmark allocation**

Request a short controlled allocation of four 80GB GPUs (or equivalent) with high-bandwidth interconnect and persistent storage. Use it to:
- Verify that the exact model instantiates and shards correctly.
- Run a very short FSDP training smoke test.
- Measure tokens per second, peak memory, GPU utilization, network utilization and checkpoint time.
- Test restart from checkpoint and isolated validation/test evaluation.
- Produce a measured budget before any long job is authorized.

**Stage 2: full-scale allocation (subject to Stage 1 results)**

The current illustrative target requires around 1.2323 × 10²² dense-transformer training FLOPs. At 8 A100 GPUs and an assumed 35–50% sustained peak, the theoretical compute-only scenario is approximately 21,943–31,347 accelerator-hours. At an illustrative $20/hour for the 8-GPU cluster, this is about $54,858–$78,368. This is not a quote; actual cost and time depend on measured efficiency, network, dataset, restarts, storage and engineering.

We are open to equivalent accelerator systems, including H200-class hardware, provided the actual software stack and measured performance support the proposed training.

## Data and evaluation

The initial data programme prioritizes licensed/open or originally authored material, African languages including Yorùbá, Hausa, Igbo and Nigerian Pidgin, mathematics/STEM, educational content, software/code, science/engineering and safe tool-use examples. Every training item must carry source, license, language, domain and split metadata. Validation and test sources remain isolated.

Evaluation includes exact mathematics, unseen reasoning, coding tasks executed in sandboxes, African-language human review, citation-grounded research, tool-use authorization, privacy/safety red-teaming and separate modality benchmarks. Robotics evaluation begins in simulation and uses a deterministic safety controller separate from the language model.

## Requested support

We are seeking:
- Accelerator credits or donated GPU-hours.
- Research/academic mentorship in distributed training and data governance.
- Secure persistent checkpoint and corpus storage.
- Technical review of training architecture and measured cost assumptions.
- A staged partnership with explicit milestones and stop/go gates.

## Current public project artifacts

- Code: https://github.com/Tajudeen001-security/JagX-AI-sharp
- 10B capability contract: https://github.com/Tajudeen001-security/JagX-AI-sharp/blob/main/docs/JAGX-10B-CAPABILITY-SPEC.md
- Training programme: https://github.com/Tajudeen001-security/JagX-AI-sharp/blob/main/training/README.md
- Compute estimate: https://github.com/Tajudeen001-security/JagX-AI-sharp/blob/main/training/COMPUTE-BUDGET.md
- Advanced/embodied AI plan: https://github.com/Tajudeen001-security/JagX-AI-sharp/blob/main/docs/ADVANCED-CAPABILITIES-AND-EMBODIED-AI.md

**Important disclosure:** This brief is a project planning document. It is not evidence of a completed training run, an approved grant, an existing partner, or secured compute.
