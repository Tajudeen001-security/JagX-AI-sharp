# JagX 10B compute access and funding plan

**Status:** research and preparation only. No grant has been submitted, no grant has been awarded and no training cluster is reserved.

## Current funding opportunities and their real status (checked 25 December 2026)

### 1. AISCA — AI Skills and Compute Africa

The Cohort 4 compute-grant application deadline was 30 September 2026 and has passed. The programme's waitlist form is still available. It is explicitly **not a formal application**; it says it provides priority notification when an open call is announced. The form includes:
- Nigeria among country options.
- Track A for AI-native innovators and Track B for research teams.
- African-language NLP, foundation models/ML systems and other research domains.
- A “Large — pre-training / large-scale (5,000+ GPU-hours)” compute-needs category.
- A field for whether the applicant has a host institution and their research role.

Waitlist: https://form.jotform.com/261203278408050

This is a relevant route for JagX, but a waitlist entry is not a grant, award or guarantee of accelerator capacity. Do not claim it is funding until AISCA confirms an award.

### 2. SGCI / STISA-2034 multilateral AI and digital technologies research call

The Nigeria-linked call included AI and digital technologies and reported a Nigerian country ceiling on the matchmaking portal. However, the formal Expression of Interest deadline was **25 September 2026**, and the call page now shows it closed. It required a consortium with one lead institution and two to four co-applicant institutions across participating countries, so it was not an individual solo-founder award.

Monitor future calls: https://sgciafrica.org/funding/

### 3. AWS Cloud Credits for Research

This may suit a faculty/research-institution collaboration, not a solo undergraduate application. AWS lists eligibility categories such as full-time faculty, full-time research staff and graduate/postgraduate/PhD students at accredited institutions. Any JagX application should be led or formally hosted by an eligible researcher and should state a finite, independently evaluated research project. A $5,000-scale credit award would be partial support only, not enough for the complete 10B pretraining scenario.

Programme: https://aws.amazon.com/grants/

### 4. NVIDIA Academic Grant Program

The current programme page says it is not accepting new applications. Monitor for another call, and review exact eligibility before preparing an application. It is not an active grant route today.

Programme: https://www.nvidia.com/en-us/industries/higher-education-research/academic-grant-program/

### 5. Hugging Face community GPU grants

These grants are relevant to eligible public Spaces and research demos. They are not a free multi-GPU Jobs allocation for a long foundation-model training run. Use them for a public benchmark/inference demo later, not as the 10B pretraining budget.

Docs: https://huggingface.co/docs/hub/spaces-gpus

## What JagX should request

The exact 10B proposal is approximately 10.134B parameters and 202.676B training tokens. At idealized 6ND compute, a single full run is about 1.2323 × 10²² FLOPs. The current illustrative 8×A100 plan is around 21,943–31,347 accelerator-hours, with approximately $54,858–$78,368 in compute-only cost at the live listed HF cluster rate and the assumed sustained efficiency. These figures are not a vendor quote.

Ask a sponsor for a defined allocation (or equivalent cloud credits), including:
- 4–8 or more 80GB-class accelerators, interconnect bandwidth and multi-node support.
- An initial short benchmark allocation for a real distributed smoke run and measured throughput.
- A separate approval gate before the long training allocation.
- Persistent checkpoint storage, high-throughput corpus storage, logs and egress terms.
- Written limits, expiry, allowed workloads, region and billing treatment.

Do not ask for the entire full-run compute allocation before demonstrating corpus quality, training stability, checkpoint/recovery and measured throughput. A staged agreement is more credible and limits wasted accelerator time.

## Sponsor packet contents

1. Public code repo with the checked parameter-count tool and training pipeline.
2. Machine-readable 10B architecture proposal and calculation.
3. Source registry, corpus audit utility and rights/privacy policy.
4. Benchmark plan covering mathematics, STEM, coding, African languages, research, tool use and safety.
5. A reproducible small-scale pretraining report and distributed throughput profile (still pending).
6. Safety architecture for embodied AI; deterministic hardware control must be separate from the language model.
7. A public-benefit research plan for African languages, accessible STEM education, defensive cybersecurity and civilian robotics.
8. A staged budget with checkpoints and stop/go criteria.

## Project funding integrity

Do not state that a grant is open when its deadline has passed, that a waitlist is an award, that a cluster is reserved, or that training has started. Keep model and data repositories private until data, evaluation, model cards and safety evidence are reviewed.


## Storage sponsorship is a separate requirement

The Hugging Face Free account has a 100 GB private-storage allowance. The compact uint16 stream for the planned training tokens is still about 405.4 GB for the training split alone; validation/test data, original documents and optimizer checkpoints add more. The private checkpoint bucket has been created but is empty. Seek a storage grant or partner-hosted bucket alongside GPU compute. Hugging Face's storage page describes separate per-TB pricing and grants for high-impact public work: https://huggingface.co/storage and https://huggingface.co/docs/hub/storage-limits.
