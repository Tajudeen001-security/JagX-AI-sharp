# JagX Zero-Budget Compute Access Plan

**Last checked:** 25 December 2026  
**Objective:** Start legitimate from-scratch model experiments at zero personal spend and secure donated/subsidized multi-GPU compute for the 10B project.

## Executive truth

There is no credible way to complete the proposed 10B pretraining run on consumer/free notebook quotas alone. The current model proposal is 10,133,803,008 parameters and 202,676,060,160 tokens. The compute-only estimate is roughly 21,943–31,347 A100 GPU-hours under the current 35–50% sustained-throughput scenarios; this excludes data/storage, post-training, evaluations and specialist modalities. Free Kaggle GPUs are suitable for a small smoke test, not the full 10B run.

The no-money plan therefore has two parallel tracks:
1. Use free notebook compute to test JagX's random-initialization, tokenizer, checkpoint and evaluation pipeline on a small seed model.
2. Seek GPU allocations, university-led research credits, subsidized research compute and in-kind hardware for the full model.

No grant has been submitted or approved and no compute allocation has been awarded.

## Track A0 — free GitHub Actions CPU seed run

JagX AI Sharp is a public GitHub repository. GitHub documents that standard GitHub-hosted runners are free for public repositories. A bounded CPU-only seed training workflow has been committed at `.github/workflows/seed-cpu-pretrain.yml`.

The workflow:
- Runs on a standard `ubuntu-latest` runner, not a paid larger runner.
- Initializes a small model from random weights and runs 80 steps.
- Uses no Hugging Face token and makes no Hub upload.
- Checks the training report and uploads a temporary artifact with seven-day retention.
- Is a CPU smoke experiment only; it cannot train the 10B model.

Run status is tracked here:
https://github.com/Tajudeen001-security/JagX-AI-sharp/actions

Official GitHub billing policy:
https://docs.github.com/en/actions/concepts/billing-and-usage

## Track A — start a free GPU experiment now

### Kaggle Notebooks

Kaggle's official documentation describes:
- Free access to a Tesla P100 GPU, subject to availability and account quota.
- A typical allowance of up to 30 GPU-hours per week, which can vary with demand.
- A free TPU v3-8 option in supported notebook environments, also subject to availability.

Official pages:
- https://www.kaggle.com/docs/efficient-gpu-usage
- https://www.kaggle.com/docs/notebooks

JagX has added an importable notebook:
`training/kaggle/JagX-Seed-Free-GPU.ipynb`

Open it in GitHub, download the notebook, then upload it into Kaggle Notebooks. Set the notebook accelerator to GPU and run all cells. It clones the public JagX AI Sharp repository, installs only the required training libraries, trains a small JagX-authored model from random initialization and saves the output under `/kaggle/working/jagx-seed-output`. It does not need a credit card, Hugging Face token or private credentials.

**Important:** this Kaggle notebook trains the approximately 11.5M-parameter seed smoke-test model, not JagX-10B. Its synthetic seed corpus is intentionally small and will overfit. Its purpose is to verify the software pipeline, not to create a useful general-purpose assistant or claim progress on the 10B token budget.

No user Kaggle account is connected to this development session, so the notebook is prepared but has not been executed on Kaggle.

## Track B — AISCA Africa compute access

AISCA's live waitlist currently accepts interest for its compute grant programme. The form explicitly says it is **not a formal grant application**; registering is intended to provide priority notification when an open call is announced.

The form includes:
- Track A — AI Native Innovator; Track B — Research Team.
- Nigeria as a country option.
- African language models/NLP and Foundation Models/ML Systems as research domains.
- A large pretraining category of 5,000+ GPU-hours.
- A no-GPU-access response and fields for working title, compute need and institutional role.

Waitlist: https://form.jotform.com/261203278408050

Contact the programme to ask when the next formal call will open and how an early-stage independent innovator without a preprint should complete the publication-link field:
- grants@aiscafrica.org
- https://www.aiscafrica.org/contact

Do not paste a GitHub repository into a field labelled “publication/preprint” as though it were a paper. Ask whether a technical report or public repository is accepted.

The current large category begins at 5,000 GPU-hours. This would be useful for a first substantial phase, but it is still below the current 10B estimate of roughly 22,000–31,000 A100 GPU-hours, and one generic GPU-hour is not equivalent across GPU types.

## Track C — AI Fund Open Research Compute / Engineering Community Grants

AI Fund's current website says its Open Research Compute Program provides affordable high-quality GPU access to qualified universities, research institutions and independent researchers, particularly in regions with limited compute access. Its site describes compute as at-cost or subsidized, so do not assume it is always free.

It also lists rolling Engineering Community Grants of **$5,000–$30,000** for independent engineers, research groups and community organizations applying AI to local problems such as education, agriculture, healthcare and infrastructure, and says there is no minimum institutional affiliation for this community grant category.

Links:
- Programme: https://aifund.org/access.php
- Contact/application: https://aifund.org/contact.php

For JagX, the strongest honest fit is a public-benefit research project around African-language STEM/education access, transparent corpus governance, and reproducible low-resource foundation-model training. Ask AI Fund to confirm eligibility and whether it can provide compute directly instead of cash. Do not represent JagX as a nonprofit or university lab unless that is legally true. Funded educational deliverables may need to be open-licensed; clarify this before applying.

Suggested subject on their contact form: **Compute Access Application**.

## Track D — university-led Google Cloud research credits

Nigeria is on Google's current eligible-country list. However, the research-credit programme is limited to faculty, PhD students and postdoctoral researchers at qualifying institutions; it is not an undergraduate individual award. Google lists up to **$5,000** for faculty/postdoctoral/non-profit lab researchers and up to **$1,000** for PhD students.

Eligibility and programme information:
- https://support.google.com/google-cloud-higher-ed/answer/10324705
- https://support.google.com/google-cloud-higher-ed/answer/10723679
- https://edu.google.com/programs/credits/research/

The practical route is a LASU faculty member or eligible non-profit research collaborator acting as PI, with JagX contributing engineering and the reproducible training pipeline. The research must be described accurately, and awarded credits are limited to the approved research.

## Track E — university-led AWS Cloud Credits for Research

AWS accepts applications globally from:
- Full-time faculty.
- Full-time research staff.
- Graduate, post-graduate or PhD students enrolled at accredited research institutions.

Undergraduate students are not on the published student eligibility list. Student awards are capped at $5,000; faculty/staff awards have no stated cap. AWS evaluates applications on a rolling basis and lists a typical review cycle of 90–120 days.

Official pages:
- https://aws.amazon.com/government-education/research-and-technical-computing/cloud-credit-for-research/
- https://aws.amazon.com/government-education/research-and-technical-computing/cloud-credit-for-research/faqs/

The project should be a finite, reproducible research deliverable (e.g. corpus-quality benchmark and open training system), not a request for indefinite free hosting. A faculty PI is the realistic path.

## Track F — other routes and non-routes

- NVIDIA Academic Grant Program: currently not accepting new applications; the published applicant requirement is full-time faculty. Monitor only.
  https://www.nvidia.com/en-us/industries/higher-education-research/academic-grant-program/
- Hugging Face Community GPU Grants: useful for eligible public Spaces and demos, not a free multi-GPU Jobs allocation for full foundation-model pretraining.
  https://huggingface.co/docs/hub/spaces-gpus
- Lightning AI: free CPU workspace and limited introductory offers can help with development, but do not assume the trial provides an ongoing multi-GPU cluster or that every country/account is eligible.
  https://lightning.ai/pricing

## What JagX should request

A credible staged request is stronger than immediately asking for the entire training budget:

### Stage 1 — technical validation allocation
Request 50–100 GPU-hours on a four-GPU, 80GB-class cluster (or equivalent donated hardware) plus enough persistent storage for a short experiment. Verify model initialization, FSDP memory, throughput, tokenizer, corpus manifests, checkpoint saves, restart and held-out evaluation. This is a proposed initial request, not a measured minimum.

### Stage 2 — pretraining allocation
Only after Stage 1, request the long allocation based on actual measured tokens/second and validated scaling. The current planning estimate is 21,943–31,347 A100 GPU-hours for the base-model token target. Request equivalent accelerator performance rather than assuming all GPU models are interchangeable.

### Separate storage request
The training token stream alone is about 405 GB in uint16; validation/test streams, raw corpus shards and checkpoints are additional. The current Hugging Face free private storage allowance is insufficient. Ask for persistent high-throughput object storage or a research bucket as a separate line item.

## Proposed public-benefit research framing

**Working title:** JagX Open Foundation Model Infrastructure for African-Language STEM and Education

**Problem:** African-language and low-bandwidth education systems lack locally developed, well-documented language-model infrastructure and reproducible evaluation resources.

**Research outputs:** source-reviewed text corpus and provenance tools, tokenizer and data pipeline, reproducible small-model benchmarks, a transparent 10B architecture/compute evaluation, and (only if full compute is awarded) a from-scratch base model with published evaluation and safety report.

**Evaluation:** mathematics/STEM, programming, defensive cybersecurity, Yoruba, Hausa, Igbo and Nigerian Pidgin quality with human review, language-specific holdouts, data leakage audits and safety evaluation.

**Governance:** no private conversations, no secrets, no unclear-rights material, documented attribution/share-alike obligations, explicit test-data isolation, and separate review of speech/video/biometric/robotics datasets.

This framing does not claim JagX-10B exists today. It asks for resources to conduct a staged research programme.

## Status checklist

- [x] Free Kaggle notebook committed.
- [x] Seed runner can save local checkpoints without an HF token.
- [x] AISCA formal waitlist/form identified.
- [x] AI Fund compute access and engineering grant route identified.
- [x] Google/AWS researcher eligibility checked.
- [ ] Kaggle GPU smoke run executed.
- [ ] AI Fund eligibility and compute-in-kind availability confirmed.
- [ ] AISCA next formal call and preprint requirement confirmed.
- [ ] LASU faculty PI/research collaborator secured.
- [ ] Google/AWS research proposal submitted by eligible PI.
- [ ] Persistent data/checkpoint storage allocated.
- [ ] Full 10B compute allocation awarded.

No personal money is required for the Kaggle seed experiment. The full 10B model remains blocked until compute and storage are provided in kind or through an award.
