# JagX AI Sharp

**JagX AI Sharp** is a modular, multimodal AI platform foundation by **JagX & JRILICENSE**.

The goal is a dependable general-purpose intelligence system that can research, reason, code, inspect images, coordinate specialist agents, and connect to approved software and hardware adapters. It is designed to grow from a useful model gateway into a larger platform for engineering, education, science, product design, robotics research, and African public-sector technology.

> **Reality check:** this repository is software infrastructure, not a newly trained frontier foundation model. It does not claim to outperform GPT, Claude, or Grok. That requires original training data, substantial compute, expert evaluation, and repeated safety testing. This project starts by making multiple models, tools, memory, and validation work together.

## What is in this first foundation

- Provider routing through the OpenAI Responses API, xAI Responses API, and Anthropic Messages API.
- Text and image understanding through all three current provider adapters.
- Selectable reasoning effort for GPT, Grok, and Claude Opus.
- Specialist modes for research, coding, systems engineering, education, data science, and product/hardware design.
- Optional web research through Tavily, returning source URLs.
- Robotics/autonomy planning contracts that are proposal-only and simulation-first.
- Health, capability, policy, and image-analysis API routes.
- Tests, Docker packaging, and architecture/safety/roadmap documentation.

## Quick start

Python 3.11+ is recommended.

~~~bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
uvicorn jagx_sharp.main:app --reload
~~~

Open http://127.0.0.1:8000/docs.

Set the provider credentials you intend to use in .env before making requests. Choose it with JAGX_DEFAULT_PROVIDER=auto, openai, anthropic, xai, qwen_local, or cloudflare. The auto router uses a task-specific provider priority list and only considers configured providers; cross-provider retry remains off unless explicitly enabled. For direct Cloudflare Workers AI REST, set CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN, and CLOUDFLARE_AI_MODEL. The API token stays server-side. The legacy Worker bridge is optional. For Qwen4, run a compatible vLLM/SGLang server separately and configure JAGX_QWEN_LOCAL_BASE_URL, JAGX_QWEN_LOCAL_API_KEY, and JAGX_QWEN_LOCAL_MODEL. Model IDs and endpoints are configurable; model access, retention terms, availability, and price depend on each provider account. The starter does not silently send prompts to another provider when the selected one fails.

## Example: chat

~~~bash
curl http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "coding",
    "quality_check": true,
    "reasoning_effort": "high",
    "messages": [{"role": "user", "content": "Design a secure, production-ready login API and provide tests."}]
  }'
~~~

## Example: image understanding

~~~bash
curl -X POST http://127.0.0.1:8000/v1/vision/analyze \
  -F "file=@./prototype.jpg" \
  -F "question=Describe the visible components and any design issues."
~~~

## Configuration

Copy .env.example to .env. Do not commit real API keys. JAGX_API_KEY can protect the API; when configured, send it as the X-API-Key header. This is currently a trusted server-to-server key: never embed it in a browser or mobile app. Provider fallback is off by default so prompts are not silently sent to a second provider.

The available modes are `chat`, `research`, `engineering`, `coding`, `education`, `data_science`, `product_design`, and `agent`. Agent mode uses only the Cloudflare Worker's bounded calculator, project-plan, and capability tools; it does not execute shell commands, edit files, browse the web, or deploy services. Set `mode` to `research` to retrieve source links, or `product_design` to develop a phone/electronics product specification. Use `/v1/robotics/plan` for a reviewable simulation proposal.

## Task-aware routing and answer verification

Set `provider` to `auto` to use the task-specific provider priority order. The selected provider and model are returned in every chat response. Set `quality_check: true` on a request to ask the same selected model for a strict second-pass review and correction. This is not an independent audit and adds latency and model usage. It is opt-in; the default is off. The self-hosted Qwen endpoint is not advertised as available until `JAGX_QWEN_LOCAL_ENABLED=true` is explicitly set.

## Compare model providers

A repeatable benchmark pack lives in `evals/`. Start the API and run the same tasks against each configured provider:

~~~bash
python scripts/run_benchmark.py --provider openai --effort high --output results/openai.json
python scripts/run_benchmark.py --provider anthropic --effort high --output results/claude.json
python scripts/run_benchmark.py --provider xai --effort xhigh --output results/grok.json
python scripts/run_benchmark.py --provider auto --category agent --output results/agent.json
python scripts/run_benchmark.py --tasks evals/african-languages.json --provider auto --effort high --output results/african-languages.json
~~~

The runner records outputs, source URLs, model IDs, and latency. Reviewers score the rubrics separately; no unverified automatic winner is declared. Research tasks require a configured Tavily key. See `evals/README.md`.

## Cloudflare-hosted JagX inference

The production API uses two pinned Cloudflare Workers AI routes. General text, coding, mathematics, education, and planning use `@cf/openai/gpt-oss-120b` through the Responses API. Image-bearing requests use `@cf/qwen/qwen3.8-27b`, which was verified with a live image-understanding check. Configure `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` (Workers AI Read permission only), `CLOUDFLARE_AI_MODEL`, and `CLOUDFLARE_VISION_MODEL` in the server environment. Keep the token server-side and never commit it or expose it to browser/mobile clients.

The routing choice is modality-aware: Qwen handles image payloads; GPT-OSS handles text-only requests. The API reports the selected provider/model and the reasoning effort actually applied. Agent mode uses a small server-side allowlist: calculator, project-plan scaffold, and capability lookup. These tools do not access files, shells, the web, deployments, accounts, or devices. Project plans are proposals only; no files are created or changes applied. Live research still requires a configured retrieval key.

## JagX-owned model and independent training

JagX now has a separate scratch-training pipeline in `training/`. Its first experiment trains a small causal language model from random initialization, trains a new tokenizer on a JagX-authored seed corpus, evaluates on a held-out split, and uploads the model and dataset to private Hugging Face repositories. It does not download or load a pretrained model checkpoint. This is a pipeline-validation seed model, not a capable general-purpose replacement.

The API includes a private, OpenAI-compatible endpoint adapter for the JagX-owned checkpoint. It is deliberately disabled until a trained checkpoint is deployed behind an endpoint and configured with `JAGX_OWN_MODEL_ENABLED=true`, `JAGX_OWN_MODEL_BASE_URL`, `JAGX_OWN_MODEL_API_KEY`, and `JAGX_OWN_MODEL_ID`. When configured, automatic text routing prefers this JagX endpoint. The first seed model is text-only, so image requests continue to use a configured vision route. Agent mode keeps its bounded server-side tools.

The older self-hosted Qwen route remains an optional external open-weight route; it is not the JagX-owned model. The real target is an approximately 10B-parameter JagX base model trained from random initialization. The current 11.5M-parameter script is only a pipeline smoke test. The full capability contract—including software/app creation, education and STEM, defensive cybersecurity, African languages, vision, voice, audio/video, research, agents, memory, tool use, robotics, vehicles, and all discussed JagX product workspaces—is documented in `docs/JAGX-10B-CAPABILITY-SPEC.md`. The model programme and staged training plan are documented in `training/README.md`; cost assumptions are in `training/COMPUTE-BUDGET.md`. A text-only 10B checkpoint will not automatically provide every modality: JagX-owned specialist components and permissioned tools must also be built and evaluated.

## Not implemented yet

Native voice/audio, video input, live camera sessions, persistent memory, browser and mouse control, autonomous desktop operation, code execution, multi-agent tool loops, and live robot/vehicle control are not exposed by this first API foundation. They are tracked in the roadmap; camera, microphone, screen, and hardware access must require visible user permission.

## Product principles

1. Evidence before confidence: research answers should show their sources and uncertainty.
2. Model choice is replaceable: providers are adapters, not the product's identity.
3. Tools are permissioned: no arbitrary shell, mouse, camera, or hardware control from a chat response.
4. Simulation before deployment: robotics and vehicle systems must be validated independently.
5. Human accountability: people remain in control of consequential physical, medical, legal, financial, and public-safety decisions.
6. Privacy by design: collect only what a feature needs; camera and microphone access must be visible and user-initiated.

## Safety boundary

This project can support civilian autonomy research, accessibility, industrial inspection, logistics, maintenance, emergency preparedness, translation, and disaster response. It does not implement weapon control, autonomous targeting, or lethal decision-making. Hardware interfaces remain non-actuating by default.

See:
- Advanced capabilities and embodied AI: docs/ADVANCED-CAPABILITIES-AND-EMBODIED-AI.md
- Compute access and research funding: docs/COMPUTE-ACCESS-PLAN.md
- Compute sponsor brief: docs/COMPUTE-SPONSOR-PACKET.md
- Training dataset sourcing and rights review: training/DATASET-SOURCING-PLAN.md
- Hugging Face Jobs runbook: training/HF-JOBS-RUNBOOK.md
- Zero-budget compute access plan: docs/ZERO-BUDGET-COMPUTE-ACCESS.md
- Research compute concept note: docs/RESEARCH-COMPUTE-CONCEPT-NOTE.md
- Free Kaggle GPU notebook: training/kaggle/JagX-Seed-Kaggle-GPU.ipynb
- Reasoning/coding training stage: training/train_reasoning_seed.py
- Held-out maths evaluation: training/evaluate_reasoning_seed.py
- Dataset rights and pinned revisions: training/data-sources.json
- Connect Kaggle to ChatGPT: docs/KAGGLE-CHATGPT-CONNECTION.md
- Architecture: docs/ARCHITECTURE.md
- Safety boundaries: docs/SAFETY-BOUNDARIES.md
- Frontier capability review (24 December 2026): docs/FRONTIER-REVIEW-2026-12-24.md
- Roadmap: docs/ROADMAP.md
- Security review and public-beta gates: docs/SECURITY-REVIEW.md
- Benchmark methodology and tasks: evals/README.md
- African-language evaluation pack: evals/african-languages.json
- Vision test checklist: evals/vision-checklist.md
- Cloudflare deployment and app connection: docs/CLOUDFLARE-DEPLOYMENT.md
- Self-hosted Qwen4 deployment: docs/SELF_HOSTED-QWEN.md
- Fine-tuning data governance: docs/TRAINING-DATA.md

## Development

~~~bash
pytest
python scripts/validate_training_data.py data/jagx-reviewed.jsonl
~~~

JagX AI Sharp — BY JAGX & JRILICENSE.
