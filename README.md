# JagX AI Sharp

**JagX AI Sharp** is a modular, multimodal AI platform foundation by **JagX & JRILICENSE**.

The goal is a dependable general-purpose intelligence system that can research, reason, code, inspect images, coordinate specialist agents, and connect to approved software and hardware adapters. It is designed to grow from a useful model gateway into a larger platform for engineering, education, science, product design, robotics research, and African public-sector technology.

> **Reality check:** this repository is software infrastructure, not a newly trained frontier foundation model. It does not claim to outperform GPT, Claude, or Grok. That requires original training data, substantial compute, expert evaluation, and repeated safety testing. This project starts by making multiple models, tools, memory, and validation work together.

## What is in this first foundation

- Provider-neutral model gateway for OpenAI-compatible APIs, xAI, and Anthropic.
- Image input for visual question answering and image analysis.
- Optional web research through Tavily, returning source URLs.
- A central agent workflow with explicit modes and bounded behavior.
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

Set at least one provider key in .env before making model requests. You can configure OpenAI, Anthropic, and xAI independently. Model IDs and provider endpoints are configurable; availability and price depend on each provider account.

## Example: chat

~~~bash
curl http://127.0.0.1:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "chat",
    "messages": [{"role": "user", "content": "Explain how a lithium-ion battery works."}]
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
- Architecture: docs/ARCHITECTURE.md
- Safety boundaries: docs/SAFETY-BOUNDARIES.md
- Frontier capability review (24 December 2026): docs/FRONTIER-REVIEW-2026-12-24.md
- Roadmap: docs/ROADMAP.md
- Security review and public-beta gates: docs/SECURITY-REVIEW.md

## Development

~~~bash
pytest
~~~

JagX AI Sharp — BY JAGX & JRILICENSE.
