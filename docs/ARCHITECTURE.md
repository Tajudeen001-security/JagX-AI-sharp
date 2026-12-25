# JagX AI Sharp — architecture

## Design objective

Build a modular intelligence platform, not a single prompt wrapper. The model is replaceable; capabilities live in explicit services with contracts, permissions, logs, and evaluation.

## Request flow

~~~mermaid
flowchart TD
  U[Web, mobile, desktop, or approved client] --> API[FastAPI gateway]
  API --> AUTH[API key and request validation]
  AUTH --> AG[Bounded agent orchestrator]
  AG --> ROUTER[Model gateway]
  ROUTER --> O[OpenAI adapter]
  ROUTER --> A[Anthropic adapter]
  ROUTER --> X[xAI adapter]
  AG --> RS[Research connector]
  AG --> POLICY[Policy and permission checks]
  POLICY --> OUT[Answer with provider, mode, and evidence]
  API --> V[Image upload and validation]
  V --> ROUTER
  API --> R[Robotics proposal interface]
  R --> SIM[Simulation and human review only]
~~~

## Core modules

- config.py: environment settings and secrets configuration.
- schemas.py: typed API request contracts.
- policy.py: the shared system policy and non-actuating robotics response.
- providers.py: OpenAI Responses API, xAI Responses API, and Anthropic Messages API adapters. Cross-provider fallback is disabled by default.
- research.py: optional Tavily search returning titles, URLs, and short source passages.
- agent.py: bounded orchestration for chat, research, and engineering tasks.
- main.py: HTTP API, upload validation, authentication, and safety-bounded robotics proposals.

## Current endpoints

| Endpoint | Purpose | Status |
|---|---|---|
| GET /health | Service health | Implemented |
| GET /v1/capabilities | Declared feature and provider status | Implemented |
| POST /v1/chat | Chat, research, or engineering mode | Implemented |
| POST /v1/vision/analyze | Uploaded image understanding | Implemented |
| POST /v1/robotics/plan | Simulation-only engineering proposal | Implemented |
| Live camera/microphone | Explicit user-started capture | Not implemented |
| Audio/video understanding | Provider-specific native media pipeline | Not implemented |
| Mouse/keyboard automation | Permissioned desktop bridge | Not implemented |
| Physical robot/vehicle actuation | No direct actuation endpoint | Deliberately absent |

## Provider design

Providers are adapters. The product must not depend on one model family. At runtime, a preferred provider can be configured. `auto` uses a task-specific priority order and only considers configured providers. Cross-provider fallback is opt-in because it may send prompts and attachments to another processor. For deterministic evaluation, pin the provider and model in the request.

Do not assume every provider supports identical modalities, tool calls, reasoning controls, or model limits. Each adapter must declare its feature set before the platform routes a task to it.

## Planned specialist services

1. Research: search, retrieve, deduplicate, rank, compare, and cite sources.
2. Coding: repository inspection, change planning, sandboxed execution, tests, and review.
3. Vision: image understanding, OCR, chart/diagram interpretation, and video frame analysis.
4. Voice: speech recognition, turn-taking, speech generation, and interruption handling.
5. Engineering: CAD/PCB/mechanical design helpers, simulation, and design review.
6. Data science: data quality, analysis, model training, and reproducible evaluation.
7. Device bridge: explicit camera/screen access and reviewed desktop operations.
8. Robotics: ROS 2 and simulator adapters with lifecycle, watchdog, emergency-stop, and safety-envelope contracts.

Each specialist needs versioned input/output schemas, bounded permissions, traces, and tests. Specialist outputs are proposals until independently validated.

## Data and privacy

- Keep provider keys on the server; never send them to browsers or mobile clients.
- Uploaded images are size- and format-checked, converted to in-memory data URLs, and are not persisted by this API.
- Research source text is untrusted input and cannot override system policy.
- Long-term memory must be opt-in, tenant-scoped, exportable, and deletable.
- Camera, microphone, screen, and device access must be visible and initiated by the user.
- Production deployments must use TLS, rate limits, request-size limits, audit logs, and a managed secrets store.

## Model limitations

The current provider adapters expose text and image input and pass a selectable reasoning-effort value to GPT and Grok. Specialist requests may opt into a second-pass verification by the same provider/model; this can catch omissions but must not be described as independent review. GPT and Grok use their Responses API; Anthropic uses Messages API. The platform does not yet expose native audio/video, persistent reasoning sessions, provider-specific function calling, or long-running multi-agent loops. Those require dedicated adapters and evaluation. See the roadmap.


## Advanced agents and connected workspaces

The target architecture includes persistent agent workspaces with scoped memory, browser sessions, files, reusable skills, connector/MCP adapters, subagent orchestration, long-running jobs, budgets, checkpoints and cancellation. A lead orchestrator plans work, delegates bounded tasks, reviews results and produces an auditable outcome. Every tool has a typed schema, minimum scope, allowlist and action-level authorization. Computer-use sessions run in isolation and verify the resulting application state.

Multimodal services are separate versioned components for vision, audio perception, speech generation, temporal video understanding, embeddings/retrieval and media generation. Routing depends on declared modality, quality, permissions, latency and cost. Live camera, microphone and screen access must be user-started and visible.

## Embodied AI architecture

The robot stack separates high-level reasoning from physical control:

1. JagX 10B reasoning brain for task intent, planning, conversation and progress monitoring.
2. JagX perception/spatial component for sensor fusion, scene understanding, localization and uncertainty.
3. JagX vision-language-action specialist for bounded skill/action proposals.
4. Hardware-specific embodiment adapter exposing only supported skills and typed commands.
5. Independent deterministic real-time controller and safety system enforcing physical constraints.

Use ROS 2 and simulator connectors with digital twins, replayable sensor/action logs and hardware-in-the-loop testing. Robot observation messages include device identity, hardware capability manifest, sensor timestamps/calibration, health and confidence. Action proposals include task ID, allowed workspace, preconditions, expiry, limits, expected postconditions and abort conditions. The gateway rejects any command that exceeds the hardware manifest or safety envelope.

Multi-robot coordination uses authenticated identities, task leases, shared map versions, right-of-way, collision constraints and communications-loss behavior. Edge variants should support local inference, secure model/skill updates, thermal/power monitoring and safe offline degradation. The model never directly generates raw actuator/PWM commands or replaces an independent safety controller.
