# JagX AI Sharp roadmap

## Phase 0 — foundation (current repository baseline)

- [x] Public repo and technical structure.
- [x] Provider gateway for OpenAI, Anthropic, and xAI.
- [x] Text and image input.
- [x] Optional web research connector with source URLs (production search is inactive until `TAVILY_API_KEY` is configured).
- [x] Engineering mode and proposal-only robotics API.
- [x] Upload validation, metadata stripping, API key middleware, docs, and starter tests.
- [x] Initial cross-provider benchmark tasks, rubrics, and result runner.
- [x] Self-hosted OpenAI-compatible Qwen4 provider adapter (server deployment remains operator-managed).
- [x] Cloudflare Workers AI provider adapter for JagX app backends.
- [x] Task-aware `auto` provider routing with explicit fallback controls.
- [x] Optional same-model answer verification pass for higher-assurance responses.
- [x] Enable bounded server-side agent tools through direct Workers AI: calculator, project-plan scaffold, and capability lookup only.
- [ ] Complete and verify the optional legacy Cloudflare Worker secret bridge; the direct REST text/vision routes are the active production path.
- [x] Run an installed-environment test suite, lint checks, and Python compilation.
- [x] Add deployment configuration, API authentication, and upload validation.
- [ ] Add distributed API rate limits and structured request tracing for the Vercel backend.
- [ ] Add independent cross-model review with explicit data-sharing consent and separate cost budgets.

## Current production status

- Text and coding requests use Cloudflare GPT-OSS 120B through the Responses API.
- Image-bearing requests route to Cloudflare Qwen 3.8 27B; a live image-colour check passed.
- The API rejects incomplete/truncated outputs instead of treating them as finished answers.
- Requested high/xhigh reasoning is currently mapped to medium for reliable completion on the selected models; the applied level is returned in response metadata.
- Research requests return unavailable until a server-side retrieval key is configured.
- Agent mode can call the server-side calculator, project-plan scaffold, and capability lookup. It cannot access files, shells, the web, deployments, accounts, or devices.
- Native audio/video, browser or mouse control, and direct device/robot actuation are not implemented.

## Phase 1 — useful daily assistant

- Streaming chat and conversation persistence with user-controlled deletion.
- Retrieval-augmented knowledge with source indexing, chunking, and citation mapping.
- Model router based on task type, quality evaluation, latency, and cost.
- Better provider adapters with tool/function calling and structured output.
- File ingestion for PDF, DOCX, spreadsheets, code repositories, and diagrams.
- Evaluation dashboard that compares outputs against verified answer keys.

## Phase 2 — specialist agent team

- Research agent: plan searches, compare sources, resolve disagreements, cite claims.
- Coding agent: inspect repos, create a plan, edit in a sandbox, run tests, produce diffs.
- Science/data agent: reproducible analysis, charts, calculations, notebooks, and model evaluation.
- Product/hardware design agent: requirements, component research, CAD/PCB export workflows, simulation.
- Reviewer agent: independent critique, edge cases, test generation, and provenance checking.
- Long-running task manager with budgets, checkpoints, resumability, and cancellation.

## Phase 3 — real multimodal experience

- Native audio input/output with streaming speech and interruption support.
- Video understanding with selected frames, timestamps, and audio transcript alignment.
- User-started live camera sessions with visible capture state and no default recording.
- Visual workspace with charts, diagrams, 3D previews, and image-generation adapters.
- Document and screen understanding with explicit access permissions.

## Phase 4 — computer-use and approved device tools

- Desktop bridge with visible session consent, bounded action allowlists, and step-by-step confirmation.
- Browser automation in an isolated session with per-domain permissions.
- Read-only device diagnostics first; actions remain proposals until a human approves them.
- Audit log, rate limits, revocation, secure pairing, and replayable task traces.

## Phase 5 — robotics and autonomous mobility research

- ROS 2 integration in a simulator.
- Gazebo/Isaac Sim/Autoware connectors with replayable sensor logs.
- Perception and scene description, object tracking, localization support, path proposals, and diagnostics.
- Hardware-in-the-loop validation and independent safety controller.
- Small-scale supervised pilots for civilian inspection, agriculture, logistics, and accessibility.

No deployment to public roads or safety-critical machinery without qualified engineering teams, regulatory approval, hazard analysis, and independent test evidence.

## Phase 6 — JagX-owned 10B foundation model and capability family

- [ ] Freeze the 10B capability contract in docs/JAGX-10B-CAPABILITY-SPEC.md and convert every capability into held-out evaluation tasks.
- [ ] Build the licensed, deduplicated, multilingual training corpus with provenance and rights records; exclude private user conversations unless users separately contribute them under an explicit documented policy.
- [ ] Finalize a roughly 10B-parameter architecture, tokenizer, context strategy, and parameter-count verification.
- [ ] Implement and benchmark distributed training, mixed precision, parallelism, checkpointing, restart recovery, and experiment tracking.
- [ ] Complete the small scratch-training smoke test only as a pipeline check; do not treat it as a capability model.
- [ ] Measure real throughput and cost on target multi-GPU hardware before approving full pretraining.
- [ ] Pretrain the JagX base model from random initialization. Do not load third-party pretrained model weights.
- [ ] Run separately measured instruction, reasoning, maths, code, multilingual, tool-use, safety, and preference-optimization stages.
- [ ] Build the JagX-owned vision, audio perception, speech, video, embedding/retrieval, and media-generation components needed for multimodal capability.
- [ ] Implement permissioned browser, file, coding sandbox, memory, specialist agents, connectors, and project workspaces.
- [ ] Test the independent production profile with external foundation-model routes disabled.
- [ ] Publish benchmark results, data provenance, model limitations, safety results, and rollback instructions before public release.

A 10B parameter count does not guarantee intelligence or multimodal capability. The model family, tools, training data, and each shipped feature must pass independent evaluation. The compute estimate is documented in training/COMPUTE-BUDGET.md.

## Phase 7 — advanced agentic, multimodal and embodied JagX

- [ ] Live web and approved social-source search with freshness, citation and alerting.
- [ ] Natural streaming voice, speech transcription, speech generation, interruption and multilingual support.
- [ ] Video understanding, timestamped event search, audio/video alignment and creative media generation.
- [ ] Persistent user-owned agent workspaces with scoped memory, skills, connectors/MCP, subagents, computer-use sandbox and long-running checkpoints.
- [ ] Document, spreadsheet, presentation, email, calendar and project-tool workflows with explicit approvals.
- [ ] JagX-owned perception, spatial reasoning and vision-language-action (VLA) research for robotics.
- [ ] ROS 2 integration, simulator/digital-twin support, sensor replay and hardware-in-the-loop evaluation.
- [ ] Humanoid, manipulator, wheeled, quadruped, assistive, agricultural, warehouse and civilian inspection robot profiles.
- [ ] Sensor fusion, 3D scene understanding, mapping/SLAM, localization, navigation, manipulation, whole-body balance and skill learning.
- [ ] Multi-robot task allocation, fleet monitoring, communication-loss behavior and operator handoff.
- [ ] Edge deployment, offline-safe behavior, secure device identity, signed skill/model updates and runtime health monitoring.
- [ ] Smart-home, wearable, AR/VR, in-car assistant and connected-device integrations using device-specific permission scopes.
- [ ] Independent safety-controller interfaces, emergency-stop validation, risk assessments and supervised hardware trials.
- [ ] Publish modality-specific and robotics benchmark results before enabling each capability.

Do not treat product inspiration, simulation success or a demonstration as proof of production readiness.
