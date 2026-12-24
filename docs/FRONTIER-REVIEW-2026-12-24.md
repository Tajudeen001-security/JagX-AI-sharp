# Frontier capability review — 24 December 2026

This is a capability review based on public vendor documentation available on 24 December 2026. Vendor descriptions are not independent benchmark proof. Model APIs, regional availability, prices, and capabilities can change.

## OpenAI — GPT-6.3 Astra

OpenAI's 11 December 2026 release describes GPT-6.3 Astra as its flagship for complex coding, visual design, research, and professional work. The API model page lists text, image, and audio input, and text output. OpenAI documents video understanding through a video-reading tool, persistent reasoning for long tool-using work, and support for the Responses API and Chat Completions. Its announcement says persistent mode can work for up to 24 hours in supported experiences.

Implementation implications:
- The starter gateway now calls the Responses API for GPT-6.3 Astra and supports the model's documented reasoning-effort choices. The current gateway sends text and image content only; native audio/video, video_read, persistent reasoning, hosted shell, file search, code execution, and computer use are not yet wired into the app.
- Native audio/video needs dedicated, permissioned Responses API adapters and media upload/stream handling.
- Long-running tasks need durable task state, checkpoints, budgets, cancellation, and resumption.
- Video needs timestamped frame/audio evidence and citations back to source time ranges.
- Coding needs a sandboxed runner, test output, diffs, and independent review.

Sources:
- https://openai.com/index/introducing-gpt-6-3-astra/
- https://developers.openai.com/api/docs/models/gpt-6.3-astra
- https://developers.openai.com/api/docs/changelog

## Anthropic — Claude Opus 5.6 and Sonnet 5.6

Anthropic announced Opus 5.6 and Sonnet 5.6 on 21 December 2026. Its materials describe improvements in coding, analysis, vision, spatial awareness, interactive simulations, dense charts and documents, 3D design, and computer use. The Opus 5.6 API model page specifies text and image input, a 1M-token context window, and a 128K output limit. Anthropic's current model guidance also lists Fable 5.2 for demanding long-horizon agentic work.

Implementation implications:
- The starter now sends Claude Opus 5.6 requests through Messages API using adaptive thinking and the `output_config.effort` setting. Its public adapter still exposes text and image input only; computer use and tool loops are not connected yet.
- Build vision and spatial reasoning as first-class tasks, not a separate upload widget only.
- Computer use needs a permissioned screen/desktop adapter, visual state checks, action confirmation, and rollback.
- Long-running agents need checkpoints and verification rather than unbounded loops.
- Claude Opus 5.6 requires 30-day data retention unless the organization qualifies for zero data retention; verify the organization's contractual status and data policy before routing sensitive customer or government data to it.

Sources:
- https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6
- https://platform.claude.com/docs/en/models/opus-5-6/overview
- https://platform.claude.com/docs/en/claude_api_primer
- https://www.anthropic.com/claude/fable

## xAI — Grok 4.7 and companion media APIs

xAI's Grok 4.7 documentation describes a model for coding, agentic work, and knowledge work, with text and image input, function calling, structured outputs, reasoning-effort settings, and a 500K context window. Current API documentation uses the Responses API at https://api.grok.com/v1 and recommends reasoning effort levels including xhigh. The xAI API product materials describe separate image, video, and voice APIs, rather than implying all media creation/understanding is one single model.

Implementation implications:
- The starter now uses the Responses API and current api.grok.com base URL for Grok 4.7, with a selectable reasoning-effort setting. Function calling, structured outputs, X search, and code execution are not yet exposed by JagX's gateway.
- Add provider-specific tool/function calling and structured-output contracts.
- Add web and X search as separately permissioned research tools with provenance.
- Treat image, video, and voice as different adapters with separate limits and safety checks.
- Preserve encrypted reasoning state only through provider-supported flows; do not invent or expose hidden chain-of-thought.

Sources:
- https://docs.grok.com/developers/models/grok-4.7
- https://docs.grok.com/developers/grok-4-7
- https://grok.com/product/api
- https://docs.grok.com/developers/models

## Robotics and autonomous systems

The most credible path is not to let a language model directly drive hardware. Use a modular robotics stack and let AI assist with perception, task decomposition, operator interaction, diagnostics, and review.

- Autoware documents a component-based autonomous-driving architecture spanning sensing, multi-sensor perception, localization, planning, control, and simulation.
- ROS 2 lifecycle nodes provide managed start, configure, activate, deactivate, and cleanup states for hardware-facing software.
- NVIDIA Isaac GR00T provides a robotics development platform, reference workflows, and general-purpose robot policies.

Implementation implications:
- Use ROS 2 and simulators as integration targets.
- Keep the safety controller independent from the language model.
- Start with simulation and replayable sensor datasets.
- Add real hardware only after system-level hazard analysis and test evidence.

Sources:
- https://docs.autoware.org/
- https://docs.autoware.org/main/design/autoware-concepts/
- https://docs.ros.org/en/rolling/Tutorials/Demos/Managed-Nodes.html
- https://www.nvidia.com/en-us/industries/robotics/isaac-groot/

## What is not publicly knowable

No vendor can reliably document the full capabilities of unreleased future models. This project should track public releases and use capability tests, not build on rumors or assumed future features.

The product's target should be best verified performance on JagX's own task suite, not an unsupported promise to be better than every AI. The benchmark suite must cover reasoning, research accuracy, coding success, image understanding, long-horizon reliability, tool safety, latency, and total cost.
