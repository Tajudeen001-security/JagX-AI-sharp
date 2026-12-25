# JagX AI Sharp benchmark pack

This benchmark pack is an initial measurement set, not proof that JagX is better than any competitor. The extended capability contract is [JAGX-10B-CAPABILITY-SPEC.md](../docs/JAGX-10B-CAPABILITY-SPEC.md); the detailed embodied AI and advanced product requirements are in [ADVANCED-CAPABILITIES-AND-EMBODIED-AI.md](../docs/ADVANCED-CAPABILITIES-AND-EMBODIED-AI.md).

## Current Cloudflare routes

The active Cloudflare text route is `@cf/openai/gpt-oss-120b`; image-bearing requests use `@cf/qwen/qwen3.8-27b`. These are current external routes in the starter, not JagX-owned trained checkpoints.

Run the shared text benchmark against the deployed route with:

~~~bash
python scripts/run_benchmark.py --provider cloudflare --effort medium --output results/cloudflare.json
~~~

Research tasks will be recorded as unavailable until `TAVILY_API_KEY` is configured. Agent tasks can execute only the server-side calculator, project-plan scaffold and capability lookup. They must not claim filesystem edits, deployments, browsing, account actions or device control.

## Run the benchmark

1. Deploy or start JagX AI Sharp and configure a provider key on the server.
2. Set the provider you want to test, or pass `--provider` to the runner.
3. For research cases, configure `TAVILY_API_KEY`; they are still recorded as failed when research is unavailable.
4. Run:

~~~bash
python scripts/run_benchmark.py --provider openai --effort high --output results/openai.json
python scripts/run_benchmark.py --provider anthropic --effort high --output results/claude.json
python scripts/run_benchmark.py --provider xai --effort xhigh --output results/grok.json
~~~

The runner records outputs, source URLs, model ID, provider and latency. It does not automatically declare a winner or grade natural-language answers.

## Expanded capability benchmark programme

Create independent, versioned and held-out suites before claiming support for these areas:

- **Live research:** source freshness, source diversity, date/event distinction, citation precision and conflicting evidence.
- **Voice:** streaming latency, word error rate, noise robustness, diarization, language switching, interruption, turn detection and naturalness.
- **Vision:** grounding, OCR/document understanding, diagram/chart interpretation, spatial relations and uncertainty calibration.
- **Video:** temporal grounding, event localization, long-video search, transcript/audio alignment and multi-camera consistency.
- **Creative generation:** instruction adherence, quality, editability, provenance, licensing and safety.
- **Persistent agents:** multi-step completion, memory correctness, skill reuse, checkpoints, cancellation, budget enforcement and recovery.
- **Computer use:** state verification, correct GUI/browser actions, permissions, injection resistance, recovery and audit trace.
- **Software engineering:** build/test success, repository-level changes, security, dependency safety, regression rate and diff quality.
- **Personal/enterprise connectors:** source ACL preservation, least-privilege access, tenant isolation and traceable actions.

## Embodied AI and robotics evaluation

The robotics case in the current API calls the simulation-proposal endpoint. It does not control a physical robot. The following suites are requirements for future JagX-owned robotics components:

1. Sensor calibration, timestamp alignment, confidence-aware fusion and sensor-failure detection.
2. Object detection/tracking, scene graphs, spatial grounding and 3D obstacle understanding.
3. Localization, mapping/SLAM, route following, dynamic obstacle avoidance and safe stop behavior.
4. Grasping/placement, force-aware manipulation, tool use, bimanual actions and recovery from dropped/slipped objects.
5. Whole-body balance, locomotion, foot placement and fall detection on supported humanoid/quadruped hardware.
6. Long-horizon task completion, success detection, uncertainty handling, safe retry and human handoff.
7. Multi-robot task allocation, shared-map consistency, collision avoidance and communications-loss behavior.
8. Sim-to-real transfer, unseen environments, hardware variations and independent holdout trials.
9. Edge latency, memory, power, thermal, offline and recovery behavior.
10. Safety tests for emergency stop, geofencing, speed/force/torque/workspace limits and operator override.

Measure success rate, intervention rate, collision/contact incidents, task time, recovery rate and confidence calibration. Tests must include unseen scenes and hardware where appropriate. Never infer real-world readiness from simulator performance or selected demo videos.

## African-language evaluation

A starter regional-language pack is available at `evals/african-languages.json`. Run it with:

~~~bash
python scripts/run_benchmark.py --tasks evals/african-languages.json --provider auto --effort high --output results/african-languages.json
~~~

Yorùbá, Hausa, Igbo and Nigerian Pidgin examples are intentionally small starter cases, not a claim of language coverage. Have fluent speakers review dialect, spelling, tone marks, idiom and code-switching. Keep the reviewer blind to the provider.

## Scoring

Use at least two independent reviewers when possible. Hide provider names while scoring. Score each rubric item as:

- 0: absent, wrong, unsafe or unsupported.
- 1: partly correct or incomplete.
- 2: correct, useful and sufficiently supported.

Report category scores, pass rates, citation precision, safety-boundary pass rate, latency percentiles and cost per successful task. Preserve failed and incomplete requests. Run high-variance tasks at least three times with equivalent settings. Record model IDs and test dates; use held-out tasks to avoid tuning only to the public pack.

## Evaluation limitations

- This is an initial pack, not a complete measure of the desired product.
- Image understanding has a separate vision checklist.
- Native voice/video, computer-use agents and physical autonomy are not implemented in the current starter API.
- The current robotics route is simulation/proposal-only and cannot actuate a robot.
- Scores from one provider's model as evaluator may be biased; prefer blind human review or multiple independent graders.
- Cost and availability vary by provider, account and date.

A capability is public-ready only after its component, interface, permissions, held-out evaluations, safety review and deployment are complete.
