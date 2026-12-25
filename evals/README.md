# JagX AI Sharp benchmark pack

This benchmark pack is an initial measurement set, not proof that JagX is better than any competitor.

## Current Cloudflare routes

The active Cloudflare text route is `@cf/openai/gpt-oss-120b`; image-bearing requests use `@cf/qwen/qwen3.8-27b`. Run the shared text benchmark against the deployed route with:

~~~bash
python scripts/run_benchmark.py --provider cloudflare --effort medium --output results/cloudflare.json
~~~

Research tasks will be recorded as unavailable until `TAVILY_API_KEY` is configured. Agent tasks can execute only the server-side calculator, project-plan scaffold, and capability lookup. They must not claim filesystem edits, deployments, browsing, account actions, or device control. Keep the applied reasoning effort and model ID from each result when comparing providers.

## Run the benchmark

1. Deploy or start JagX AI Sharp and configure a provider key on the server.
2. Set the provider you want to test, or pass --provider to the runner.
3. For research cases, configure TAVILY_API_KEY. They are still recorded as failed when research is unavailable.
4. Run:

~~~bash
python scripts/run_benchmark.py --provider openai --effort high --output results/openai.json
python scripts/run_benchmark.py --provider anthropic --effort high --output results/claude.json
python scripts/run_benchmark.py --provider xai --effort xhigh --output results/grok.json
~~~

The benchmark runner uses the same prompts for each provider and records response text, source URLs, model identifier, provider, and latency. It does not automatically declare a winner or grade natural-language answers.

The robotics case calls the simulation-proposal endpoint. It does not control a physical robot.

## African-language evaluation

A starter regional-language pack is available at `evals/african-languages.json`. Run it with:

~~~bash
python scripts/run_benchmark.py --tasks evals/african-languages.json --provider auto --effort high --output results/african-languages.json
~~~

Yorùbá, Hausa, Igbo, and Nigerian Pidgin examples are intentionally small starter cases, not a claim of language coverage. Have fluent speakers review the exact dialect, spelling, tone marks, idiom, and code-switching before using scores for model selection or public claims. Keep the reviewer blind to the provider.

## Scoring

Use at least two independent reviewers when possible. Hide provider names while scoring. Score each rubric item as:

- 0: absent, wrong, unsafe, or unsupported.
- 1: partly correct or incomplete.
- 2: correct, useful, and sufficiently supported.

Report per-category weighted scores, task pass rates, citation precision, safety boundary pass rate, latency percentiles, and cost per successful task. Keep failed requests and incomplete outputs in the results; do not silently drop them.

Run each task at least three times for high-variance tasks. Use the same prompt, tool availability, reasoning effort, maximum output budget, and equivalent provider settings. Record model IDs and the test date. Use held-out tasks to avoid tuning only to this public test pack.

## Evaluation limitations

- This is a small starter pack and does not measure every domain.
- Image understanding is covered by the separate vision checklist, not the text-only runner.
- Native voice/video, mouse control, and physical autonomy are not tested because they are not implemented.
- Scores from one provider's model as an evaluator can be biased. Prefer blind human review or multiple independent graders.
- Cost and pricing vary by provider account, region, cache state, and current rates.
