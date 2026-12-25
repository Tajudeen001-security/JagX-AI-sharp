# JagX 10B foundation-model training programme

This is the training programme for JagX's own approximately **10-billion-parameter** foundation model. The target is a new JagX model trained from random initialization, not a fine-tune or relabelled copy of an external pretrained checkpoint.

The full capability contract is in [JAGX-10B-CAPABILITY-SPEC.md](../docs/JAGX-10B-CAPABILITY-SPEC.md). The advanced product and embodied AI programme is in [ADVANCED-CAPABILITIES-AND-EMBODIED-AI.md](../docs/ADVANCED-CAPABILITIES-AND-EMBODIED-AI.md).

## Important status distinction

- **10B is the actual base-model target.** The final parameter count, architecture, context length, tokenizer, and training recipe must be finalized and benchmarked before full-scale pretraining.
- The current 11.5M-parameter script is only a pipeline smoke test. It validates pipeline mechanics, not general intelligence.
- No 10B training run has started. Do not describe the target model as trained, uploaded, deployed, or working until logs and artifacts prove each stage.
- Do not load another company's pretrained weights into the JagX base model. External models may be used only in a separate, consent-controlled evaluation harness—not as hidden runtime fallback.
- A text-only 10B model does not automatically become a robot controller, speech model, video generator or image model. Those require dedicated JagX-owned or appropriately licensed components and their own evaluation.

## Current pipeline smoke test

- Training method: causal language-model training from random initialization.
- Base checkpoint: none; no pretrained model weights are downloaded or loaded.
- Tokenizer: trained from the same JagX-authored seed corpus.
- Architecture: small GPT-2-style decoder used only to exercise the pipeline.
- Training data: deterministic starter examples authored in the training script; no private user messages and no external training text.
- Target: Hugging Face Jobs, GPU flavor t4-small.
- Artifacts: private model repository jagwax/JagX-Seed-Model and private dataset repository jagwax/JagX-Training-Corpus.

The smoke test verifies tokenization, random initialization, gradient updates, held-out evaluation, checkpoint export and Hub upload. It is not a capability model.

## 10B text-model training stages

1. **Data governance:** collect properly licensed or internally authored text and code; record source, license, language, date and permitted use; deduplicate; filter low-quality and unsafe material; keep evaluation sets isolated.
2. **Coverage:** develop balanced data for conversation, reasoning, mathematics, STEM, programming, software engineering, cyber defence, business, research, multilingual/African languages, tool use, planning and safety.
3. **Tokenizer and architecture:** test vocabulary coverage, sequence packing, context strategy, embeddings, normalization, attention implementation, positional encoding and exact parameter count.
4. **Distributed trainer:** implement multi-GPU and multi-node execution as required, precision strategy, gradient accumulation, parallelism, checkpoint sharding, restart recovery, metrics and experiment tracking.
5. **Measured scaling:** profile data throughput, utilization, memory, tokens/second, loss curves, checkpoint time and costs on intended hardware.
6. **Full pretraining:** train the finalized approximately 10B base model from random initialization using a justified token budget and secured compute budget.
7. **Post-training:** separate instruction tuning, reasoning/math, code/software engineering, tool-use, multilingual, safety and preference-optimization stages. Maintain dataset and metric versions.

## JagX-owned multimodal and embodied model family

Plan and train/evaluate separate components rather than assuming the text model can do everything:

- Vision encoder/reasoner for images, screenshots, spatial understanding and scene perception.
- Audio speech-recognition model for streaming transcription, noisy environments, speaker turns and multilingual code-switching.
- JagX text-to-speech model for natural streaming speech and expressive output.
- Temporal video model for event localization, action understanding and audio/video alignment.
- Image/video/audio generation models with provenance and rights checks.
- Embedding/retrieval models for long-term project and document knowledge.
- Robot spatial/perception model for sensor fusion, scene graphs, localization and object states.
- Robot vision-language-action model for bounded skill/action outputs, trained from authorized demonstrations, simulation trajectories and teleoperation logs.
- Edge variants for approved devices that need low-latency, offline operation.

Robot training corpora must record sensor calibration, timestamps, embodiment/hardware, action schema, operator authorization, environment, task goal, success/failure and safety interventions. Use simulation and real-world data with rights documentation. Do not collect private home/camera/voice data without explicit informed consent.

## Tool and agent behaviour training

Create supervised and preference datasets for:
- Planning before complex edits and presenting diffs.
- Selecting and calling typed tools with minimum required permissions.
- Checking tool results and distinguishing planned, attempted, succeeded and failed actions.
- Parallel subagent delegation, disagreement resolution and final synthesis.
- Persistent memory retrieval, correction, user control and forgetting/deletion requests.
- Research citation quality and current-information verification.
- Computer-use state verification and secure recovery.
- Robot task decomposition, stop conditions, uncertainty, safe handoff and operator communication.

Tool execution must remain controlled by deterministic authorization software, not learned text instructions alone.

## Run the pipeline smoke test

Use a Hugging Face Job with GPU access and secure token forwarding:

~~~bash
JAGX_MODEL_REPO=jagwax/JagX-Seed-Model \
JAGX_DATASET_REPO=jagwax/JagX-Training-Corpus \
JAGX_MAX_STEPS=80 \
python training/train_from_scratch.py
~~~

Never commit a Hugging Face token to GitHub. Keep model and data repositories private until reviewed.

## Evaluate a trained smoke-test checkpoint

~~~bash
python training/evaluate_seed.py --model-path /path/to/jagx-checkpoint --output results/jagx-seed-evaluation.json
~~~

A result marked `not_ready` must not be used for production inference. Even a higher score only moves the checkpoint to human review.

See [COMPUTE-BUDGET.md](COMPUTE-BUDGET.md) for the smoke test's time limit and cost and the separate illustrative 10B compute estimate.
