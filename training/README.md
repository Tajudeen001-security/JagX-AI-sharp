# JagX 10B foundation-model training programme

This is the training programme for JagX's own approximately **10-billion-parameter** foundation model. The target is a new JagX model trained from random initialization, not a fine-tune or relabelled copy of an external pretrained checkpoint.

The complete capability contract is in [JAGX-10B-CAPABILITY-SPEC.md](../docs/JAGX-10B-CAPABILITY-SPEC.md). It covers reasoning, education, STEM, full-stack and native app engineering, Qorvexa/JRILICENSE, defensive cybersecurity, science and data work, Nigerian/African language support, research, multimodal perception and generation, voice, agents, tools, memory, robotics, vehicles, and the JagX product ecosystem.

## Important status distinction

- **10B is the actual target.** The final parameter count, architecture, context length, tokenizer, and training recipe must be finalized and benchmarked before full-scale pretraining.
- The current 11.5M-parameter script is only a pipeline smoke test. It can validate data processing, training, checkpoint export, and Hub upload; it is not the final model or a product-quality assistant.
- No 10B training run has started. Do not describe the target model as trained, uploaded, deployed, or working until logs and artifacts prove each stage.
- Do not load another company's pretrained weights into the JagX base model. Optional external-model comparisons belong in a separate evaluation harness, not the independent production runtime.

## Current pipeline smoke test

- Training method: causal language-model training from random initialization.
- Base checkpoint: none; no pretrained model weights are downloaded or loaded.
- Tokenizer: trained from the same JagX-authored seed corpus.
- Architecture: small GPT-2-style decoder used only to exercise the pipeline.
- Training data: deterministic starter examples authored in the training script; no private user messages and no external training text.
- Target: Hugging Face Jobs, GPU flavor t4-small.
- Artifacts: private model repository jagwax/JagX-Seed-Model and private dataset repository jagwax/JagX-Training-Corpus.

The smoke test must verify tokenization, random initialization, gradient updates, held-out evaluation, checkpoint export, and Hub upload. It must not be presented as evidence of broad intelligence.

## 10B training stages

1. **Data governance and corpus construction:** collect properly licensed or internally authored text and code; record source, license, language, date, and permitted use; deduplicate; filter low-quality and unsafe material; keep evaluation sets isolated.
2. **Tokenizer and architecture validation:** test vocabulary coverage, sequence packing, context-length strategy, embedding design, normalization, attention implementation, positional encoding, and actual parameter count.
3. **Distributed trainer:** implement multi-GPU and multi-node execution as needed, BF16/FP16 support where appropriate, gradient accumulation, parallelism strategy, checkpoint sharding, restart recovery, metrics, and experiment tracking.
4. **Measured scaling tests:** profile data throughput, GPU utilisation, memory, tokens/second, loss curves, checkpoint time, and cost on the intended hardware. Do not extrapolate from the tiny smoke test alone.
5. **Full from-scratch pretraining:** train the finalized approximately 10B base model with a justified token budget and a secured compute budget.
6. **Post-training:** run separate supervised instruction tuning, reasoning/math, code and software-engineering, tool-use, multilingual, safety, and preference-optimization stages. Keep datasets and metrics versioned.
7. **JagX-owned multimodal components:** develop and evaluate vision, audio perception, speech generation, video understanding, embeddings/retrieval, and image/audio/video generation. A text-only 10B decoder does not automatically provide these capabilities.
8. **Integration and release:** connect permissioned tools, browser, code sandbox, file pipeline, memory, specialist agents, and product workspaces. Verify the independent production configuration with external model routes disabled.
9. **Release gates:** run held-out benchmarks, multilingual human review, code execution tests, tool permission tests, privacy/security red-teaming, and modality-specific evaluation. Publish limitations.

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

See [COMPUTE-BUDGET.md](COMPUTE-BUDGET.md) for the first smoke test's time limit and cost, and a separate illustrative estimate for the 10B target.
