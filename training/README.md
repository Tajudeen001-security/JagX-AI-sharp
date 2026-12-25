# JagX model training

This directory starts JagX's independent model-training programme.

## First experiment: JagX Seed Model 0.1.0

- Training method: causal language-model training from random initialization.
- Base checkpoint: none; no pretrained model weights are downloaded or loaded.
- Tokenizer: trained from the same JagX-authored seed corpus.
- Architecture: a small GPT-2-style decoder with a JagX-owned configuration.
- Training data: deterministic starter examples authored in the training script; no private user messages and no external training text.
- Target: Hugging Face Jobs, GPU flavor t4-small.
- Artifacts: private model repository jagwax/JagX-Seed-Model and private dataset repository jagwax/JagX-Training-Corpus.

The first run is deliberately small. It validates tokenization, random initialization, gradient training, held-out evaluation, checkpoint export, and Hub upload. It is not a claim that a small model can replace a strong general assistant. The separate `evaluate_seed.py` command loads only local checkpoint files and reports diagnostic arithmetic and answer-marker results; it does not download another model.

## Run

Use a Hugging Face Job with GPU access and secure token forwarding:

~~~bash
JAGX_MODEL_REPO=jagwax/JagX-Seed-Model \
JAGX_DATASET_REPO=jagwax/JagX-Training-Corpus \
JAGX_MAX_STEPS=80 \
python training/train_from_scratch.py
~~~

Never commit the Hub token to GitHub. Keep the model and data repositories private until reviewed.

## Evaluate a trained checkpoint

~~~bash
python training/evaluate_seed.py --model-path /path/to/jagx-checkpoint --output results/jagx-seed-evaluation.json
~~~

A result marked `not_ready` must not be used for production inference. Even a higher score only moves the checkpoint to human review; it does not automatically approve release.

See [COMPUTE-BUDGET.md](COMPUTE-BUDGET.md) for the first T4 experiment's time limit, cost ceiling, minimum HF credit top-up, and a separate illustrative compute estimate for the later 2B model.

## Scale-up gates

1. Verify the complete scratch-training path and held-out loss.
2. Expand the authored curriculum across mathematics, programming, cybersecurity, science, product design, research methods, and Nigerian/African context. Every source needs provenance and rights documentation.
3. Build independent evaluations, contamination checks, safety red-teaming, multilingual human review, and regression tests.
4. Increase architecture and token count only when validation curves and an approved compute budget justify it.
5. Add instruction tuning, preference optimisation, tool-use training, and multimodal branches as separately evaluated stages.
6. Host the JagX-owned checkpoint behind a private inference endpoint and route JagX AI to it only after release gates pass.

A capable 2B-parameter model requires vastly more diverse, high-quality training tokens and compute than this seed experiment. The 2B target remains a later scale-up milestone.
