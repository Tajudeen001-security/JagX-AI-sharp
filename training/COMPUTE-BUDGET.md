# JagX training compute and budget

Last reviewed: 2026-12-25

This is a planning estimate, not a completed training result. Hugging Face Jobs has not started the first model run because the connected account received HTTP 402 for the required compute billing/credit setup.

## A. First seed experiment

Current script configuration:

- Newly initialized GPT-2-style decoder; no pretrained checkpoint.
- 6 transformer layers, hidden size 384, 6 attention heads.
- Vocabulary target 2,048; sequence length 256.
- Approximately 11.5 million parameters when the full 2,048-token vocabulary is reached (actual tokenizer vocabulary may be smaller).
- 80 optimizer steps, per-device batch 4, gradient accumulation 4, evaluation every 40 steps.
- One Hugging Face T4-small GPU.
- Private model and corpus repositories.

This is an end-to-end training-pipeline test. It is not the planned 2B-parameter JagX model and it is not expected to replace a frontier assistant.

### Time estimate

Planning estimate for the complete first job: approximately 5–12 minutes once the Job has started, including Python imports, tokenizer/data preparation, training, evaluation, and small artifact uploads. Actual elapsed time depends on queue/startup, dependency setup, image pulls, and upload throughput. Hugging Face states that the build phase is not billed; Starting and Running are billed by the minute.

The Job will have a hard 20-minute timeout. If the whole 20 minutes were billed on T4-small, the GPU cost ceiling would be:

- T4-small: $0.40/hour = about $0.006667/minute.
- 5 minutes: about $0.033.
- 12 minutes: about $0.080.
- 20-minute timeout: about $0.134.

No exposed network port is requested, so the exposed-port surcharge does not apply. If the run fails or times out, inspect the logs before retrying; do not repeatedly relaunch blindly.

## B. Credit top-up recommendation

The official Hugging Face credits-purchase API specifies a minimum purchase of $5 and a maximum of $5,000. A $5 credit purchase is more than enough for this 20-minute seed experiment: at the T4-small rate it represents roughly 12.5 hours of GPU time before other billable compute services are used.

Indicative conversion on 2026-12-25: $5 is approximately ₦6,980 at about ₦1,396 per USD. This is a mid-market estimate only; the card issuer's exchange rate, foreign-transaction fees, and any checkout taxes may increase the final amount.

Recommended first top-up: **$5 only**. Do not buy $50 or upgrade to PRO just to run this small seed experiment. Confirm the checkout total before approving the transaction. Do not enable automatic recharge for the first run.

The connected Hugging Face account currently reports the Free (non-PRO) tier. Its current credit balance could not be read through the available account connection, and the prior Job requests returned HTTP 402. The connected OAuth permissions also do not include billing-write access, so this workflow cannot create or confirm a credit purchase on the user's behalf. A user must add the credit from Hugging Face billing settings and confirm checkout personally.

## C. Later 2B-parameter model: different budget class

The seed experiment's $0.14 timeout cap must not be confused with a 2B model pretraining budget.

For a rough compute scenario, assume:
- 2 billion dense model parameters.
- 20 training tokens per parameter as an illustrative compute-optimal starting point, or about 40 billion tokens.
- Dense-transformer training compute approximated by 6 × parameters × training tokens.
- One A100 GPU at the published $2.50/hour rate and 312 BF16 TFLOP/s peak.

This gives about 4.8 × 10^20 FLOPs. The unrealistic 100%-of-peak lower bound is around 427 hours on one A100. At 50% sustained peak, it is around 855 hours / 36 days / $2,137 in GPU time; at 35%, around 1,221 hours / 51 days / $3,053. At 25%, around 1,709 hours / 71 days / $4,274.

These are illustrative compute-only estimates, not a quote or a decision to spend. Real training may require more tokens, more evaluation, checkpoint storage, dataset filtering, data-loader tuning, restarts, distributed training overhead, and independent safety/quality work. Some model families and training recipes use substantially more than 20 tokens per parameter. A real 2B programme needs a dataset plan, benchmark targets, and a measured hardware throughput test before an actual budget is approved.

## D. Release gates

1. Run the small T4 seed experiment with the 20-minute timeout.
2. Verify checkpoint and corpus uploads, no pretrained weights loaded, and train/validation loss.
3. Run `training/evaluate_seed.py` on the local checkpoint.
4. Perform human scoring, held-out tests, safety review, and contamination/provenance checks.
5. Only then decide whether to expand data, parameters, and compute.

A falling training loss is not sufficient evidence that the model is a useful or safe assistant.
