# JagX 10B Hugging Face Jobs runbook

**Status:** prepared, not launched. No dataset shards or model weights are present, and no GPU job has started.

## Preconditions

Do not submit the full training job until all of the following are true:

1. An approved, pinned and reviewed corpus has been uploaded to the private dataset repository.
2. The tokenizer and token streams pass the CPU-only training preflight.
3. The dataset volume can supply the tokenizer, all three token streams and the corpus manifest.
4. The checkpoint bucket/storage plan has enough capacity for at least three sharded FSDP checkpoints, optimizer states, logs and final artifacts. The bucket currently has zero files.
5. A funded GPU allocation and an explicit maximum spend are available.
6. A short multi-GPU smoke run with two optimizer steps passes; resume/restart is verified.

The current private Hub free-storage allowance is insufficient for the planned corpus. Do not launch a full job against empty or incomplete mounts.

## Volume layout

Mount the reviewed pretraining dataset read-only:

    hf://datasets/jagwax/JagX-10B-Pretraining-Corpus:/data:ro

Expected:
- /data/tokenizer/
- /data/token-streams/train.bin
- /data/token-streams/validation.bin
- /data/token-streams/test.bin
- /data/token-streams/packing_manifest.json
- /data/pretraining-manifest.json

Mount the checkpoint bucket read-write:

    hf://buckets/jagwax/JagX-10B-Training-Checkpoints:/training-outputs

Persistent output directory:

    /training-outputs/jagx-10b-run

Never put Hub tokens in command arguments or GitHub source. Use Hugging Face Jobs token forwarding or secret injection.

## Stage 1: 4-GPU distributed smoke run

Only after the data and volumes are ready, use a short Job on a 4-GPU BF16-capable cluster. Set a two-step training run, save and evaluate at step two, upload only to the private model repository, then start a second short Job to verify checkpoint resume from the bucket. The smoke run is not useful pretraining and is not a quality result.

Conceptual command:

~~~bash
git clone --depth 1 https://github.com/Tajudeen001-security/JagX-AI-sharp.git /work
python -m pip install -e "/work[training]"
torchrun --standalone --nnodes=1 --nproc_per_node=4 \
  --module training.pretrain_fsdp \
  --config /work/training/configs/jagx-10b-proposal.json \
  --tokenizer-dir /data/tokenizer \
  --data-dir /data/token-streams \
  --corpus-manifest /data/pretraining-manifest.json \
  --output-dir /training-outputs/jagx-10b-smoke \
  --max-steps 2 --save-steps 2 --eval-steps 2 \
  --hub-model-repo jagwax/JagX-10B-Base
~~~

Before proceeding, confirm random initialization, exact parameter count of 10,133,803,008, finite loss, validation and test metrics, persisted checkpoints, and successful resume from a second Job.

## Stage 2: full pretraining in resumable Jobs

For every full-training Job, keep the same model config, tokenizer, corpus, output directory, total token budget, derived total step count and scheduler settings. The trainer derives the same max step count from the config when --max-steps 0 is used. Do not change this total between Jobs.

First Job:

~~~bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  --module training.pretrain_fsdp \
  --config /work/training/configs/jagx-10b-proposal.json \
  --tokenizer-dir /data/tokenizer \
  --data-dir /data/token-streams \
  --corpus-manifest /data/pretraining-manifest.json \
  --output-dir /training-outputs/jagx-10b-run \
  --max-steps 0 --save-steps 100 --eval-steps 1000 \
  --hub-model-repo jagwax/JagX-10B-Base
~~~

Subsequent Jobs use the same command and add:

~~~bash
--resume-latest
~~~

The Job timeout is a wall-clock segment limit, not the training token budget. The trainer saves model, optimizer and scheduler checkpoints periodically; the next Job resumes from the latest complete checkpoint. Keep the save interval short enough that an interruption cannot discard an unacceptable amount of paid work, while accounting for checkpoint time and storage. Verify restart on a short run before scaling.

Do not set a new max_steps for each segment. That changes the scheduler's planned horizon and can distort the learning-rate schedule.

## Stage 3: end-of-run validation

Before the model card changes from a pending state:
- Verify the final training report, parameter count, completed optimizer steps and token count.
- Evaluate on the isolated test stream and additional held-out benchmark suites.
- Run math, code, language, reasoning, tool-use, privacy and safety evaluations.
- Keep multimodal/robotics model-family components separately versioned and evaluated.
- Require human review and approval; successful pretraining alone is not release approval.

## Hugging Face Jobs submission fields

When submitting through the Jobs interface, use:
- A pinned CUDA/PyTorch image compatible with the tested Torch, Transformers and Accelerate stack.
- GPU flavor and count matching the tested cluster.
- Python training dependencies.
- Secure HF token forwarding or a secret named HF_TOKEN.
- Both volume mounts above.
- A job timeout within the provider's current maximum.
- A visible maximum spend and no automatic recharge.

The actual provider submission must be made only after the account has a positive credit balance and dataset/checkpoint storage is funded. No such allocation exists today.
