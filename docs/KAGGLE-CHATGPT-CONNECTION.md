# Connect Kaggle to ChatGPT for JagX training

Kaggle is connected to GitHub through two separate features: GitHub notebook linking, and a Kaggle Secret used by the notebook to publish a small training report.

## What is already prepared

- GitHub repository: `Tajudeen001-security/JagX-AI-sharp`
- Dedicated training notebook: [JagX-Seed-Kaggle-GPU.ipynb](../training/kaggle/JagX-Seed-Kaggle-GPU.ipynb)
- Kaggle Secret label expected by the notebook: `JAGX_GITHUB_TOKEN`
- Report destination: `training/results/kaggle/`

## Open the correct notebook (important)

Do not create a blank notebook and link that blank notebook to the training notebook's existing GitHub path. Doing so can replace the prepared file with Kaggle's default starter code.

1. In Kaggle, open the Notebook editor.
2. Choose **File → Open Notebook**.
3. Select the GitHub source/tab, then locate the public repository `Tajudeen001-security/JagX-AI-sharp`.
4. Open `training/kaggle/JagX-Seed-Kaggle-GPU.ipynb`.
5. In Notebook Settings, enable a GPU accelerator and internet access.
6. Open **Add-ons → Secrets**. Select the existing `JAGX_GITHUB_TOKEN` secret and make sure its checkbox is enabled for this notebook.

Kaggle's official GitHub feature also supports **File → Link to GitHub**, but use it only after opening the correct notebook, and save it to the dedicated path above if you want to sync notebook edits. Kaggle pushes notebook versions to GitHub when you save a version.

## Run and verify

1. Choose **Save Version → Save & Run All**.
2. Wait for the model training cells to finish.
3. The last code cell reads the secret without printing it and uploads only `training_report.json` to `training/results/kaggle/`.
4. A successful relay prints a GitHub URL. Share the result by telling ChatGPT: **Check the latest Kaggle report in JagX-AI-sharp.**

The notebook uses an 11.5M-parameter from-scratch seed experiment with 80 steps. It is a pipeline smoke test, not the JagX 10B pretraining run. Full 10B training still requires a reviewed large-scale corpus and funded multi-GPU compute.

## Token safety

Use a GitHub fine-grained token scoped only to this repository and grant **Contents: Read and write**. Keep it only in Kaggle Secrets under the label `JAGX_GITHUB_TOKEN`. Never paste it into ChatGPT or notebook source cells. The report relay does not upload model checkpoints or training datasets. Revoke the token from GitHub settings when it is no longer needed.
