# JagX pretraining dataset sourcing plan

Last reviewed: 2026-12-25. Candidate metadata and cards were inspected on Hugging Face. **None of the third-party sources below is approved for training yet.** The live allowlist is deliberately separate from the candidate list.

## Ground rules

1. A public Hub repository is not automatically legally reusable for commercial foundation-model training.
2. Verify license and rights at dataset, source-work, file and sample/component level where needed.
3. Preserve required attribution, copyright notices, provenance, share-alike obligations and dataset citations.
4. Confirm consent and restrictions for speech, images, video, biometric/speaker-related data and personal information.
5. Keep all source data out of the training corpus until its exact repository revision and license are approved in `training/data-sources.json`.
6. Pin the dataset revision commit SHA so the source can be reproduced. Do not download the latest moving revision for a production run.
7. Keep independent evaluation data out of training, and split at document/speaker/source-group level to prevent leakage.

## Candidate text and code sources

| Candidate | Hub card metadata | Potential role | Current decision |
|---|---|---|---|
| [Sayari African Languages Corpus v1](https://huggingface.co/datasets/Sayari-ai/AfricanLanguagesCorpusfinal_v1) | CC BY-SA 4.0; ~10.2 GB; 68 African language editions | African-language text pretraining, including Yoruba, Hausa, Igbo and Nigerian Pidgin | **Pending**: review attribution/share-alike, Wikipedia upstream terms and per-language provenance |
| [African Languages Lab Multi-Open](https://huggingface.co/datasets/African-Languages-Lab/multi-open) | License marked `other`; ~11.5 GB | English-target parallel data for 31 African languages; better suited to translation tuning/evaluation | **Do not ingest yet**: the card says the full paper corpus is access-restricted; obtain exact license for the released subset |
| [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | CC BY-SA 3.0 and GFDL; ~1.43 TB Hub storage | Multilingual background knowledge | **Pending**: dual-license and GFDL/share-alike obligations need legal review |
| [CodeParrot GitHub Code Clean](https://huggingface.co/datasets/codeparrot/github-code-clean) | Apache-2.0 repository metadata; ~389 GB Hub storage | Programming language modelling | **Pending**: repository metadata does not automatically establish rights to every underlying repository/file; inspect per-file licenses, notices and provenance |
| [CodeSearchNet](https://huggingface.co/datasets/code-search-net/code_search_net) | License marked `other`; ~9 GB | Code search and code/documentation tasks | **Pending**: determine exact upstream code licenses and dataset terms |
| [DeepMind Code Contests](https://huggingface.co/datasets/deepmind/code_contests) | CC BY 4.0; ~7.6 GB | Algorithms, competitive programming and coding reasoning | **Pending**: verify source contest problem terms and required attribution |

The sizes above are current Hub repository storage metadata, not token counts or estimates of the final usable corpus. Large collections may include audio, metadata or duplicate data. They are not approved download requests.

## Candidate speech/audio sources

| Candidate | Hub card metadata | Possible use | Restrictions / decision |
|---|---|---|---|
| [Google WAXAL NLP](https://huggingface.co/datasets/google/WaxalNLP) | Multiple licenses, including CC BY 4.0 and CC BY-SA 4.0; includes Hausa, Igbo, Nigerian Pidgin and Yoruba components | Separate ASR/TTS research components | **Pending**: resolve rights for each config and underlying source; retain sample-level license/provenance; do not assume one license covers the entire repository |
| [WaZoBiaSpeech Yoruba](https://huggingface.co/datasets/Africanvoice/yoruba_african_voices) | Card declares CC BY 4.0; ~509.6 stated hours | Yoruba speech recognition research | **ASR only, pending**: the card prohibits voice cloning/TTS adaptation, biometrics, speaker identification/mimicry, surveillance, profiling and commercial use relying on identity/voice imitation. Its configuration examples appear inconsistent with the Yoruba label; resolve the schema first |
| [WaZoBiaSpeech Igbo](https://huggingface.co/datasets/Africanvoice/igbo_african_voice) | CC BY 4.0; ~504.9 stated hours | Igbo speech recognition research | **ASR only, pending**: same explicit restrictions against voice cloning/TTS adaptation, speaker identification/mimicry, surveillance and profiling |

These speech resources must not be repurposed for JagX voice cloning, speaker recognition, identity mimicry or surveillance. Preserve speaker-disjoint evaluation splits, remove speaker identifiers from general-purpose transcripts unless strictly necessary, and retain only the minimum metadata needed for dataset audit.

## Target corpus balance

The 10B pretraining corpus should not be a single-source web dump. Build a deliberately mixed corpus with high-quality coverage for:

- General English and multilingual text.
- Yorùbá, Hausa, Igbo, Nigerian Pidgin and other African languages with native-speaker quality review.
- Mathematics, physics, chemistry, biology, statistics and university-level STEM.
- Programming and software engineering across languages, frameworks, systems and debugging.
- Defensive cybersecurity and secure engineering.
- Science, technical documentation, research methods and data analysis.
- Product design, business, operations, writing and practical task planning.
- Carefully authored tool-use traces and long-horizon agent tasks.
- Embodied reasoning, robotics perception/action descriptions and simulation logs in separate specialist datasets.

Base-model next-token pretraining, supervised instruction tuning, preference optimization, speech, vision and robotics/VLA training are different datasets and training stages. Do not merge incompatible data blindly.

## How candidates enter the training set

1. Add the exact repository and commit SHA to the pending registry.
2. Read the dataset card, LICENSE file, upstream source licenses, citations, consent and privacy documentation.
3. Record permitted tasks, commercial-use terms, attribution, redistribution and share-alike requirements.
4. Have a human reviewer approve or reject the source; update its status in the registry.
5. Ingest using `training/ingest_hf_text.py` from a pinned commit SHA.
6. Keep ingested records quarantined until privacy/content review is complete.
7. Run `training/prepare_corpus.py`, verify duplicates and document-level splits, and inspect the resulting manifest.
8. Keep held-out evaluations from the pretraining corpus and track data hashes/manifests for every run.

The source registry presently approves only original JagX-authored data. The pending candidates listed here are a research shortlist, not training permission or legal advice.


## Approved limited-scope sources for the Kaggle reasoning prototype

Reviewed 28 December 2026. The following sources are approved only for the exact pinned revision, configuration and splits recorded in `training/data-sources.json`; approval does not extend to other versions or configurations.

| Source | Verified license and provenance | Approved use | Held-out restrictions |
|---|---|---|---|
| [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k) | MIT dataset card; upstream `openai/grade-school-math` repository includes an MIT LICENSE. Problems and solutions were collected from human workers. | `main/train` only for multi-step grade-school maths instruction training. Preserve the OpenAI 2021 copyright notice, MIT text and paper citation. | A deterministic 5% holdout is used for validation. The official `main/test` split is used only by the separate GSM8K evaluator. Do not ingest the `socratic` configuration because its subquestions were generated with a separately fine-tuned model. The card reports residual disagreements/ambiguities, so answers still need quality review. |
| [Google Research MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | CC BY 4.0 dataset card; source card describes human-created, crowdsourced Python problems and solutions. | `full/train` only for entry-level Python generation. Preserve attribution to Google Research and the CC BY 4.0 license. | `full/validation` is validation only; `full/test` stays held out. Do not use the `prompt` few-shot split for training. Do not execute model-generated code in the Kaggle notebook. |

These two small sources are suitable for a focused reasoning/coding experiment. They are not a broad general-language pretraining corpus, not evidence of advanced intelligence, and not sufficient for 10B pretraining. Keep their distinct licenses and attribution in the generated dataset manifest and any model card or distribution package. For legal certainty about downstream model distribution, obtain a qualified review of the dataset licenses and applicable rights.

Other candidates remain pending. In particular, do not use MathInstruct as a whole until all 13 component datasets and their source licenses are resolved; do not use model-generated Orca-Math answers if maintaining a no-teacher-output training policy.
