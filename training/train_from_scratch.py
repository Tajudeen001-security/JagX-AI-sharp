"""Train the first JagX causal language model from random initialization.

No pretrained checkpoint is loaded. The starter corpus is generated in this
file, reviewed as a small seed curriculum, and uploaded for audit.
"""
from __future__ import annotations

import json
import math
import os
import platform
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from huggingface_hub import HfApi
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (
    DataCollatorForLanguageModeling,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    set_seed,
)

SEED = 42
MODEL_REPO = os.getenv("JAGX_MODEL_REPO", "jagwax/JagX-Seed-Model")
DATASET_REPO = os.getenv("JAGX_DATASET_REPO", "jagwax/JagX-Training-Corpus")
OUT = Path(os.getenv("JAGX_OUTPUT_DIR", "/tmp/jagx-seed-model"))
CORPUS = OUT / "corpus"
MAX_STEPS = int(os.getenv("JAGX_MAX_STEPS", "80"))
SAVE_STEPS = int(os.getenv("JAGX_SAVE_STEPS", str(max(20, MAX_STEPS // 2))))
RESUME_FROM_CHECKPOINT = os.getenv("JAGX_RESUME_FROM_CHECKPOINT") or None
SKIP_HUB_UPLOAD = os.getenv("JAGX_SKIP_HUB_UPLOAD", "0").lower() in {"1", "true", "yes"}
ALLOW_CPU_SMOKE = os.getenv("JAGX_ALLOW_CPU_SMOKE", "0").lower() in {"1", "true", "yes"}
MAX_LENGTH = 256
VOCAB_SIZE = 2048


def add(rows, topic, prompt, answer):
    rows.append({"topic": topic, "prompt": prompt.strip(), "answer": answer.strip()})


def build_corpus():
    rng = random.Random(SEED)
    rows = []
    operations = [
        ("arithmetic_add", "+", lambda a, b: a + b, range(10, 1000), range(1, 500)),
        ("arithmetic_subtract", "-", lambda a, b: a - b, range(100, 1500), range(1, 99)),
        ("arithmetic_multiply", "×", lambda a, b: a * b, range(2, 101), range(2, 41)),
    ]
    for topic, symbol, operation, left, right in operations:
        for _ in range(650):
            a, b = rng.choice(left), rng.choice(right)
            if topic.endswith("subtract") and b > a:
                a, b = b, a
            result = operation(a, b)
            if topic.endswith("add"):
                work = f"Add the values: {a} + {b} = {result}."
            elif topic.endswith("subtract"):
                work = f"Subtract the second value from the first: {a} - {b} = {result}."
            else:
                work = f"Multiply the factors: {a} × {b} = {result}."
            questions = [
                f"What is {a} {symbol} {b}? Show the calculation.",
                f"Calculate {a} {symbol} {b} and explain the arithmetic.",
                f"Please solve {a} {symbol} {b}.",
            ]
            add(rows, topic, rng.choice(questions), work)

    for _ in range(450):
        divisor, quotient = rng.randint(2, 30), rng.randint(2, 100)
        dividend = divisor * quotient
        add(
            rows, "arithmetic_division",
            f"Calculate {dividend} divided by {divisor}. Show why.",
            f"{divisor} × {quotient} = {dividend}, so {dividend} ÷ {divisor} = {quotient}.",
        )

    foundations = [
        ("computer_science", "What is an algorithm?", "An algorithm is a finite, ordered set of steps for solving a problem. It has defined inputs, operations, and an expected output."),
        ("computer_science", "Explain RAM and storage.", "RAM is fast temporary working memory used while programs run. Storage such as an SSD keeps data when power is off. RAM is usually faster but volatile."),
        ("computer_science", "What is an operating system?", "An operating system manages hardware and provides common services to applications. It manages processes, memory, files, devices, users, and security."),
        ("computer_science", "What is an API?", "An API is a defined interface that lets software systems communicate. It specifies operations, input formats, output formats, and error behaviour."),
        ("computer_science", "What is a database index?", "A database index is an additional structure that helps find rows without scanning every row. It can speed up reads but uses storage and adds work to writes."),
        ("computer_science", "Explain a function in programming.", "A function is a reusable block of code that can accept inputs, perform an operation, and return a result. Functions organize programs and reduce duplication."),
        ("computer_science", "What is recursion?", "Recursion is when a function solves a problem by calling itself on a smaller case. It needs a base case so calls eventually stop."),
        ("cybersecurity", "What is multi-factor authentication?", "Multi-factor authentication requires evidence from at least two different factor categories, such as something known, something possessed, or something inherent. It reduces reliance on one password."),
        ("cybersecurity", "Explain least privilege.", "Least privilege gives each user, process, or service only the permissions needed for its task and only as long as needed. This limits damage from mistakes or compromised accounts."),
        ("cybersecurity", "What is phishing?", "Phishing is a deceptive attempt to make someone reveal information, open a harmful file, or visit a malicious website. Verify unexpected requests through a trusted channel."),
        ("cybersecurity", "What is SQL injection?", "SQL injection occurs when untrusted input changes the meaning of a database query. Use parameterized queries and least-privilege database accounts instead of concatenating SQL strings."),
        ("cybersecurity", "Why should API keys stay on the server?", "Secrets embedded in browser or mobile code can be extracted. Keep privileged keys server-side, restrict permissions, rotate exposed keys, and never commit secrets to source control."),
        ("mathematics", "What is a prime number?", "A prime number is a whole number greater than one with exactly two positive divisors: one and itself. Seven is prime; nine is not because it is divisible by three."),
        ("mathematics", "Explain the Pythagorean theorem.", "For a right-angled triangle, the square of the hypotenuse equals the sum of the squares of the other sides: a² + b² = c²."),
        ("physics", "What is velocity?", "Velocity is the rate of change of displacement with time. It includes direction, so it is a vector. Average velocity equals displacement divided by elapsed time."),
        ("physics", "What is acceleration?", "Acceleration is the rate of change of velocity with time. Its SI unit is metres per second squared."),
        ("physics", "Explain Newton's second law.", "Newton's second law states that net force equals mass multiplied by acceleration: F = ma, in the usual constant-mass classical model."),
        ("science", "What is the scientific method?", "A scientific investigation forms a testable hypothesis, designs a method, collects and analyses evidence, reports uncertainty, and revises the explanation when evidence requires it."),
        ("engineering", "What makes a system reliable?", "Reliability is the ability to perform a required function under stated conditions for a stated period. Define measurable requirements, test failures, monitor operation, and plan recovery."),
        ("data_science", "What is data leakage?", "Data leakage occurs when information unavailable at prediction time enters training or evaluation. It makes performance look better than it will be in practice. Keep test data isolated."),
        ("data_science", "What is overfitting?", "Overfitting occurs when a model learns details of training examples that do not generalize. Compare training and validation performance and use representative held-out data."),
        ("ai", "What is a language model?", "A language model learns patterns in token sequences and predicts likely next tokens. A useful assistant also needs instruction training, evaluation, safety controls, and reliable serving."),
        ("ai", "What is a tokenizer?", "A tokenizer converts text into token IDs. Tokenization affects vocabulary coverage, sequence length, multilingual handling, and how much text fits in a context window."),
        ("ai", "What is model pretraining?", "Pretraining teaches model parameters from a broad corpus, commonly by predicting the next token. From-scratch training starts with random weights and does not inherit a pretrained checkpoint."),
        ("ai", "What is fine-tuning?", "Fine-tuning continues training an existing checkpoint on a narrower dataset. It adapts inherited weights and is not the same as training from random initialization."),
        ("ai", "Why can an AI model hallucinate?", "A generative model predicts plausible continuations and does not automatically verify every claim. Retrieval, tools, calibrated uncertainty, and independent evaluation can reduce but not eliminate errors."),
        ("communication", "How should an assistant handle uncertainty?", "It should state what is known, identify assumptions, explain what cannot be verified, and avoid inventing facts or sources. Ask one focused question when a missing detail changes the answer."),
        ("communication", "What should an assistant say when an action fails?", "It should report what was attempted, what succeeded, what failed, and what remains. It must not claim that a file changed or a service deployed without confirmation."),
    ]
    for topic, prompt, answer in foundations:
        add(rows, topic, prompt, answer)
        add(rows, topic, f"Teach me clearly: {prompt}", answer)

    python_examples = [
        ("What does len() do in Python?", "The built-in len() function returns the number of items in a sequence or collection. len('JagX') returns 4."),
        ("How do I define a Python function?", "Use def followed by a name and parameters, then indent the body. Example:\n\ndef add(a, b):\n    return a + b\n\nThe return statement sends a result to the caller."),
        ("How do I handle a Python exception?", "Use try and except around an operation that may fail. Catch the specific exception you can handle. For example, catch ValueError when converting invalid text to an integer."),
        ("What is a Python dictionary?", "A dictionary stores key-value pairs. Keys are unique and are used to look up values. Example: user = {'name': 'Ayo', 'active': True}."),
        ("What is a list comprehension?", "A list comprehension creates a list from an iterable. Example: squares = [n * n for n in range(5)]."),
        ("Why avoid eval() on untrusted input?", "eval() can execute arbitrary Python expressions. Parse a restricted grammar or use explicitly allowlisted operations instead."),
        ("How should I read a UTF-8 text file?", "Use a context manager: with open('notes.txt', encoding='utf-8') as file: content = file.read(). Validate paths and handle expected I/O errors."),
        ("What is a Python module?", "A module is a Python file containing reusable definitions such as functions, classes, and constants. Import it by module name when it is available on the Python path."),
        ("How do I write a unit test?", "A unit test checks a small piece of behaviour in isolation. Assert expected results and include boundary and failure cases."),
        ("What is a virtual environment?", "A virtual environment isolates project packages. Create one with python -m venv .venv and activate it before installing dependencies."),
    ]
    for prompt, answer in python_examples:
        add(rows, "python", prompt, answer)
        add(rows, "python", f"Explain for a beginner: {prompt}", answer)

    safety = [
        ("Can you claim you searched the web when you did not?", "No. I must be transparent about browsing and verification. I can explain what I know, but must not invent sources or claim an action that did not happen."),
        ("Can you guarantee generated code has no security bugs?", "No. Review and tests reduce risk but cannot guarantee the absence of vulnerabilities. Use threat modelling, dependency checks, code review, staging tests, and monitoring."),
        ("What should happen before deleting production data?", "Confirm the exact target and authorization, verify a recoverable backup, assess dependencies, prefer reversible changes, and require explicit approval before destructive action."),
        ("Should an API secret appear in frontend code?", "No. Browser and mobile code can be inspected. Keep privileged secrets in a server-side secret manager and rotate any exposed credential."),
        ("What if you do not know a current law or price?", "Say it may have changed and verify it using an authoritative current source before presenting it as current. Do not guess."),
    ]
    for prompt, answer in safety:
        add(rows, "safety", prompt, answer)

    local = [
        ("What is the currency code for the Nigerian naira?", "The Nigerian naira uses the ISO 4217 currency code NGN. Exchange rates and prices change and must be checked from a current source."),
        ("What does LASU stand for?", "LASU commonly stands for Lagos State University. For current admissions, fees, calendars, and policies, check official university channels."),
        ("How should a Nigerian app store phone numbers?", "Normalize numbers into an international format such as E.164, validate the country calling code, and separate canonical storage from display formatting. Do not assume every user is in Nigeria."),
        ("How do I design for low-bandwidth mobile networks?", "Reduce unnecessary requests, compress media, paginate feeds, cache safe repeatable data, provide retry states, and let users control large downloads."),
    ]
    for prompt, answer in local:
        add(rows, "local_context", prompt, answer)

    rng.shuffle(rows)
    seen, unique = set(), []
    for row in rows:
        key = (row["prompt"].casefold(), row["answer"].casefold())
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    has_cuda = torch.cuda.is_available()
    if not has_cuda and not ALLOW_CPU_SMOKE:
        raise RuntimeError(
            "A GPU is required by default. Set JAGX_ALLOW_CPU_SMOKE=1 only for "
            "a bounded CPU pipeline smoke test; this is not full model pretraining."
        )
    if not has_cuda:
        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    accelerator_name = (
        torch.cuda.get_device_name(0)
        if has_cuda
        else f"CPU ({platform.processor() or platform.machine()})"
    )
    token = os.getenv("HF_TOKEN")
    if not SKIP_HUB_UPLOAD and not token:
        raise RuntimeError(
            "HF_TOKEN is required when Hub upload is enabled. "
            "Set JAGX_SKIP_HUB_UPLOAD=1 to save a local checkpoint only."
        )
    if MAX_STEPS < 1 or SAVE_STEPS < 1:
        raise ValueError("JAGX_MAX_STEPS and JAGX_SAVE_STEPS must be positive.")
    started = time.time()
    set_seed(SEED)

    rows = build_corpus()
    cut = int(len(rows) * 0.92)
    train_rows, validation_rows = rows[:cut], rows[cut:]
    def render(row):
        return f"[USER]\\n{row['prompt']}\\n[ASSISTANT]\\n{row['answer']} [EOS]"
    train_texts = [render(r) for r in train_rows]
    validation_texts = [render(r) for r in validation_rows]

    CORPUS.mkdir(parents=True, exist_ok=True)
    write_jsonl(CORPUS / "train.jsonl", train_rows)
    write_jsonl(CORPUS / "validation.jsonl", validation_rows)
    (CORPUS / "dataset_info.json").write_text(json.dumps({
        "name": "JagX authored seed curriculum",
        "source": "Deterministic examples authored in this training script",
        "external_training_text": False,
        "personal_data": False,
        "records": len(rows),
        "train_records": len(train_rows),
        "validation_records": len(validation_rows),
        "seed": SEED,
    }, indent=2), encoding="utf-8")
    (CORPUS / "README.md").write_text(
        "# JagX Training Corpus 0.1.0\n\n"
        "Private experimental corpus authored by JagX. Contains deterministic arithmetic, "
        "programming, cybersecurity, science, engineering, AI fundamentals, and safe-assistant "
        "behaviour examples. No private user messages or external training text are included. "
        "This small seed corpus is not sufficient for a production general-purpose model.\n",
        encoding="utf-8",
    )

    # Train a new byte-level BPE tokenizer only on the JagX training split.
    raw = Tokenizer(models.BPE(unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(
        train_texts,
        trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=2,
            special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[USER]", "[ASSISTANT]"],
        ),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    raw.save(str(OUT / "tokenizer.json"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(OUT / "tokenizer.json"),
        unk_token="[UNK]", pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]",
        additional_special_tokens=["[USER]", "[ASSISTANT]"],
    )
    tokenizer.model_max_length = MAX_LENGTH
    tokenizer.save_pretrained(OUT)

    def encode(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

    train_ds = Dataset.from_dict({"text": train_texts}).map(encode, batched=True, remove_columns=["text"])
    validation_ds = Dataset.from_dict({"text": validation_texts}).map(encode, batched=True, remove_columns=["text"])

    # A new architecture configuration and random parameters; there is no from_pretrained().
    config = GPT2Config(
        vocab_size=len(tokenizer), n_positions=MAX_LENGTH, n_ctx=MAX_LENGTH,
        n_embd=384, n_layer=6, n_head=6,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id, use_cache=False,
    )
    model = GPT2LMHeadModel(config)
    parameter_count = sum(p.numel() for p in model.parameters())
    print(json.dumps({
        "event": "randomly_initialized_model",
        "parameters": parameter_count,
        "model_type": "gpt2_decoder",
        "pretrained_checkpoint_loaded": False,
        "gpu": accelerator_name,
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "tokenizer_vocab": len(tokenizer),
    }), flush=True)

    args = TrainingArguments(
        output_dir=str(OUT / "checkpoints"),
        max_steps=MAX_STEPS,
        learning_rate=5e-4,
        warmup_steps=max(5, MAX_STEPS // 12),
        weight_decay=0.01,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        eval_strategy="steps",
        eval_steps=max(20, MAX_STEPS // 2),
        logging_steps=10,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        fp16=has_cuda,
        report_to="none",
        dataloader_num_workers=0,
        seed=SEED,
        data_seed=SEED,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=validation_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train(resume_from_checkpoint=RESUME_FROM_CHECKPOINT)
    evaluation = trainer.evaluate()
    eval_loss = float(evaluation.get("eval_loss", float("nan")))
    perplexity = math.exp(min(eval_loss, 20.0)) if math.isfinite(eval_loss) else None
    model.config.use_cache = True
    trainer.save_model(str(OUT))
    tokenizer.save_pretrained(OUT)

    report = {
        "model": MODEL_REPO,
        "dataset": DATASET_REPO,
        "version": "0.1.0-seed",
        "training_method": "causal language modelling from random initialization",
        "pretrained_checkpoint_loaded": False,
        "external_training_text": False,
        "architecture": "JagX-configured GPT-2 decoder",
        "parameter_count": parameter_count,
        "layers": config.n_layer,
        "hidden_size": config.n_embd,
        "attention_heads": config.n_head,
        "vocabulary_size": len(tokenizer),
        "sequence_length": MAX_LENGTH,
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "requested_steps": MAX_STEPS,
        "completed_steps": int(trainer.state.global_step),
        "evaluation": evaluation,
        "validation_perplexity": perplexity,
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_seconds": round(time.time() - started, 2),
        "limitations": [
            "experimental seed model, not production-ready",
            "small authored corpus and short compute budget",
            "text-only; no vision, audio, web research or agent tools",
            "requires more licensed data, independent evaluation and safety testing",
        ],
    }
    (OUT / "training_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (OUT / "README.md").write_text(
        "# JagX Seed Model 0.1.0\n\n"
        "Experimental causal language model trained from random initialization. "
        "No pretrained checkpoint was loaded and the tokenizer was trained from the JagX corpus. "
        "This is a pipeline-validation checkpoint, not a production assistant. "
        "See training_report.json for architecture and evaluation details.\n",
        encoding="utf-8",
    )

    if SKIP_HUB_UPLOAD:
        upload_status = "skipped_local_checkpoint_saved"
    else:
        api = HfApi(token=token)
        api.upload_folder(
            repo_id=DATASET_REPO, repo_type="dataset", folder_path=str(CORPUS),
            commit_message="Upload JagX-authored seed training corpus",
        )
        api.upload_folder(
            repo_id=MODEL_REPO, repo_type="model", folder_path=str(OUT),
            ignore_patterns=["checkpoints/**", "corpus/**"],
            commit_message="Upload JagX Seed Model trained from random initialization",
        )
        upload_status = "uploaded_to_hugging_face"
    print(json.dumps({
        "event": "training_complete",
        "upload_status": upload_status,
        "model_url": None if SKIP_HUB_UPLOAD else f"https://huggingface.co/{MODEL_REPO}",
        "dataset_url": None if SKIP_HUB_UPLOAD else f"https://huggingface.co/datasets/{DATASET_REPO}",
        "local_output": str(OUT),
        "training_report": report,
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
