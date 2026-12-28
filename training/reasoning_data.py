"""Prompt formatting and answer-only supervision helpers for JagX experiments."""
from __future__ import annotations  # noqa: I001

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping


FINAL_ANSWER_PATTERN = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")


def make_prompt_prefix(prompt: str) -> str:
    """Return the exact prompt prefix ending at the assistant role token."""
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("prompt must not be empty")
    return f"[USER]\n{prompt}\n[ASSISTANT]"


def render_training_text(prompt: str, answer: str) -> tuple[str, str]:
    """Return (prefix, full_text) so callers can mask prompt tokens from loss."""
    answer = answer.strip()
    if not answer:
        raise ValueError("answer must not be empty")
    prefix = make_prompt_prefix(prompt)
    return prefix, f"{prefix}\n{answer}\n[EOS]"


def mask_prompt_tokens(input_ids: Iterable[int], prompt_token_count: int) -> list[int]:
    """Mask user/prompt tokens with -100; retain assistant answer tokens."""
    token_ids = list(input_ids)
    if prompt_token_count < 0:
        raise ValueError("prompt_token_count cannot be negative")
    if prompt_token_count >= len(token_ids):
        raise ValueError("The sequence contains no answer tokens after the prompt.")
    labels = token_ids.copy()
    labels[:prompt_token_count] = [-100] * prompt_token_count
    return labels


def source_balanced_sample_weights(
    source_ids: Iterable[str], target_mix: Mapping[str, float]
) -> tuple[list[float], dict[str, float]]:
    """Weight examples so each approved source gets its requested share of training draws."""
    ids = list(source_ids)
    counts = Counter(ids)
    if not ids:
        raise ValueError("At least one source ID is required.")
    if set(counts) != set(target_mix):
        raise ValueError("Target mix keys must exactly match the sources in the training set.")
    if any(not math.isfinite(value) or value <= 0 for value in target_mix.values()):
        raise ValueError("Every target source share must be finite and positive.")
    total = sum(target_mix.values())
    normalized = {source: share / total for source, share in target_mix.items()}
    weights = [normalized[source] / counts[source] for source in ids]
    return weights, normalized


def extract_gsm8k_final_answer(text: str) -> str | None:
    """Extract the final numeric answer after GSM8K's #### marker."""
    matches = FINAL_ANSWER_PATTERN.findall(text)
    if not matches:
        return None
    return matches[-1].replace(",", "")
