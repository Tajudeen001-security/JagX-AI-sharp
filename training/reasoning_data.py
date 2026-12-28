"""Prompt formatting and answer-only supervision helpers for JagX experiments."""
from __future__ import annotations  # noqa: I001

import re
from collections.abc import Iterable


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


def extract_gsm8k_final_answer(text: str) -> str | None:
    """Extract the final numeric answer after GSM8K's #### marker."""
    matches = FINAL_ANSWER_PATTERN.findall(text)
    if not matches:
        return None
    return matches[-1].replace(",", "")
