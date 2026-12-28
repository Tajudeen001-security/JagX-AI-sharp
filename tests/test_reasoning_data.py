from training.reasoning_data import (
    extract_gsm8k_final_answer,
    make_prompt_prefix,
    mask_prompt_tokens,
    render_training_text,
)


def test_prompt_prefix_ends_at_assistant_role_token():
    assert make_prompt_prefix("Explain gravity") == "[USER]\nExplain gravity\n[ASSISTANT]"


def test_training_text_separates_prompt_and_answer():
    prefix, full_text = render_training_text("What is 6 times 7?", "42")
    assert full_text.startswith(prefix)
    assert full_text.endswith("\n42\n[EOS]")


def test_prompt_loss_is_masked_but_answer_is_retained():
    assert mask_prompt_tokens([10, 11, 12, 13, 14], 3) == [-100, -100, -100, 13, 14]


def test_masking_rejects_a_sequence_without_answer_tokens():
    import pytest

    with pytest.raises(ValueError, match="no answer tokens"):
        mask_prompt_tokens([1, 2, 3], 3)


def test_gsm8k_final_answer_parser_handles_commas_and_decimals():
    assert extract_gsm8k_final_answer("Work\n#### 1,234.50") == "1234.50"


def test_gsm8k_parser_uses_last_final_marker():
    assert extract_gsm8k_final_answer("#### 10\nrecheck\n#### 12") == "12"


def test_gsm8k_parser_rejects_missing_final_marker():
    assert extract_gsm8k_final_answer("The answer is 42.") is None
