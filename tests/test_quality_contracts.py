"""Request and specialist-quality contracts for JagX AI Sharp."""

import pytest
from pydantic import ValidationError

from jagx_sharp.agent import MODE_INSTRUCTIONS
from jagx_sharp.schemas import ChatMessage, ChatRequest


def test_chat_rejects_messages_without_user_content():
    with pytest.raises(ValidationError, match="at least one user message"):
        ChatRequest(messages=[ChatMessage(role="assistant", content="Previous response")])


def test_chat_rejects_oversized_text_messages():
    with pytest.raises(ValidationError, match="40,000 characters"):
        ChatMessage(role="user", content="x" * 40_001)


def test_chat_rejects_unknown_multimodal_content_blocks():
    with pytest.raises(ValidationError, match="only text and image_url"):
        ChatMessage(role="user", content=[{"type": "audio", "data": "..."}])


def test_chat_rejects_more_than_four_images_in_one_message():
    parts = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}
        for _ in range(5)
    ]
    with pytest.raises(ValidationError, match="at most four images"):
        ChatMessage(role="user", content=parts)


def test_chat_rejects_image_payloads_above_the_encoded_limit():
    image = "data:image/png;base64," + ("A" * 7_100_001)
    with pytest.raises(ValidationError, match="no larger than 5 MB"):
        ChatMessage(role="user", content=[{"type": "image_url", "image_url": {"url": image}}])


def test_chat_rejects_conversation_text_above_total_budget():
    first = ChatMessage(role="user", content="a" * 40_000)
    second = ChatMessage(role="assistant", content="b" * 40_000)
    third = ChatMessage(role="user", content="c")
    with pytest.raises(ValidationError, match="80,000 characters"):
        ChatRequest(messages=[first, second, third])


def test_chat_rejects_unprintable_model_identifiers():
    with pytest.raises(ValidationError, match="printable string"):
        ChatRequest(
            model="qwen" + chr(10) + "malicious",
            messages=[ChatMessage(role="user", content="Hello")],
        )


@pytest.mark.parametrize(
    ("mode", "required_phrase"),
    [
        ("chat", "never invent citations"),
        ("coding", "include tests"),
        ("education", "check the final answer independently"),
        ("research", "Never invent a source"),
        ("data_science", "Distinguish correlation from causation"),
        ("engineering", "measurable acceptance criteria"),
    ],
)
def test_specialist_modes_have_explicit_quality_contracts(mode, required_phrase):
    assert required_phrase in MODE_INSTRUCTIONS[mode]
