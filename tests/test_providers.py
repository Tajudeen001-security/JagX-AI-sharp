from jagx_sharp.providers import _as_responses_content, _extract_responses_text


def test_responses_content_maps_text_and_image_blocks():
    data_url = "data:image/png;base64,aGVsbG8="
    result = _as_responses_content([
        {"type": "text", "text": "Read the diagram"},
        {"type": "image_url", "image_url": {"url": data_url}},
    ])
    assert result == [
        {"type": "input_text", "text": "Read the diagram"},
        {"type": "input_image", "image_url": data_url},
    ]


def test_responses_content_ignores_non_user_remote_image_urls():
    result = _as_responses_content([
        {"type": "image_url", "image_url": {"url": "https://untrusted.example/image.png"}},
    ])
    assert result == []


def test_response_parser_returns_only_visible_assistant_text():
    result = _extract_responses_text({
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "private reasoning"}]},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "The answer is 42."}
            ]},
        ]
    })
    assert result == "The answer is 42."
    assert "private reasoning" not in result


def test_response_parser_prefers_output_text():
    result = _extract_responses_text({
        "output_text": "Primary response",
        "output": [],
    })
    assert result == "Primary response"

from jagx_sharp.providers import _as_anthropic_content


def test_anthropic_image_content_is_converted_to_base64_source():
    data_url = "data:image/jpeg;base64,aGVsbG8="
    result = _as_anthropic_content([
        {"type": "text", "text": "Inspect this image"},
        {"type": "image_url", "image_url": {"url": data_url}},
    ])
    assert result == [
        {"type": "text", "text": "Inspect this image"},
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": "aGVsbG8=",
            },
        },
    ]
