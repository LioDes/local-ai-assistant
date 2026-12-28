"""Unit tests for text refinement before TTS synthesis."""
import pytest

from local_ai_assistant.audio.synthesis import TextToSpeech

refine_sentence = TextToSpeech._refine_sentence


def test_refine_sentence_strips_many_llm_formatting_issues():
    """Realistic LLM output with markdown, bullets, dashes, and symbols."""
    messy_input = (
        "# Quick Summary\n"
        "- **First**, check `config.toml` — it's at *3.14* seconds!\n"
        "- *Second*, see [the docs](https://example.com) for well-known tips 😊\n"
        "* That's all: ready?"
    )
    expected = (
        "Quick Summary "
        "First, check config.toml, it's at 3.14 seconds! "
        "Second, see the docs for well-known tips "
        "That's all: ready?"
    )
    assert refine_sentence(messy_input) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello world.", "Hello world."),
        ("**Hello** *world*!", "Hello world!"),
        ("- First item\n- Second item", "First item Second item"),
        ("---\nHello", "Hello"),
        ("5 - 3 = 2, well-known", "5 - 3 = 2, well-known"),
        ("wait—really? yes – maybe", "wait, really? yes, maybe"),
        ("See [one](https://a.com) and [two](https://b.com).", "See one and two."),
        ("Thinking 🤖🤔!", "Thinking !"),
        ("***", ""),
        ("", ""),
    ],
)
def test_refine_sentence_basic_cases(raw, expected):
    assert refine_sentence(raw) == expected
