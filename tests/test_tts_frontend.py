"""Smoke test for the TTS text front end: misaki's English G2P and eSpeak NG.

It checks that a fresh ``uv sync`` installs everything the text-to-phonemes
step needs, offline: the spaCy English model and the eSpeak NG library.
Kokoro's weights are not needed, so it stays fast and runs in CI.
"""
import pytest
import spacy.cli
from misaki import en, espeak


@pytest.fixture
def no_spacy_download(monkeypatch):
    """Fail instead of letting misaki download a missing spaCy model."""
    def refuse(name, *args, **kwargs):
        raise AssertionError(f"spaCy model {name!r} is not installed; misaki tried to download it")
    monkeypatch.setattr(spacy.cli, "download", refuse)


def test_british_g2p_works_offline(no_spacy_download):
    # Built like mlx-audio's Kokoro pipeline for lang_code "b". The fallback is
    # built directly: mlx-audio only logs a warning when eSpeak fails to load.
    fallback = espeak.EspeakFallback(british=True)
    g2p = en.G2P(trf=False, british=True, fallback=fallback, unk="")

    phonemes, _ = g2p("What can I do for you?")
    assert phonemes.strip()


def test_espeak_fallback_handles_unknown_words(no_spacy_download):
    # A made-up word is not in misaki's lexicon, so only eSpeak can phonemize it
    fallback = espeak.EspeakFallback(british=True)
    g2p = en.G2P(trf=False, british=True, fallback=fallback, unk="")

    phonemes, _ = g2p("Blorptastic")
    assert phonemes.strip()
