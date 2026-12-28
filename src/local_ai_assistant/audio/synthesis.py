"""Text-to-speech: turns text into audio with Kokoro via mlx-audio.

The output sample rate is read from the loaded model (24 kHz for Kokoro)
and exposed as ``TextToSpeech.fs`` for playback.
"""
from dataclasses import dataclass
import logging
import re

import numpy as np
from mlx_audio.tts.utils import load_model


# Kokoro language codes: a=American English, b=British English, e=Spanish,
# f=French, h=Hindi, i=Italian, j=Japanese, p=Brazilian Portuguese, z=Mandarin.
KOKORO_LANGUAGE_CODES = frozenset({"a", "b", "e", "f", "h", "i", "j", "p", "z"})

# Character list to strip from text before synthesis
STRIP_CHARS = {
    # key: target of the replacement, values: list of characters to replace
    "": ['*', '_', '`', '#', '~', '>', '<', '|', '[', ']'],
    ", ": [" — ", "—", " – ", "–"],
    " ": ['\n', '\r', '\t'],
}

MD_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\([^)]+\)")
EMOJI_PATTERN = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")
BULLET_PATTERN = re.compile(r"(?m)^\s*(?:---+|\*\*\*+|-\s+)")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TTSConfig:
    """Text-to-speech settings.

    Attributes
    ----------
    tts_path : str
        Hugging Face repo or local path of the TTS model.
    language_code : str
        Kokoro language code (see ``KOKORO_LANGUAGE_CODES``), e.g. ``"b"``
        for British English.
    voice : str
        Kokoro voice name, e.g. ``"bm_daniel"``. Its first letter must match
        ``language_code``.

    Raises
    ------
    ValueError
        If a field is empty, the language code is unknown, or the voice does
        not match the language code.

    Notes
    -----
    The language and voice checks are Kokoro-specific.
    """
    tts_path: str
    language_code: str
    voice: str

    def __post_init__(self) -> None:
        if not self.tts_path:
            raise ValueError("tts_path must not be empty.")
        if self.language_code not in KOKORO_LANGUAGE_CODES:
            raise ValueError(
                f"Unknown language_code {self.language_code!r}, "
                f"expected one of {sorted(KOKORO_LANGUAGE_CODES)}."
            )
        if not self.voice:
            raise ValueError("voice must not be empty.")
        if self.voice[0] != self.language_code:
            raise ValueError(
                f"Voice {self.voice!r} does not match language_code "
                f"{self.language_code!r} (Kokoro voice names start with their language code)."
            )


class TextToSpeech:
    """Loads a TTS model and synthesises speech from text.

    The model is loaded and warmed up at construction, so the first real
    call is not slowed down by lazy pipeline initialisation.

    Parameters
    ----------
    tts_config : TTSConfig
        Model path, language code and voice.

    Attributes
    ----------
    fs : int
        Output sample rate in Hz, read from the loaded model (24000 for Kokoro).
    """
    def __init__(self, tts_config: TTSConfig) -> None:
        self.model = load_model(tts_config.tts_path)
        self.fs = self.model.sample_rate
        self.language_code = tts_config.language_code
        self.voice = tts_config.voice
        # Run the synthesise pipeline once since it is a lazy init
        # The first call is slower than the next ones
        _ = self.synthesise_audio(text="Hello.")

    @staticmethod
    def _refine_sentence(text: str, strip_chars: dict[str, list[str]] | None = None) -> str:
        """
        Refine the input sentence by removing markdown links, emojis and bullet points.

        Parameters
        ----------
        text : str
            Text to refine.
        strip_chars : dict[str, list[str]] | None
            Dictionary of characters to replace. The values are lists of characters to strip and 
            the keys are the characters to replace them with. If None, use STRIP_CHARS.

        Returns
        -------
        str
            Refined text.
        """
        text = MD_LINK_PATTERN.sub(r"\1", text)
        text = EMOJI_PATTERN.sub("", text)
        text = BULLET_PATTERN.sub("", text)
        if strip_chars is None:
            strip_chars = STRIP_CHARS
        for key, strip_char_list in strip_chars.items():
            for strip_char in strip_char_list:
                text = text.replace(strip_char, key)
        return " ".join(text.split())

    def synthesise_audio(self, text: str) -> np.ndarray:
        """Synthesise speech for the given text.

        Parameters
        ----------
        text : str
            Text to speak.

        Returns
        -------
        np.ndarray
            Mono audio, shape ``(n_samples,)``, at the model's sample rate
            (24 kHz for Kokoro). Shape ``(0,)`` if no audio was generated.
        """
        audio = []

        refined_text = self._refine_sentence(text)
        
        if not refined_text:
            logger.debug("No audio synthesised for %r", text)
            return np.empty((0,), dtype=np.float32)

        for result in self.model.generate(refined_text,
                                          lang_code=self.language_code,
                                          voice=self.voice):
            audio.append(np.array(result.audio))

        if not audio:
            logger.debug("No audio synthesised for %r", text)
            return np.empty((0,), dtype=np.float32)
        audio = np.concatenate(audio)
        logger.debug("Synthesised %.2f s of audio", len(audio) / self.fs)
        return audio
