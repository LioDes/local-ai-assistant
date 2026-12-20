"""Speech-to-text: transcribes recorded audio with Whisper via mlx-whisper.

Input audio must be sampled at ``STTConfig.fs`` (16 kHz for Whisper).
"""
from dataclasses import dataclass
import logging
from typing import ClassVar

import numpy as np
import mlx_whisper
from mlx_whisper.audio import SAMPLE_RATE
from mlx_whisper.tokenizer import LANGUAGES, TO_LANGUAGE_CODE

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class STTConfig:
    """Speech-to-text settings.

    Attributes
    ----------
    fs : int
        Sample rate in Hz that input audio must have. Fixed by the model
        (16 kHz for Whisper), so it is a class constant, not a setting.
    model_path : str
        Hugging Face repo or local path of the Whisper model.
    language : str or None
        Whisper language code (e.g. ``"en"``) or name (e.g. ``"english"``).
        ``None`` (or ``"auto"``, since TOML has no null) enables automatic
        language detection.
    verbose : bool or None
        mlx-whisper output level: ``None`` prints nothing, ``False`` shows a
        progress bar, ``True`` also prints the decoded text.

    Raises
    ------
    ValueError
        If ``model_path`` is empty or ``language`` is not a Whisper language.
    """
    fs: ClassVar[int] = SAMPLE_RATE

    model_path: str
    language: str | None = None
    verbose: bool | None = None

    def __post_init__(self) -> None:
        if self.language == "auto":
            object.__setattr__(self, "language", None)  # needed on a frozen dataclass
        if not self.model_path:
            raise ValueError("model_path must not be empty.")
        if self.language is not None:
            lang = self.language.lower()
            if lang not in LANGUAGES and lang not in TO_LANGUAGE_CODE:
                raise ValueError(
                    f"Unknown language {self.language!r}: use a Whisper language code "
                    f"(e.g. 'en') or name (e.g. 'english'), or None for auto-detection."
                )


class SpeechToText:
    """Transcribes speech to text with a Whisper model.

    The model is warmed up at construction, so the first real call is not
    slowed down by model loading.

    Parameters
    ----------
    stt_config : STTConfig
        Model path, language and verbosity.

    Notes
    -----
    The model is not held by this class: mlx-whisper loads it on first use and
    caches it internally by repo, so the warm-up at construction is what moves
    the loading cost to start-up.

    Only the first channel of multi-channel input is transcribed.
    """
    def __init__(self, stt_config: STTConfig) -> None:
        self.model_path = stt_config.model_path
        self.verbose = stt_config.verbose
        self.language = stt_config.language
        # Run the transcription pipeline once since it is a lazy init
        # The first call is slower than the next ones
        _ = mlx_whisper.transcribe(np.zeros(stt_config.fs, dtype=np.float32), path_or_hf_repo=self.model_path, verbose=self.verbose, language=self.language)

    def transcribe(self, audio: np.ndarray) -> tuple[str, str]:
        """Transcribe recorded audio.

        Parameters
        ----------
        audio : np.ndarray
            Recorded samples, shape ``(n_samples, channels)``, sampled at
            ``STTConfig.fs``. Only the first channel is used.

        Returns
        -------
        text : str
            Transcribed text.
        language : str
            Language code of the transcription: the configured language, or
            the detected one if ``language`` is ``None``.
        """
        # TODO: Check language before transcription if is of bad quality
        audio = audio[:,0]
        transcription = mlx_whisper.transcribe(audio, path_or_hf_repo=self.model_path, verbose=self.verbose, language=self.language)
        source = "detected" if self.language is None else "set"
        logger.debug("Transcription language: %s (%s)", transcription["language"], source)
        return transcription['text'], transcription['language']
