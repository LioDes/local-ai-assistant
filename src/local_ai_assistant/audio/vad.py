"""Voice activity detection: Silero VAD (ONNX) plus a state machine that cuts
the microphone stream into utterances.

``VAD`` turns each 32 ms chunk into a speech probability. ``VADFSM`` turns
the sequence of chunks and probabilities into complete utterances, ready
for transcription. The FSM does no audio I/O and no inference, so it can be
tested on its own.
"""
from collections import deque
from dataclasses import dataclass
from enum import Enum
import logging
import math

import numpy as np
from silero_vad import load_silero_vad
import torch

from local_ai_assistant.audio.sound import AudioHandler

# Silero VAD only supports these sample rates, each with a fixed chunk size (32 ms).
SILERO_CHUNK_SIZES = {8000: 256, 16000: 512}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VADConfig:
    """VAD model and segmentation settings.

    Attributes
    ----------
    prob_up : float
        Speech probability at or above which a chunk counts as speech while idle.
    prob_down : float
        Speech probability at or below which a chunk counts as silence during
        speech. Must be lower than ``prob_up`` (hysteresis).
    time_chunk_ms : int
        Chunk duration in milliseconds. Must give exactly the chunk size Silero
        requires (32 ms: 512 samples at 16 kHz, 256 at 8 kHz).
    time_up_ms : int
        Continuous speech needed to start an utterance, in milliseconds. Also
        acts as the minimum speech duration: shorter sounds are ignored.
    time_down_ms : int
        Continuous silence needed to end an utterance, in milliseconds.
    time_rolling_ms : int
        Pre-roll kept while idle, in milliseconds, so the start of speech is not
        cut. Must be at least ``time_up_ms``.
    max_rec_duration : float
        Maximum utterance duration, in seconds. Rounded up to a whole number
        of chunks.
    fs : int
        Sample rate in Hz (8000 or 16000).

    Raises
    ------
    ValueError
        If the thresholds are not ordered within (0, 1), the sample rate or
        chunk duration is not supported by Silero, a duration is not positive,
        or the pre-roll is shorter than ``time_up_ms``.
    """
    prob_up: float
    prob_down: float
    time_chunk_ms: int
    time_up_ms: int
    time_down_ms: int
    time_rolling_ms: int
    max_rec_duration: float
    fs: int

    def __post_init__(self) -> None:
        if not 0 < self.prob_down < self.prob_up < 1:
            raise ValueError(
                f"Thresholds must satisfy 0 < prob_down < prob_up < 1, "
                f"got prob_down={self.prob_down}, prob_up={self.prob_up}."
            )
        if self.fs not in SILERO_CHUNK_SIZES:
            raise ValueError(
                f"Silero VAD supports fs in {sorted(SILERO_CHUNK_SIZES)}, got {self.fs}."
            )
        if self.time_chunk_ms * self.fs != SILERO_CHUNK_SIZES[self.fs] * 1000:
            raise ValueError(
                f"time_chunk_ms={self.time_chunk_ms} gives "
                f"{self.time_chunk_ms * self.fs / 1000:g} samples at {self.fs} Hz; "
                f"Silero requires exactly {SILERO_CHUNK_SIZES[self.fs]}."
            )
        for name in ("time_up_ms", "time_down_ms", "time_rolling_ms", "max_rec_duration"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.time_rolling_ms < self.time_up_ms:
            raise ValueError(
                "time_rolling_ms must be >= time_up_ms, otherwise the chunks that "
                "triggered the detection fall out of the pre-roll before the switch."
            )

    @property
    def chunk_size(self) -> int:
        """Samples per chunk, from chunk duration and rate (512 at 16 kHz)."""
        return self.time_chunk_ms * self.fs // 1000


class VADStatus(Enum):
    """State of the VAD state machine: waiting for speech, or inside an utterance."""
    IDLE = 1
    SPEECH = 2


class VAD:
    """Silero VAD model (ONNX) giving a speech probability per chunk.

    The model is recurrent: its state carries over between calls, so chunks
    must be consecutive, and ``reset`` must be called between utterances.

    Parameters
    ----------
    config : VADConfig
        Sample rate.
    """
    def __init__(self, config: VADConfig) -> None:
        self.model = load_silero_vad(onnx=True)
        self.fs = config.fs

    def predict(self, chunk: np.ndarray) -> float:
        """Return the speech probability of one chunk.

        Parameters
        ----------
        chunk : np.ndarray
            Mono float32 audio, shape ``(n,)`` with ``n`` the Silero chunk size
            for ``fs`` (512 at 16 kHz). Must directly follow the previous chunk.

        Returns
        -------
        float
            Speech probability in [0, 1].
        """
        return self.model(torch.from_numpy(chunk), self.fs).item()

    def reset(self) -> None:
        """Reset the model's recurrent state. Call it after each utterance."""
        self.model.reset_states()
        logger.debug("VAD model state reset")


class VADFSM:
    """State machine that cuts a stream of chunks into utterances.

    While idle, chunks go into a rolling pre-roll buffer. After ``time_up_ms``
    of continuous speech, the utterance starts with the pre-roll, so the start
    of speech is kept. During speech, every chunk is kept, including pauses.
    The utterance ends after ``time_down_ms`` of continuous silence, or when
    it reaches ``max_rec_duration``.

    Parameters
    ----------
    config : VADConfig
        Thresholds and durations, converted to chunk counts at construction.

    Attributes
    ----------
    status : VADStatus
        Current state.
    """
    def __init__(self, config: VADConfig) -> None:
        self.prob_up, self.prob_down = config.prob_up, config.prob_down
        self.n_up, self.n_down = math.ceil(config.time_up_ms / config.time_chunk_ms), math.ceil(config.time_down_ms / config.time_chunk_ms)
        self.max_chunk = math.ceil(1000*config.max_rec_duration / config.time_chunk_ms)
        self.status = VADStatus.IDLE
        self.counter = 0
        self.chunk_list = []
        self.rolling_window = deque(maxlen=math.ceil(config.time_rolling_ms/config.time_chunk_ms))

    def _finish_utterance(self) -> np.ndarray:
        """Concatenate the utterance and reset the buffers and counter."""
        recording = np.concatenate(self.chunk_list)
        self.counter = 0
        self.chunk_list = []
        self.rolling_window.clear()
        return recording

    def process(self, chunk: np.ndarray, prob: float) -> np.ndarray | None:
        """Feed one chunk and its speech probability to the state machine.

        Parameters
        ----------
        chunk : np.ndarray
            Mono audio chunk, shape ``(n,)``.
        prob : float
            Speech probability of the chunk, from ``VAD.predict``.

        Returns
        -------
        np.ndarray or None
            The complete utterance, shape ``(n_samples,)``, when one ends (by
            silence or by the duration cap); None otherwise. When an utterance
            is returned, the caller should call ``VAD.reset``.
        """
        if self.status == VADStatus.IDLE:
            # Update rolling window
            self.rolling_window.append(chunk)
            if prob >= self.prob_up:
                # Candidate for triggering the change from IDLE -> SPEECH
                self.counter += 1
                if self.counter < self.n_up:
                    return None
                if self.counter == self.n_up:
                    # IDLE -> SPEECH
                    self.status = VADStatus.SPEECH
                    self.chunk_list = list(self.rolling_window)
                    self.counter = 0
                    return None
            else:
                self.counter = 0
        elif self.status == VADStatus.SPEECH:
            self.chunk_list.append(chunk)
            if len(self.chunk_list) >= self.max_chunk:
                self.status = VADStatus.IDLE
                recording = self._finish_utterance()
                return recording
            if prob <= self.prob_down:
                # Candidate for triggering the change from SPEECH -> IDLE
                self.counter += 1
                if self.counter >= self.n_down:
                    self.status = VADStatus.IDLE
                    recording = self._finish_utterance()
                    return recording
            else:
                self.counter = 0
            return None


class VADHandler:
    """Records utterances from the microphone using the VAD and its state machine.

    Parameters
    ----------
    config : VADConfig
        Model, thresholds, durations and sample rate.

    Attributes
    ----------
    vad : VAD
        Silero model giving a speech probability per chunk.
    vad_status : VADFSM
        State machine that cuts the chunk stream into utterances.
    """
    def __init__(self, config: VADConfig) -> None:
        self.vad = VAD(config=config)
        self.vad_status = VADFSM(config=config)
        self.chunk_size = config.chunk_size
        self.max_rec_duration = config.max_rec_duration

    def record_stream(self, audio_handler: AudioHandler) -> np.ndarray:
        """Listen to the microphone until one complete utterance is detected.

        Opens the input stream, feeds each chunk to the VAD and the state
        machine, and returns as soon as an utterance ends (by silence or by
        the duration cap). The stream is closed on return, so the microphone
        is not open during playback. Only the first input channel is used.

        Parameters
        ----------
        audio_handler : AudioHandler
            Provides the microphone stream. Its ``fs_rec`` must match the
            VAD's ``fs``.

        Returns
        -------
        np.ndarray
            The utterance, shape ``(n_samples, 1)``, float32, sampled at
            ``fs``, including the pre-roll before speech started.
        """
        logger.debug("Waiting for speech")
        for chunk in audio_handler.stream_chunks(self.chunk_size):
            chunk_mono = chunk[:, 0]
            prob = self.vad.predict(chunk_mono)
            previous_status = self.vad_status.status
            myrecording = self.vad_status.process(chunk_mono, prob)
            # Called every chunk (32 ms): %-style args, so the message is only
            # formatted when DEBUG is enabled
            logger.debug("Chunk: status %s, prob %.2f, counter %d",
                         self.vad_status.status.name, prob, self.vad_status.counter)
            if previous_status == VADStatus.IDLE and self.vad_status.status == VADStatus.SPEECH:
                logger.debug("Speech started")
            if myrecording is not None:
                # The cap is checked before the silence, so an utterance of
                # max_chunk chunks can only have been ended by the cap
                if len(myrecording) >= self.vad_status.max_chunk * self.chunk_size:
                    logger.warning("Utterance cut at max_rec_duration (%g s)", self.max_rec_duration)
                else:
                    logger.debug("Speech ended (silence)")
                self.vad.reset()
                return myrecording.reshape([-1, 1])
