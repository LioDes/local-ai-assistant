"""Sound I/O: microphone recording and speaker playback.

Recording uses a callback-based ``sd.InputStream`` rather than ``sd.rec``.
``sd.rec`` preallocates an uninitialised buffer, and trimming it by wall-clock
time returned samples the stream never wrote (NaN/garbage once memory was
recycled). See ``docs/investigations/nan-in-recording.md``.
"""
from collections.abc import Iterator
from dataclasses import dataclass
import logging
import threading
from typing import Any
import queue

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioConfig:
    """Audio I/O settings.

    Attributes
    ----------
    fs_rec : int
        Recording sample rate in Hz. Must match what the STT model expects
        (16000 for Whisper).
    channels : int
        Number of input channels to record.
    max_rec_duration : float
        Maximum recording duration in seconds.

    Raises
    ------
    ValueError
        If the sample rate, the channel count or the duration is not positive.
    """
    fs_rec: int
    channels: int
    max_rec_duration: float

    def __post_init__(self) -> None:
        if self.fs_rec <= 0:
            raise ValueError("fs_rec must be positive.")
        if self.channels < 1:
            raise ValueError("channels must be at least 1.")
        if self.max_rec_duration <= 0:
            raise ValueError("max_rec_duration must be positive.")

    @property
    def max_samples_rec(self) -> int:
        """Maximum number of samples per recording, from duration and rate."""
        return int(self.max_rec_duration * self.fs_rec)


class AudioHandler:
    """Records audio from the default microphone and plays audio back.

    Parameters
    ----------
    audio_config : AudioConfig
        Recording sample rate, channel count and recording duration cap.
    """
    def __init__(self, audio_config: AudioConfig) -> None:
        self.fs_rec = audio_config.fs_rec
        self.channels = audio_config.channels
        self.max_samples_rec = audio_config.max_samples_rec


    def play_audio(self, audio: np.ndarray, fs: int) -> None:
        """Play audio on the default output device and block until it finishes.

        Parameters
        ----------
        audio : np.ndarray
            Audio samples, shape ``(n_samples,)`` or ``(n_samples, channels)``.
        fs : int
            Sample rate of ``audio`` in Hz. Must be the rate the audio was
            generated at, otherwise playback runs at the wrong speed and pitch.
        """
        if len(audio) > 0:
            sd.play(audio, fs)
            sd.wait()

    def record_audio(self) -> np.ndarray:
        """Record from the default microphone between two Enter presses.

        Blocks until Enter is pressed to start, then records until Enter is
        pressed again or ``max_rec_duration`` is reached. The final duration
        can slightly exceed the cap, by the few blocks still queued when the
        stream closes.

        Returns
        -------
        np.ndarray
            Recorded samples, shape ``(n_samples, channels)``, dtype float32,
            sampled at ``fs_rec``. Shape ``(0, channels)`` if nothing was
            recorded.

        Notes
        -----
        If the duration cap ends the recording, the Enter-listening thread
        stays blocked and takes the next Enter press (see TODO).
        """
        input("Press Enter to start recording.")
        logger.debug("Recording started")

        myrecording = []
        n_samples = 0
        q = queue.Queue()
        stop = threading.Event()

        def wait_for_enter() -> None:
            """Block on stdin and signal the recording loop to stop on Enter."""
            input("Recording... press Enter to stop.")
            stop.set()

        def callback(indata: np.ndarray, _frames: int, _time: Any, status: sd.CallbackFlags) -> None:
            """Called from PortAudio's thread for each block; queues a copy of it.

            ``indata`` is reused by PortAudio after return, so it must be copied.
            """
            if status:
                logger.warning("Input stream status: %s", status)
            q.put(indata.copy())

        with sd.InputStream(samplerate=self.fs_rec, channels=self.channels, callback=callback):
            threading.Thread(target=wait_for_enter, daemon=True).start()

            while not stop.is_set() and n_samples < self.max_samples_rec:
                try:
                    block = q.get(timeout=0.1)
                except queue.Empty:
                    continue

                myrecording.append(block)
                n_samples += len(block)

            if n_samples >= self.max_samples_rec:
                logger.warning("Recording cut at max_rec_duration (%.2f s)", self.max_samples_rec / self.fs_rec)

        while True:
            try:
                block = q.get_nowait()
                myrecording.append(block)
                n_samples += len(block)
            except queue.Empty:
                break

        logger.debug("Recording stopped")

        return np.concatenate(myrecording) if len(myrecording) != 0 else np.zeros([0, self.channels], dtype=np.float32)

    def stream_chunks(self, block_size: int) -> Iterator[np.ndarray]:
        """Stream microphone audio in fixed-size blocks.

        Opens the input stream once and yields blocks until the caller stops
        iterating, which closes the stream.

        Parameters
        ----------
        block_size : int
            Number of samples per block (e.g. 512 for Silero VAD at 16 kHz).

        Yields
        ------
        np.ndarray
            Consecutive blocks, shape ``(block_size, channels)``, float32,
            sampled at ``fs_rec``.

        Notes
        -----
        The stream stays open as long as the generator is alive. Iterate over
        it directly (``for block in handler.stream_chunks(...)``), or close it
        explicitly, so the microphone is not left open, for example during
        playback.
        """
        q = queue.Queue()

        def callback(indata: np.ndarray, _frames: int, _time: Any, status: sd.CallbackFlags) -> None:
            """Called from PortAudio's thread for each block; queues a copy of it.

            ``indata`` is reused by PortAudio after return, so it must be copied.
            """
            if status:
                logger.warning("Input stream status: %s", status)
            q.put(indata.copy())

        logger.debug("Opening the microphone stream")

        with sd.InputStream(samplerate=self.fs_rec, channels=self.channels,
                            blocksize=block_size, callback=callback):
            while True:
                try:
                    block = q.get(timeout=0.1)
                except queue.Empty:
                    continue

                yield block
