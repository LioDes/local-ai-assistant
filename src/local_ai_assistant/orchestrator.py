"""Orchestrator: wires the components into a voice assistant and runs it.

Pipeline for one turn: record (sound) → transcribe (STT) → answer (LLM)
→ synthesise (TTS) → play (sound). ``main`` is the CLI entry point
(``run-agent``).
"""
import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
import time
import tomllib

import numpy as np

from local_ai_assistant.audio.sound import AudioConfig, AudioHandler
from local_ai_assistant.audio.synthesis import TTSConfig, TextToSpeech
from local_ai_assistant.audio.transcription import STTConfig, SpeechToText
from local_ai_assistant.audio.vad import VADConfig, VADHandler
from local_ai_assistant.llm import LLMConfig, LargeLanguageModel

DEFAULT_CONFIG_PATH = Path("configs") / "config.toml"
PACKAGE_LOGGER = "local_ai_assistant"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrchestratorConfig:
    """Settings for the whole assistant.

    Attributes
    ----------
    audio : AudioConfig
        Recording and playback settings. ``fs_rec`` must match ``stt.fs``
        and, when ``use_vad`` is True, ``vad.fs``.
    vad : VADConfig
        Voice activity detection settings, used when ``use_vad`` is True.
    stt : STTConfig
        Speech-to-text settings.
    llm : LLMConfig
        Language model settings.
    tts : TTSConfig
        Text-to-speech settings. Playback uses the model's output rate.
    use_vad : bool
        If True, recording starts and stops automatically on speech (VAD).
        If False, recording starts and stops with the Enter key.
    debug : bool
        If True, the package logs at DEBUG level (VAD states, audio
        statistics, raw answers); otherwise at INFO level.
    """
    audio: AudioConfig
    vad: VADConfig
    stt: STTConfig
    llm: LLMConfig
    tts: TTSConfig
    use_vad: bool
    debug: bool

    def __post_init__(self) -> None:
        if not isinstance(self.debug, bool):
            raise ValueError(f"debug must be a boolean, got {self.debug!r}")
        if not isinstance(self.use_vad, bool):
            raise ValueError(f"use_vad must be a boolean, got {self.use_vad!r}")

class Orchestrator:
    """Runs the voice assistant pipeline.

    All components are loaded and warmed up at construction, so the first
    turn is as fast as the following ones.

    Parameters
    ----------
    config : OrchestratorConfig
        Settings for every component.

    Attributes
    ----------
    audio_handler : AudioHandler
        Records the user and plays the answer.
    stt_handler : SpeechToText
        Transcribes the recording.
    llm_handler : LargeLanguageModel
        Generates the answer and keeps the conversation history.
    tts_handler : TextToSpeech
        Synthesises the answer.
    vad_handler : VADHandler
        Detects speech in the microphone stream and returns each utterance.
    """
    def __init__(self, config: OrchestratorConfig) -> None:
        self.use_vad = config.use_vad
        self.ai_name = config.llm.ai_name

        start = time.perf_counter()
        self.audio_handler = AudioHandler(config.audio)
        self.vad_handler = VADHandler(config.vad)
        logger.info("VAD loaded (Silero) in %.1f s", time.perf_counter() - start)

        start = time.perf_counter()
        self.stt_handler = SpeechToText(config.stt)
        logger.info("STT loaded (%s) in %.1f s", config.stt.model_path, time.perf_counter() - start)

        start = time.perf_counter()
        self.llm_handler = LargeLanguageModel(config.llm)
        logger.info("LLM loaded (%s) in %.1f s", config.llm.model_path, time.perf_counter() - start)

        start = time.perf_counter()
        self.tts_handler = TextToSpeech(config.tts)
        logger.info("TTS loaded (%s, voice %s) in %.1f s",
                    config.tts.tts_path, config.tts.voice, time.perf_counter() - start)

    def say(self, text: str) -> None:
        """Print the assistant's line, then synthesise and play it."""
        print(f"{self.ai_name}: {text}")
        audio = self.tts_handler.synthesise_audio(text)
        self.audio_handler.play_audio(audio, self.tts_handler.fs)

    def run_iteration(self) -> bool:
        """Run one conversation turn.

        Records the user, transcribes the recording, generates an answer
        with the conversation history as context, then synthesises and
        plays it. Blocks until playback ends. With ``use_vad``, recording
        starts on speech and stops after a silence; otherwise it starts and
        stops with the Enter key. Empty recordings and empty transcriptions
        skip the rest of the turn.

        Returns
        -------
        bool
            True if the user asked to end the conversation, False otherwise.
        """
        fs_rec = self.audio_handler.fs_rec
        if self.use_vad:
            print("Listening...")
            myrecording = self.vad_handler.record_stream(audio_handler=self.audio_handler)
        else:
            myrecording = self.audio_handler.record_audio()
        logger.info("Recorded %.2f s", len(myrecording) / fs_rec)

        if len(myrecording) == 0:
            logger.info("Empty recording, skipping turn")
            return False

        if logger.isEnabledFor(logging.DEBUG):
            # Guarded: these statistics scan the whole recording
            nonzero = np.flatnonzero(myrecording)
            last_nonzero = (nonzero[-1] + 1) / fs_rec if len(nonzero) else 0.0
            logger.debug("Recording stats: peak %.3f, non-zero up to %.2f s",
                         np.abs(myrecording).max(), last_nonzero)

        start = time.perf_counter()
        mytext, _ = self.stt_handler.transcribe(myrecording)
        stt_time = time.perf_counter() - start
        mytext = mytext.strip()
        if not mytext:
            logger.info("Empty transcription, skipping turn (STT %.2f s)", stt_time)
            return False
        print(f"You: {mytext}")

        start = time.perf_counter()
        answer = self.llm_handler.generate_answer(mytext)
        llm_time = time.perf_counter() - start

        stop_conversation = self.llm_handler.is_stop_request(answer)
        if stop_conversation:
            logger.info("Stop request detected, ending the conversation")
            answer = "Goodbye, I'll wait for your next call Sir!"
        elif not answer.strip():
            logger.warning("The LLM returned an empty answer")

        print(f"{self.ai_name}: {answer}")
        start = time.perf_counter()
        audio = self.tts_handler.synthesise_audio(answer)
        tts_time = time.perf_counter() - start
        logger.info("Turn timings: STT %.2f s, LLM %.2f s, TTS %.2f s (answer audio %.2f s)",
                    stt_time, llm_time, tts_time, len(audio) / self.tts_handler.fs)

        self.audio_handler.play_audio(audio, self.tts_handler.fs)

        return stop_conversation

    def run(self) -> None:
        """Greet the user, then run conversation turns until asked to stop.

        The loop ends when the LLM signals a stop request or on Ctrl+C.
        """
        if self.use_vad:
            how_to_talk = "speak whenever you like, a pause ends your turn"
        else:
            how_to_talk = "press Enter to start and stop each turn"
        print(f"\n{self.ai_name} is ready: {how_to_talk}. Say goodbye or press Ctrl+C to quit.\n")

        try:
            self.say("What can I do for you Sir?")
            while not self.run_iteration():
                pass
        except KeyboardInterrupt:
            print()  # move past the ^C echoed by the terminal
            logger.info("Interrupted by Ctrl+C")

        print(f"{self.ai_name} stopped. See you next time.")


def create_config(path: str | Path = DEFAULT_CONFIG_PATH) -> OrchestratorConfig:
    """Build the assistant configuration from a TOML file.

    The file has top-level ``debug`` and ``use_vad`` keys and one section
    per component (``[audio]``, ``[vad]``, ``[stt]``, ``[llm]``, ``[tts]``)
    whose keys match the fields of the corresponding config dataclass.
    Values derived from other settings are not read from the file: the
    recording rate (``audio.fs_rec`` and ``vad.fs``) comes from the STT
    model, and ``vad.max_rec_duration`` is copied from
    ``audio.max_rec_duration``.

    Parameters
    ----------
    path : str or Path, optional
        Path to the TOML file. A relative path is resolved from the current
        working directory. Defaults to ``configs/config.toml``.

    Returns
    -------
    OrchestratorConfig
        The validated configuration for every component.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    tomllib.TOMLDecodeError
        If the file is not valid TOML.
    ValueError
        - If a value fails the validation of its config dataclass.
        - If a section or top-level key is missing.
    TypeError
        If a section has an unknown key, misses a required one, or sets a
        derived value.
    """
    with open(path, "rb") as f:
        raw_config = tomllib.load(f)

    for section in ("audio", "vad", "stt", "llm", "tts"):
        if section not in raw_config:
            raise ValueError(f"{path}: missing [{section}] section")
    for key in ("debug", "use_vad"):
        if key not in raw_config:
            raise ValueError(f"{path}: missing top-level key '{key}'")

    config_diff = set(raw_config) - {"audio", "vad", "stt", "llm", "tts", "debug", "use_vad"}
    if len(config_diff) > 0:
        raise ValueError(f"{path}: Unknown keys {config_diff}")

    # Declare Gen AI configs before audio to get correct fs
    stt_config = STTConfig(**raw_config["stt"])
    llm_config = LLMConfig(**raw_config["llm"])
    tts_config = TTSConfig(**raw_config["tts"])

    fs_rec = stt_config.fs
    audio_config = AudioConfig(fs_rec=fs_rec, **raw_config["audio"])
    vad_config = VADConfig(**raw_config["vad"],
                            max_rec_duration=audio_config.max_rec_duration,
                            fs=fs_rec,
                            )

    return OrchestratorConfig(audio=audio_config,
                              vad=vad_config,
                              stt=stt_config,
                              llm=llm_config,
                              tts=tts_config,
                              use_vad=raw_config["use_vad"],
                              debug=raw_config["debug"])


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments of ``run-agent``.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments to parse, without the program name. Defaults to
        ``sys.argv[1:]``; pass a list to call it from tests.

    Returns
    -------
    argparse.Namespace
        Parsed arguments, with ``config`` as a ``Path``.
    """
    parser = argparse.ArgumentParser(
        prog="run-agent",
        description="Run the local voice assistant.",
    )
    parser.add_argument(
        "-c", "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="path to the TOML configuration file (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point: build the configuration and run the assistant.

    Settings are read from a TOML file, ``configs/config.toml`` by default,
    or the file given with ``--config``.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments, without the program name. Defaults to
        ``sys.argv[1:]``.
    """
    args = parse_args(argv)
    config = create_config(args.config)
    setup_logging(debug=config.debug)
    logger.info("Config loaded from %s", args.config)

    print("Loading the models, this can take a moment...")
    orchestrator = Orchestrator(config=config)
    orchestrator.run()


def setup_logging(debug: bool) -> None:
    """Configure logging for the whole program. Call it once, from ``main``.

    Third-party libraries stay at WARNING, so their debug output does not
    flood the console; only this package's level follows ``debug``.

    Parameters
    ----------
    debug : bool
        If True, this package logs at DEBUG level, otherwise at INFO level.
    """
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger(PACKAGE_LOGGER).setLevel(logging.DEBUG if debug else logging.INFO)


if __name__ == "__main__":
    main()
