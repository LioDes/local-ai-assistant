"""Orchestrator: wires the components into a voice assistant and runs it.

Pipeline for one turn: record (sound) → transcribe (STT) → answer (LLM)
→ synthesise (TTS) → play (sound). ``main`` is the CLI entry point
(``run-agent``).
"""
import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import tomllib

import numpy as np

from local_ai_assistant.audio.sound import AudioConfig, AudioHandler
from local_ai_assistant.audio.synthesis import TTSConfig, TextToSpeech
from local_ai_assistant.audio.transcription import STTConfig, SpeechToText
from local_ai_assistant.audio.vad import VADConfig, VADHandler
from local_ai_assistant.llm import LLMConfig, LargeLanguageModel

DEFAULT_CONFIG_PATH = Path("configs") / "config.toml"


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
        If True, prints intermediate results (audio statistics, transcribed
        and generated text) at each step of a turn.
    """
    audio: AudioConfig
    vad: VADConfig
    stt: STTConfig
    llm: LLMConfig
    tts: TTSConfig
    use_vad: bool
    debug: bool


class Orchestrator:
    """Runs the voice assistant pipeline.

    All components are loaded and warmed up at construction, so the first
    turn is as fast as the following ones.

    Parameters
    ----------
    config : OrchestratorConfig
        Settings for every component, plus the debug flag.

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
        print("[INFO] Initialising the program...")
        self.debug = config.debug
        self.use_vad = config.use_vad

        self.audio_handler = AudioHandler(config.audio)
        print("[INFO] Audio recorder & player set up.")
        self.vad_handler = VADHandler(config.vad)
        print("[INFO] VAD set up.")
        self.stt_handler = SpeechToText(config.stt)
        print("[INFO] Speech-To-Text set up.")
        self.llm_handler = LargeLanguageModel(config.llm)
        print("[INFO] LLM set up.")
        self.tts_handler = TextToSpeech(config.tts)
        print("[INFO] Text-To-Speech set up.")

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
        if self.use_vad:
            myrecording = self.vad_handler.record_stream(audio_handler=self.audio_handler)
        else:
            myrecording = self.audio_handler.record_audio()
        print(f"[INFO] Recording complete, duration: {len(myrecording)/self.audio_handler.fs_rec:.2f}s., shape: {myrecording.shape}")

        if len(myrecording) == 0:
            print("[INFO] Empty recording, skipping turn.")
            return False

        if self.debug:
            print(f"[DEBUG] Recorded audio: {myrecording}, max value: {np.abs(myrecording).max()}, non zero duration: {np.flatnonzero(myrecording)[-1] / self.audio_handler.fs_rec:.2f}s.")

        mytext, _ = self.stt_handler.transcribe(myrecording)
        if self.debug:
            print(f"[DEBUG] Received text: {mytext}")
        if not mytext.strip():
            print("[INFO] Empty transcription, skipping turn.")
            return False

        answer = self.llm_handler.generate_answer(mytext)
        if self.debug:
            print(f"[DEBUG] Generated text: {answer}")

        stop_conversation = self.llm_handler.is_stop_request(answer)
        if stop_conversation:
            answer = "Goodbye, I'll wait for your next call Sir!"

        audio = self.tts_handler.synthesise_audio(answer)
        if self.debug:
            print(f"[DEBUG] Generated audio: {audio}")
            if len(audio) > 0:
                print(f"[DEBUG] Number of generated samples: {len(audio)}, generated max value: {np.abs(audio).max()}")

        self.audio_handler.play_audio(audio, self.tts_handler.fs)

        return stop_conversation

    def run(self) -> None:
        """Greet the user, then run conversation turns until asked to stop.

        The loop ends when the LLM signals a stop request or on Ctrl+C.
        """
        audio = self.tts_handler.synthesise_audio("What can I do for you Sir?")
        self.audio_handler.play_audio(audio, self.tts_handler.fs)

        try:
            while not self.run_iteration():
                pass
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted, closing the conversation.")

        print("[INFO] Conversation closed, exiting program...")


def create_config(path: str | Path = DEFAULT_CONFIG_PATH) -> OrchestratorConfig:
    """Build the assistant configuration from a TOML file.

    The file has top-level ``debug`` and ``use_vad`` keys and one section
    per component (``[audio]``, ``[vad]``, ``[stt]``, ``[llm]``, ``[tts]``)
    whose keys match the fields of the corresponding config dataclass.
    Values derived from other settings are not read from the file: the
    recording rate (``audio.fs_rec`` and ``vad.fs``) comes from the STT
    model, and ``vad.max_rec_duration`` and ``vad.debug`` are copied from
    ``audio.max_rec_duration`` and ``debug``.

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
    KeyError
        If a required top-level key or section is missing.
    TypeError
        If a section has an unknown key, misses a required one, or sets a
        derived value.
    ValueError
        If a value fails the validation of its config dataclass.
    """
    with open(path, "rb") as f:
        raw_config = tomllib.load(f)

    debug = raw_config["debug"]

    # Declare Gen AI configs before audio to get correct fs
    stt_config = STTConfig(**raw_config["stt"])
    llm_config = LLMConfig(**raw_config["llm"])
    tts_config = TTSConfig(**raw_config["tts"])

    fs_rec = stt_config.fs
    audio_config = AudioConfig(fs_rec=fs_rec, **raw_config["audio"])
    vad_config = VADConfig(**raw_config["vad"],
                            max_rec_duration=audio_config.max_rec_duration,
                            fs=fs_rec,
                            debug=debug
                            )

    return OrchestratorConfig(audio=audio_config,
                              vad=vad_config,
                              stt=stt_config,
                              llm=llm_config,
                              tts=tts_config,
                              use_vad=raw_config["use_vad"],
                              debug=debug)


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
    orchestrator = Orchestrator(config=config)
    orchestrator.run()


if __name__ == "__main__":
    main()
