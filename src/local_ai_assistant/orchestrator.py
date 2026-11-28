"""Orchestrator: wires the components into a voice assistant and runs it.

Pipeline for one turn: record (sound) → transcribe (STT) → answer (LLM)
→ synthesise (TTS) → play (sound). ``main`` is the CLI entry point
(``run-agent``).
"""
from dataclasses import dataclass

import numpy as np

from local_ai_assistant.audio.sound import AudioConfig, AudioHandler
from local_ai_assistant.audio.synthesis import TTSConfig, TextToSpeech
from local_ai_assistant.audio.transcription import STTConfig, SpeechToText
from local_ai_assistant.audio.vad import VADConfig, VADHandler
from local_ai_assistant.llm import LLMConfig, LargeLanguageModel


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
        Text-to-speech settings. The model's output rate must match
        ``audio.fs_play``.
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

        self.audio_handler.play_audio(audio)

        return stop_conversation

    def run(self) -> None:
        """Greet the user, then run conversation turns until asked to stop.

        The loop ends when the LLM signals a stop request or on Ctrl+C.
        """
        audio = self.tts_handler.synthesise_audio("What can I do for you Sir?")
        self.audio_handler.play_audio(audio)

        try:
            while not self.run_iteration():
                pass
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted, closing the conversation.")

        print("[INFO] Conversation closed, exiting program...")


def main() -> None:
    """CLI entry point: build the configuration and run the assistant.

    Settings are defined here for now and will move to a ``.env`` file.
    """
    # General parameters
    debug = False
    use_vad = True
    # STT parameters
    stt_path = "mlx-community/whisper-large-v3-turbo" # Other tested stt path: "mlx-community/whisper-tiny-mlx"
    stt_language = "en"
    stt_verbose = None    # mlx-whisper: None = silent, False = progress bar, True = also prints text
    # LLM parameters
    llm_path = "mlx-community/Qwen3-4B-4bit"
    llm_verbose = False   # mlx-lm: True = streams text and prints speed/memory stats
    ai_name = 'Hubert'
    enable_thinking = False
    max_tokens = 1024
    # TTS parameters
    tts_path = "mlx-community/Kokoro-82M-bf16"
    tts_language_code = "b"
    tts_voice = "bf_alice" #"bm_daniel"
    # VAD parameters
    # max_rec_duration & fs are declared below
    prob_up = 0.5
    prob_down = 0.3
    time_chunk_ms = 32
    time_up_ms = 200
    time_down_ms = 600
    time_rolling_ms = 300

    # Declare Gen AI configs before audio to get correct fs
    stt_config = STTConfig(model_path=stt_path, language=stt_language, verbose=stt_verbose)
    llm_config = LLMConfig(model_path=llm_path, max_tokens=max_tokens, thinking=enable_thinking, verbose=llm_verbose, ai_name=ai_name)
    tts_config = TTSConfig(tts_path=tts_path, language_code=tts_language_code, voice=tts_voice)

    # Audio channel parameters
    max_rec_duration = 60
    channels = 1
    fs_rec = stt_config.fs
    fs_play = 24000

    audio_config = AudioConfig(fs_rec=fs_rec, fs_play=fs_play, channels=channels, max_rec_duration=max_rec_duration)
    vad_config = VADConfig(prob_up=prob_up,
                           prob_down=prob_down,
                           time_chunk_ms=time_chunk_ms,
                           time_up_ms=time_up_ms,
                           time_down_ms=time_down_ms,
                           time_rolling_ms=time_rolling_ms,
                           max_rec_duration=max_rec_duration,
                           fs=fs_rec, debug=debug
                           )

    config = OrchestratorConfig(audio=audio_config, vad=vad_config, stt=stt_config, llm=llm_config, tts=tts_config, use_vad=use_vad, debug=debug)

    orchestrator = Orchestrator(config=config)

    orchestrator.run()


if __name__ == "__main__":
    main()
