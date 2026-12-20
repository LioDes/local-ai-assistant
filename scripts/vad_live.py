"""Live check of the VAD on the microphone, for tuning thresholds and durations.

Streams the microphone through Silero VAD and the state machine, and prints
each chunk's speech probability, the FSM state and when an utterance is
emitted. Needs a microphone; stop with Ctrl+C.

Run from the repository root:
    uv run python scripts/vad_live.py
"""
from local_ai_assistant.audio.sound import AudioConfig, AudioHandler
from local_ai_assistant.audio.vad import VADConfig, VADHandler
from local_ai_assistant.orchestrator import setup_logging


def main() -> None:
    """Run the live VAD check with the settings defined below."""
    prob_up = 0.2
    prob_down = 0.1
    time_chunk_ms = 32
    time_up_ms = 200
    time_down_ms = 600
    time_rolling_ms = 300
    max_rec_duration = 60
    fs = 16000

    # DEBUG shows each chunk's probability and the FSM state changes
    setup_logging(debug=True)

    audio_config = AudioConfig(fs_rec=fs, channels=1, max_rec_duration=512/16000)
    vad_config = VADConfig(prob_up=prob_up,
                           prob_down=prob_down,
                           time_chunk_ms=time_chunk_ms,
                           time_up_ms=time_up_ms,
                           time_down_ms=time_down_ms,
                           time_rolling_ms=time_rolling_ms,
                           max_rec_duration=max_rec_duration,
                           fs=fs,
                           )

    audio_handler = AudioHandler(audio_config=audio_config)

    vad_handler = VADHandler(vad_config)

    while True:
        try:
            myrecording = vad_handler.record_stream(audio_handler=audio_handler)
            print(f"Utterance: {len(myrecording)/audio_handler.fs_rec:.2f} s, shape {myrecording.shape}")

        except KeyboardInterrupt:
            print("\nInterrupted, stopping the VAD check.")
            break


if __name__ == "__main__":
    main()
