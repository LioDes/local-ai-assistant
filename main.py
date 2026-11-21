import sounddevice as sd
import time
import numpy as np
import os
# In code for the moment, in a .env later
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx_whisper

def transcribe(myrecording: np.ndarray, whisper_tiny: bool=True, language: str | None = 'en') -> (str, str):
    # TODO: CHeck language before transcription if is of bad quality
    print("[INFO] Transcription started")

    myrecording = myrecording[:,0]

    if whisper_tiny:
        print("[INFO] Using whisper tiny...")
        transcription = mlx_whisper.transcribe(myrecording, path_or_hf_repo="mlx-community/whisper-tiny-mlx", verbose=None, language=language)
    else:
        print("[INFO] Using whisper large turbo...")
        transcription = mlx_whisper.transcribe(myrecording, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", verbose=None, language=language)

    print(f"[INFO] Transcription finished, detected/set language: {transcription['language']}")

    return transcription['text'], transcription['language']


def setup_recorder(fs: int, channels: int):
    sd.default.samplerate = fs
    sd.default.channels = channels


def record_audio(fs: int, max_duration: float) -> np.ndarray:
    input("[INFO] Start recording by pressing the Enter key.")
    print("[INFO] Recording started")

    start_time = time.monotonic()
    myrecording = sd.rec(int(max_duration * fs))

    input("[INFO] Recording in progress, stop the recording by pressing the Enter key...")
    print("[INFO] Stop recording...")
    stop_time = time.monotonic()
    sd.stop()
    rec_duration = stop_time-start_time
    rec_duration_cap = min(rec_duration, max_duration)
    myrecording = myrecording[:int(rec_duration_cap*fs)]
    print(
        f"[INFO] Recording stopped, duration: {rec_duration_cap:.2f}s."
        f"{' (Recording cropped)' if rec_duration > max_duration else ''}"
    )

    return myrecording


def main():
    fs = 16000
    max_duration = 60  # seconds
    channels = 1

    setup_recorder(fs, channels)

    myrecording = record_audio(fs, max_duration)

    mytext, _ = transcribe(myrecording)

    print(mytext)


if __name__ == "__main__":
    main()
