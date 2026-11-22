import sounddevice as sd
import time
import numpy as np

def play_audio(audio: np.ndarray, fs: int) -> None:
    sd.play(audio, fs)
    sd.wait()


def setup_recorder(fs: int, channels: int) -> None:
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