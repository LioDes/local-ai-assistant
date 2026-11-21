import sounddevice as sd
import time
import numpy as np

def setup_recorder(fs: int, channels: int):
    sd.default.samplerate = fs
    sd.default.channels = channels


def record_audio(fs: int, max_duration: float) -> np.ndarray:
    print("[INFO] Start recording by pressing the Enter key.")
    input()
    print("[INFO] Recording started")

    start_time = time.monotonic()
    myrecording = sd.rec(int(max_duration * fs))
    print("[INFO] Recording in progress, stop the recording by pressing the Enter key...")

    input()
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
    max_duration = 2  # seconds
    channels = 1

    setup_recorder(fs, channels)

    myrecording = record_audio(fs, max_duration)

    print(myrecording, myrecording.shape)


if __name__ == "__main__":
    main()
