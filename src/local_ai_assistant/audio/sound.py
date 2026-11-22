import sounddevice as sd
import numpy as np
import sys
import queue
import threading


def play_audio(audio: np.ndarray, fs: int) -> None:
    sd.play(audio, fs)
    sd.wait()


def setup_recorder(fs: int, channels: int) -> None:
    sd.default.samplerate = fs
    sd.default.channels = channels


def record_audio(fs: int, max_duration: float) -> np.ndarray:
    input("[INFO] Start recording by pressing the Enter key.")
    print("[INFO] Recording started")

    q = queue.Queue()
    stop = threading.Event()
    myrecording = []
    max_samples = int(max_duration * fs)

    def wait_for_enter() -> None:
        input("[INFO] Recording in progress, stop the recording by pressing the Enter key...")
        stop.set()

    def callback(indata, frames, time, status):
        """This is called (from a separate thread) for each audio block."""
        if status:
            print(status, file=sys.stderr)
        q.put(indata.copy())

    n_samples = 0
    with sd.InputStream(samplerate=fs, callback=callback):
        threading.Thread(target=wait_for_enter, daemon=True).start()

        while not stop.is_set() and n_samples < max_samples:
            try:
                block = q.get(timeout=0.1)
            except queue.Empty:
                continue

            myrecording.append(block)
            n_samples += len(block)

        print("[INFO] Stop recording...")

    while True:
        try:
            block = q.get_nowait()
            myrecording.append(block)
            n_samples += len(block)
        except queue.Empty:
            break

    print(
        f"[INFO] Recording stopped, duration: {n_samples/fs:.2f}s."
    )

    return np.concatenate(myrecording) if len(myrecording) != 0 else np.array([])
