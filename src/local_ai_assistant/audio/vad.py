from enum import Enum
from collections import deque
import math

import numpy as np
from silero_vad import load_silero_vad
import torch


class VADStatus(Enum):
    IDLE = 1
    SPEECH = 2


class VAD:
    def __init__(self) -> None:
        self.model = load_silero_vad(onnx=True)
        self.fs = 16000

    def predict(self, chunk: np.ndarray) -> float:
        return self.model(torch.from_numpy(chunk), self.fs).item()


class VADFSM:
    def __init__(self, prob_up: float, prob_down: float, n_up: int, n_down: int) -> None:
        self.status = VADStatus.IDLE
        self.chunk_list = []
        self.prob_up, self.prob_down = prob_up, prob_down
        self.n_up, self.n_down = n_up, n_down
        self.counter = 0
        self.rolling_window = deque(maxlen=math.ceil(0.3*16000/512))
        self.max_chunk = math.ceil(60*16000/512)

    def close_stream(self):
        recording = np.concatenate(self.chunk_list)
        self.counter = 0
        self.chunk_list = []
        self.rolling_window.clear()
        return recording

    def process(self, chunk: np.ndarray, prob: float) -> np.ndarray | None:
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
            if len(self.chunk_list) > self.max_chunk:
                self.status = VADStatus.IDLE
                recording = self.close_stream()
                return recording
            if prob <= self.prob_down:
                # Candidate for triggering the change from SPEECH -> IDLE
                self.counter += 1
                if self.counter >= self.n_down:
                    self.status = VADStatus.IDLE
                    recording = self.close_stream()
                    return recording
            else:
                self.counter = 0
            return None


def main():
    from local_ai_assistant.audio.sound import AudioConfig, AudioHandler

    prob_up = 0.0
    prob_down = 0.01
    n_up = 5 #np.ceil(0.3*16000/512)
    n_down = 20 #np.ceil(0.6*16000/512)
    audio_config = AudioConfig(fs_rec=16000, fs_play=24000, channels=1, max_rec_duration=512/16000)
    audio_handler = AudioHandler(audio_config=audio_config)
    vad = VAD()
    vad_status = VADFSM(prob_up, prob_down, n_up, n_down)
    chunk_size = 512

    try:
        for chunk in audio_handler.stream_chunks(chunk_size):
            chunk = chunk.reshape([-1, ])
            prob = vad.predict(chunk)
            audio = vad_status.process(chunk, prob)
            #print(f"[DEBUG] Current voice probability: {prob:.2f}")
            print(f"[DEBUG] Current vad status: {vad_status.status} (VAD out prob: {prob:.2f}, Counter: {vad_status.counter}), return type: {"empty" if audio is None else "audio"}")
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted, closing the conversation.")
    return 0


if __name__ == "__main__":
    main()