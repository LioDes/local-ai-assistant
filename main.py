import sounddevice as sd
import time
import numpy as np
import os
# In code for the moment, in a .env later
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import mlx_whisper
from mlx_lm import load, generate
from mlx_audio.tts.utils import load_model

def setup_llm(model_path: str) -> tuple:
    return load(model_path)


def setup_tts(model_path: str):
    return load_model(model_path)


def sythesise_audio(model, text: str) -> np.ndarray:
    audio = []
    fs = 24000

    for result in model.generate(text, lang_code="b", voice="bm_daniel"):
        audio.append(np.array(result.audio))
    
    return audio, fs


def play_audio(audio: np.ndarray, fs: int):
    sd.play(audio, fs)
    sd.wait()


def llm_inference(model, tokenizer, request: str, thinking: bool = False, max_tokens: int = 512) -> str:
    print("[INFO] Model inference started...")

    model_prompt = "You are a concise voice assistant. Answer in british english, with one or two sentences."

    messages = [
        {"role": "system", "content": model_prompt},
        {"role": "user", "content": request},
        ]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True,
        enable_thinking=thinking
    )

    print("[INFO] Answering query")
    text = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=None)
    print("[INFO] Answer generated")

    return text


def transcribe(myrecording: np.ndarray, whisper_tiny: bool=True, language: str | None = 'en') -> tuple[str, str]:
    # TODO: Check language before transcription if is of bad quality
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


def init_program(fs: int, channels: int, model_path: str) -> tuple:
    # TODO: Add the init of the whisper here and understand why I cannot 
    # add the setup_llm yet
    print("[INFO] Initialising the program...")
    setup_recorder(fs, channels)
    print("[INFO] Audio recorder set up.")
    #model, tokenizer = setup_llm(model_path)
    #print("[INFO] LLM set up.")

    #return model, tokenizer


def main():
    fs = 16000
    max_duration = 60  # seconds
    channels = 1
    use_whisper_tiny = False
    enable_thinking = False
    model_path = "mlx-community/Qwen3-4B-4bit"
    tts_path = "mlx-community/Kokoro-82M-bf16"
    max_tokens = 1024
    debug = True

    init_program(fs=fs, channels=channels, model_path=model_path)
    #model, tokenizer = init_program(fs=fs, channels=channels, model_path=model_path)

    myrecording = record_audio(fs, max_duration)
    if debug:
        print(f"[DEBUG] Recorded audio: {myrecording}, max value: {abs(myrecording).max()}")

    mytext, _ = transcribe(myrecording, whisper_tiny=use_whisper_tiny)
    if debug:
        print(f"[DEBUG] Received text: {mytext}")

    # The following is here for the moment because it causes NaN in the recorder if it is setup 
    # before recording the frame. This must be investigated for next steps (loop talking, refactoring)
    model, tokenizer = setup_llm(model_path)
    print("[INFO] LLM set up.")
    answer = llm_inference(model, tokenizer, mytext, thinking=enable_thinking, max_tokens=max_tokens)
    if debug:
            print(f"[DEBUG] Generated text: {answer}")

    tts_model = setup_tts(tts_path)
    # TODO (refactor): this rebinds fs (16 kHz recording rate) to Kokoro's 24 kHz.    
    # Harmless in one-shot mode, but in a loop the next record_audio() would trim with the wrong rate.
    audio, fs = sythesise_audio(tts_model, answer)
    audio = np.concatenate(audio)
    if debug:
        print(f"[DEBUG] Generated audio: {audio}")
        print(f"[DEBUG] Number of generated chunks: {len(audio)}, generated max value: {np.abs(audio).max()}")

    play_audio(audio, fs)

if __name__ == "__main__":
    main()
