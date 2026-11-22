import numpy as np

import local_ai_assistant.audio.sound as sound
import local_ai_assistant.audio.synthesis as synthesis
import local_ai_assistant.audio.transcription as transcription
import local_ai_assistant.llm as llm

def init_program(fs: int, channels: int, model_path: str) -> None:
    # TODO: Add the init of the whisper here and understand why I cannot 
    # add the setup_llm yet
    print("[INFO] Initialising the program...")
    sound.setup_recorder(fs, channels)
    print("[INFO] Audio recorder set up.")
    #model, tokenizer = setup_llm(model_path)
    #print("[INFO] LLM set up.")

    #return model, tokenizer


def main() -> None:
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

    myrecording = sound.record_audio(fs, max_duration)
    if debug:
        print(f"[DEBUG] Recorded audio: {myrecording}, max value: {abs(myrecording).max()}")

    mytext, _ = transcription.transcribe(myrecording, whisper_tiny=use_whisper_tiny)
    if debug:
        print(f"[DEBUG] Received text: {mytext}")

    # The following is here for the moment because it causes NaN in the recorder if it is setup 
    # before recording the frame. This must be investigated for next steps (loop talking, refactoring)
    model, tokenizer = llm.setup_llm(model_path)
    print("[INFO] LLM set up.")
    answer = llm.llm_inference(model, tokenizer, mytext, thinking=enable_thinking, max_tokens=max_tokens)
    if debug:
        print(f"[DEBUG] Generated text: {answer}")

    tts_model = synthesis.setup_tts(tts_path)
    # TODO (refactor): this rebinds fs (16 kHz recording rate) to Kokoro's 24 kHz.    
    # Harmless in one-shot mode, but in a loop the next record_audio() would trim with the wrong rate.
    audio, fs = synthesis.sythesise_audio(tts_model, answer)
    audio = np.concatenate(audio)
    if debug:
        print(f"[DEBUG] Generated audio: {audio}")
        print(f"[DEBUG] Number of generated chunks: {len(audio)}, generated max value: {np.abs(audio).max()}")

    sound.play_audio(audio, fs)


if __name__ == "__main__":
    main()
