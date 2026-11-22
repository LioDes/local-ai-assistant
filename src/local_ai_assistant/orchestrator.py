import numpy as np

import local_ai_assistant.audio.sound as sound
import local_ai_assistant.audio.synthesis as synthesis
import local_ai_assistant.audio.transcription as transcription
import local_ai_assistant.llm as llm

def init_program(fs: int, channels: int, model_paths: dict) -> dict:
    # TODO: Add the init of the whisper here and understand why I cannot 
    # add the setup_llm yet
    print("[INFO] Initialising the program...")
    sound.setup_recorder(fs, channels)
    print("[INFO] Audio recorder set up.")
    transcription.init_stt(model_paths['stt_path'])
    print("[INFO] Speech-To-Text set up.")
    #model, tokenizer = setup_llm(model_path)
    #print("[INFO] LLM set up.")
    tts_model = synthesis.setup_tts(model_paths['tts_path'])
    print("[INFO] Text-To-Speech set up.")
    
    models = {
        "tts_model": tts_model,
        # Add LLM here later
    }
    return models


def main() -> None:
    fs = 16000
    max_duration = 60  # seconds
    channels = 1
    enable_thinking = False
    max_tokens = 1024
    debug = True
    model_paths = {
        "stt_path": "mlx-community/whisper-large-v3-turbo", #"mlx-community/whisper-tiny-mlx"
        "llm_path": "mlx-community/Qwen3-4B-4bit",
        "tts_path": "mlx-community/Kokoro-82M-bf16",
    }

    #tts_model = init_program(fs=fs, channels=channels, model_path=model_path)
    models = init_program(fs=fs, channels=channels, model_paths=model_paths)
    

    myrecording = sound.record_audio(fs, max_duration)
    if debug:
        print(f"[DEBUG] Recorded audio: {myrecording}, max value: {abs(myrecording).max()}")

    mytext, _ = transcription.transcribe(myrecording, model_path=model_paths["stt_path"])
    if debug:
        print(f"[DEBUG] Received text: {mytext}")

    # The following is here for the moment because it causes NaN in the recorder if it is setup 
    # before recording the frame. This must be investigated for next steps (loop talking, refactoring)
    model, tokenizer = llm.setup_llm(model_paths["llm_path"])
    print("[INFO] LLM set up.")
    answer = llm.llm_inference(model, tokenizer, mytext, thinking=enable_thinking, max_tokens=max_tokens)
    if debug:
        print(f"[DEBUG] Generated text: {answer}")

    # TODO (refactor): this rebinds fs (16 kHz recording rate) to Kokoro's 24 kHz.    
    # Harmless in one-shot mode, but in a loop the next record_audio() would trim with the wrong rate.
    audio, fs = synthesis.sythesise_audio(models["tts_model"], answer)
    audio = np.concatenate(audio)
    if debug:
        print(f"[DEBUG] Generated audio: {audio}")
        print(f"[DEBUG] Number of generated chunks: {len(audio)}, generated max value: {np.abs(audio).max()}")

    sound.play_audio(audio, fs)


if __name__ == "__main__":
    main()
