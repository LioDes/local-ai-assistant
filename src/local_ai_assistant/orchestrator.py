import numpy as np

from local_ai_assistant.audio.sound import AudioConfig, AudioHandler
from local_ai_assistant.audio.synthesis import TTSConfig, TextToSpeech
import local_ai_assistant.audio.transcription as transcription
import local_ai_assistant.llm as llm

def init_program(audio_config: AudioConfig, tts_config: TTSConfig, model_paths: dict) -> dict:
    print("[INFO] Initialising the program...")
    audio_handler = AudioHandler(audio_config)
    print("[INFO] Audio recorder set up.")
    transcription.init_stt(model_paths['stt_path'])
    print("[INFO] Speech-To-Text set up.")
    llm_model = llm.setup_llm(model_paths['llm_path'])
    print("[INFO] LLM set up.")
    tts_handler = TextToSpeech(tts_config)
    print("[INFO] Text-To-Speech set up.")
    
    objects = {
        "audio_handler": audio_handler,
        "tts_handler": tts_handler,
        "llm_model": llm_model, # (model, tokenizer)
        # Add other needed models here
    }
    return objects


def main() -> None:

    audio_config = AudioConfig(fs_rec=16000, fs_play=24000, channels=1, max_rec_duration=60)
    tts_config = TTSConfig(tts_path="mlx-community/Kokoro-82M-bf16", language_code="b", voice="bm_daniel")
    
    enable_thinking = False
    max_tokens = 1024
    debug = True
    model_paths = {
        "stt_path": "mlx-community/whisper-large-v3-turbo", #"mlx-community/whisper-tiny-mlx"
        "llm_path": "mlx-community/Qwen3-4B-4bit",
    }

    objects = init_program(audio_config=audio_config, tts_config=tts_config, model_paths=model_paths)
    audio_handler = objects["audio_handler"]
    tts_handler = objects["tts_handler"]
    
    myrecording = audio_handler.record_audio()
    # TODO (loop): if the recording is empty, skip the rest of the turn (continue).

    if debug:
        print(f"[DEBUG] Recorded audio: {myrecording}, max value: {abs(myrecording).max()}, non zero duration: {np.flatnonzero(myrecording)[-1] / audio_handler.fs_rec:.2f}s.")

    mytext, _ = transcription.transcribe(myrecording, model_path=model_paths["stt_path"])
    if debug:
        print(f"[DEBUG] Received text: {mytext}")

    answer = llm.llm_inference(objects['llm_model'], mytext, thinking=enable_thinking, max_tokens=max_tokens)
    if debug:
        print(f"[DEBUG] Generated text: {answer}")

    audio = tts_handler.synthesise_audio(answer)
    if debug:
        print(f"[DEBUG] Generated audio: {audio}")
        if len(audio) > 0:
            print(f"[DEBUG] Number of generated samples: {len(audio)}, generated max value: {np.abs(audio).max()}")

    audio_handler.play_audio(audio)


if __name__ == "__main__":
    main()
