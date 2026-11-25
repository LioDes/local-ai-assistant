import numpy as np

from local_ai_assistant.audio.sound import AudioConfig, AudioHandler
from local_ai_assistant.audio.synthesis import TTSConfig, TextToSpeech
from local_ai_assistant.audio.transcription import STTConfig, SpeechToText
from local_ai_assistant.llm import LLMConfig, LargeLanguageModel

def init_program(audio_config: AudioConfig, tts_config: TTSConfig, llm_config: LLMConfig, stt_config: STTConfig) -> dict:
    print("[INFO] Initialising the program...")
    audio_handler = AudioHandler(audio_config)
    print("[INFO] Audio recorder set up.")
    stt_handler = SpeechToText(stt_config)
    print("[INFO] Speech-To-Text set up.")
    llm_handler = LargeLanguageModel(llm_config)
    print("[INFO] LLM set up.")
    tts_handler = TextToSpeech(tts_config)
    print("[INFO] Text-To-Speech set up.")
    
    objects = {
        "audio_handler": audio_handler,
        "tts_handler": tts_handler,
        "llm_handler": llm_handler,
        "stt_handler": stt_handler,
        # Add other needed models here
    }
    return objects


def main() -> None:
    enable_thinking = False
    max_tokens = 1024
    debug = True
    stt_verbose = None    # mlx-whisper: None = silent, False = progress bar, True = also prints text
    llm_verbose = False   # mlx-lm: True = streams text and prints speed/memory stats
    ai_name = 'Hubert'

    # Other stt path: "mlx-community/whisper-tiny-mlx"
    stt_config = STTConfig(model_path="mlx-community/whisper-large-v3-turbo", language='en', verbose=stt_verbose)
    llm_config = LLMConfig(model_path="mlx-community/Qwen3-4B-4bit", max_tokens=max_tokens, thinking=enable_thinking, verbose=llm_verbose, ai_name=ai_name)
    tts_config = TTSConfig(tts_path="mlx-community/Kokoro-82M-bf16", language_code="b", voice="bm_daniel")
    fs_rec = stt_config.fs
    fs_play = 24000
    audio_config = AudioConfig(fs_rec=fs_rec, fs_play=fs_play, channels=1, max_rec_duration=60)

    objects = init_program(audio_config=audio_config, tts_config=tts_config, llm_config=llm_config, stt_config=stt_config)
    
    audio_handler = objects["audio_handler"]
    tts_handler = objects["tts_handler"]
    llm_handler = objects["llm_handler"]
    stt_handler = objects["stt_handler"]

    myrecording = audio_handler.record_audio()
    # TODO (loop): if the recording is empty, skip the rest of the turn (continue).

    if debug:
        print(f"[DEBUG] Recorded audio: {myrecording}, max value: {abs(myrecording).max()}, non zero duration: {np.flatnonzero(myrecording)[-1] / audio_handler.fs_rec:.2f}s.")

    mytext, _ = stt_handler.transcribe(myrecording)
    if debug:
        print(f"[DEBUG] Received text: {mytext}")

    answer = llm_handler.generate_answer(mytext)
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
