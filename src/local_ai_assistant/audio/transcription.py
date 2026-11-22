import numpy as np
import mlx_whisper

def init_stt(model_path: str) -> None:
    mlx_whisper.transcribe(np.zeros(16000, dtype=np.float32), path_or_hf_repo=model_path, verbose=None)


def transcribe(myrecording: np.ndarray, model_path: str, language: str | None = 'en') -> tuple[str, str]:
    # TODO: Check language before transcription if is of bad quality
    print("[INFO] Transcription started")

    myrecording = myrecording[:,0]

    transcription = mlx_whisper.transcribe(myrecording, path_or_hf_repo=model_path, verbose=None, language=language)

    print(f"[INFO] Transcription finished, detected/set language: {transcription['language']}")

    return transcription['text'], transcription['language']
