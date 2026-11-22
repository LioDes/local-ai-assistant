import numpy as np
import mlx_whisper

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