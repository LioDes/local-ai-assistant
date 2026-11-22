import numpy as np
from mlx.nn import Module
from mlx_audio.tts.utils import load_model

def setup_tts(model_path: str) -> Module:
    return load_model(model_path)


def sythesise_audio(model: Module, text: str) -> tuple[list[np.ndarray], int]:
    audio = []
    fs = 24000

    for result in model.generate(text, lang_code="b", voice="bm_daniel"):
        audio.append(np.array(result.audio))
    
    return audio, fs