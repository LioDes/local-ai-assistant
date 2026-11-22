from mlx_lm import load, generate
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx.nn import Module

def setup_llm(model_path: str) -> tuple[Module, TokenizerWrapper]:
    return load(model_path)


def llm_inference(models: tuple[Module, TokenizerWrapper], request: str, thinking: bool = False, max_tokens: int = 512) -> str:
    print("[INFO] Model inference started...")
    (model, tokenizer) = models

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