"""LLM: generates answers with a local chat model via mlx-lm.

Keeps the conversation history, so each answer has the context of the
previous turns.
"""
from dataclasses import dataclass
import logging
from string import Template

from mlx_lm import load, generate

STOP_WORD = "close_conversation"

# System prompt template:
#     - $AI_NAME is replaced by LLMConfig.ai_name
#     - $STOP_WORD is replaced by STOP_WORD
SYSTEM_PROMPT = """You are $AI_NAME, a concise voice assistant. Answer in British English, with one or two sentences.

If the user asks you to stop, end the conversation or say goodbye, return only the word: $STOP_WORD
"""

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMConfig:
    """LLM settings.

    Attributes
    ----------
    model_path : str
        Hugging Face repo or local path of the mlx-lm model.
    max_tokens : int
        Maximum number of tokens generated per answer.
    ai_name : str
        Assistant name, substituted into the system prompt.
    thinking : bool
        Enables the model's reasoning mode, if supported (e.g. Qwen3). The
        reasoning is currently kept in the answer and the history; it should
        be stripped before both if this is enabled.
    verbose : bool
        If True, mlx-lm streams the generated text and prints speed and
        memory statistics.

    Raises
    ------
    ValueError
        If ``model_path`` or ``ai_name`` is empty, or ``max_tokens`` is not
        positive.
    """
    model_path: str
    max_tokens: int
    ai_name: str
    thinking: bool
    verbose: bool

    def __post_init__(self) -> None:
        if not self.model_path:
            raise ValueError("model_path must not be empty.")
        if not self.ai_name:
            raise ValueError("ai_name must not be empty.")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")


class LargeLanguageModel:
    """Chat model that answers user requests and keeps the conversation history.

    The model is loaded and warmed up with a one-token generation at
    construction, so the first real answer is not slowed down by start-up
    costs.

    Parameters
    ----------
    llm_config : LLMConfig
        Model path, generation settings and assistant name.

    Attributes
    ----------
    messages : list[dict[str, str]]
        Conversation history in chat format, starting with the system prompt.
    """
    def __init__(self, llm_config: LLMConfig) -> None:
        self.thinking = llm_config.thinking
        self.verbose = llm_config.verbose
        self.max_tokens = llm_config.max_tokens
        self.system_prompt = Template(SYSTEM_PROMPT).substitute(AI_NAME=llm_config.ai_name, STOP_WORD=STOP_WORD)
        self.model, self.tokenizer = load(llm_config.model_path)
        self.reset_conversation()

        _ = generate(self.model, self.tokenizer, prompt=self.tokenize_prompt(), max_tokens=1, verbose=self.verbose)

    def tokenize_prompt(self) -> list[int]:
        """Render the conversation history into the model's chat format.

        Returns
        -------
        list[int]
            Token ids of the prompt, ending with the assistant generation
            header.
        """
        return self.tokenizer.apply_chat_template(
            self.messages, add_generation_prompt=True,
            enable_thinking=self.thinking
            )

    def reset_conversation(self) -> None:
        """Clear the conversation history, keeping only the system prompt."""
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def generate_answer(self, request: str) -> str:
        """Answer a user request, using the conversation history as context.

        The request and the answer are both appended to the history.

        Parameters
        ----------
        request : str
            User request, typically the transcribed speech.

        Returns
        -------
        str
            Generated answer.
        """
        # TODO:
        # - Check if the user text should be added after generation to avoid user messages stored with no answers
        # - The conversation grows without limit, adding a limit might be interesting at some point
        self.messages.append({"role": "user", "content": request})

        logger.debug("Generating answer, history: %d messages", len(self.messages))
        text = generate(self.model, self.tokenizer, prompt=self.tokenize_prompt(), max_tokens=self.max_tokens, verbose=self.verbose)
        # repr shows the raw answer, including symbols and stop word, before any cleanup
        logger.debug("Raw answer: %r", text)
        self.messages.append({"role": "assistant", "content": text})

        return text

    def is_stop_request(self, answer: str) -> bool:
        """Return True if the answer signals that the user asked to end the conversation."""
        return STOP_WORD in answer.strip().lower()
