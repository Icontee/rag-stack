"""The language models that write answers. Both have the same generate() method."""

import os

import anthropic
import httpx

from app import config


class LLMError(Exception):
    """The language model could not produce an answer."""


class OllamaLLM:
    def __init__(self) -> None:
        self.name = config.OLLAMA_MODEL
        self.client = httpx.Client(base_url=config.OLLAMA_URL, timeout=config.LLM_TIMEOUT)

    def generate(self, system: str, prompt: str) -> str:
        try:
            response = self.client.post(
                "/api/chat",
                json={
                    "model": self.name,
                    "stream": False,
                    "think": False,  # skip hidden reasoning, which is slow on a CPU
                    "keep_alive": "30m",  # stay in memory between questions
                    "options": {
                        "temperature": 0,  # stick to the most likely wording
                        "num_ctx": config.OLLAMA_CONTEXT,
                        "num_predict": config.MAX_ANSWER_TOKENS,
                    },
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            response.raise_for_status()
            return response.json()["message"]["content"].strip()
        except httpx.HTTPStatusError as error:
            raise LLMError(f"Ollama: {error.response.text[:200]}") from error
        except httpx.HTTPError as error:
            raise LLMError(f"Ollama: {type(error).__name__}") from error


class ClaudeLLM:
    def __init__(self) -> None:
        self.name = config.CLAUDE_MODEL
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise ValueError("LLM_PROVIDER is claude, but ANTHROPIC_API_KEY is empty.")
        self.client = anthropic.Anthropic(timeout=config.LLM_TIMEOUT)

    def generate(self, system: str, prompt: str) -> str:
        try:
            message = self.client.messages.create(
                model=self.name,
                max_tokens=config.MAX_ANSWER_TOKENS,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.AnthropicError as error:
            raise LLMError(f"Claude: {type(error).__name__}") from error
        return "".join(b.text for b in message.content if b.type == "text").strip()


def make_llm() -> OllamaLLM | ClaudeLLM:
    providers = {"ollama": OllamaLLM, "claude": ClaudeLLM}
    if config.LLM_PROVIDER not in providers:
        raise ValueError(f"LLM_PROVIDER must be one of: {', '.join(providers)}")
    return providers[config.LLM_PROVIDER]()
