"""Local model configuration shared by the CLI and the evaluation script."""

import os

from langchain_ollama import ChatOllama

# Ollama may load models with a 4096-token window. The Deep Agents prompt and tool
# schemas alone use about 4070 tokens, so the default silently drops instructions.
DEFAULT_NUM_CTX = 16384


def build_model() -> ChatOllama:
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", str(DEFAULT_NUM_CTX))),
        temperature=0,
    )
