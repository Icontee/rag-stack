"""Settings, read from environment variables so Compose can change them."""

import os

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("COLLECTION", "k8s_docs")

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_CACHE = os.getenv("EMBED_CACHE", "/models")
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "32"))  # small batches use less memory

DOCS_REPO = os.getenv("DOCS_REPO", "https://github.com/kubernetes/website")
# A fixed commit, so everyone who runs this gets the same documents.
DOCS_REF = os.getenv("DOCS_REF", "8aa6b01d098d4d6d187215bce708985d06186845")

TOP_K = int(os.getenv("TOP_K", "4"))  # chunks given to the language model

# "ollama" runs locally for free. "claude" uses the paid Claude API.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "300"))  # seconds; CPU answers are slow
MAX_ANSWER_TOKENS = int(os.getenv("MAX_ANSWER_TOKENS", "400"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_CONTEXT = int(os.getenv("OLLAMA_CONTEXT", "4096"))

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
