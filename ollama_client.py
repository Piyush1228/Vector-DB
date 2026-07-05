"""
Ollama client and text cleaning utilities.

Contains:
- OllamaClient: thin wrapper around the local Ollama HTTP API for
  generating embeddings and text completions.
- clean_text(): normalizes unicode punctuation/whitespace before a
  string is embedded or sent to the LLM.
"""

import unicodedata

import requests


# ─────────────────────────────────────────────────────────────────
# OLLAMA CLIENT
# ─────────────────────────────────────────────────────────────────
class OllamaClient:
    """Thin wrapper around the local Ollama HTTP API."""

    def __init__(self):
        self.base_url = "http://localhost:11434"
        self.embed_model = "nomic-embed-text"
        self.gen_model = "llama3.2"

    def embed(self, text: str) -> list[float]:
        """Return the embedding vector for a piece of text."""
        response = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.embed_model, "prompt": text},
            timeout=30
        )
        response.raise_for_status()
        return response.json()["embedding"]

    def generate(self, prompt: str) -> str:
        """Generate a text completion for the given prompt."""
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.gen_model, "prompt": prompt, "stream": False},
            timeout=120
        )
        if not response.ok:
            print(f"[Ollama ERROR] Status: {response.status_code}")
            print(f"[Ollama ERROR] Body: {response.text}")
        response.raise_for_status()
        return response.json()["response"]

    def is_online(self) -> bool:
        """Check whether the Ollama server is reachable."""
        try:
            requests.get(self.base_url, timeout=2)
            return True
        except Exception:
            return False


# ─────────────────────────────────────────────────────────────────
# TEXT CLEANER
# ─────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Normalize unicode punctuation/whitespace to plain ASCII text."""
    text = unicodedata.normalize("NFKD", text)
    replacements = {
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = " ".join(text.split())
    return text