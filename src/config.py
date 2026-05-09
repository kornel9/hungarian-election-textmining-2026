"""Model tier configuration.

Controls which HuggingFace models are used. Set via env var MODEL_TIER:
  - "cpu_small" (default): smaller, CPU-tractable models for overnight runs.
  - "gpu_large": full-fidelity models for GPU re-runs.

The pipeline is otherwise identical between tiers; only model IDs change.
This is the seam your friend modifies for the GPU re-run: set
MODEL_TIER=gpu_large in the environment, then `make all`.
"""
import os
from typing import Literal

ModelTier = Literal["cpu_small", "gpu_large"]

TIER: ModelTier = os.environ.get("MODEL_TIER", "cpu_small")

_CONFIG = {
    "cpu_small": {
        # Model A: multilingual XLM-R-base, 3-class, fast
        "sentiment_model_a": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
        # Model B: Hungarian-specific XLM-R-base, 5-class HTS5; complements A
        "sentiment_model_b": "NYTK/sentiment-hts5-xlm-roberta-hungarian",
        "embed_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "huspacy_model": "hu_core_news_md",
        "device": "cpu",
        "batch_size": 8,
        "max_length": 512,
    },
    "gpu_large": {
        "sentiment_model_a": "NYTK/sentiment-hts5-xlm-roberta-hungarian",
        "sentiment_model_b": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
        "embed_model": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "huspacy_model": "hu_core_news_lg",
        "device": "cuda",
        "batch_size": 32,
        "max_length": 512,
    },
}

CFG = _CONFIG[TIER]


def get_anthropic_key() -> str | None:
    """Resolve the Anthropic API key.

    Priority: env var → project-local `.anthropic_key` file. The file fallback
    exists because `setx` on Windows writes to the registry but does not
    refresh the current process environment without a shell restart.
    """
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key.strip()
    from pathlib import Path
    fp = Path(__file__).resolve().parent.parent / ".anthropic_key"
    if fp.exists():
        return fp.read_text(encoding="utf-8").strip() or None
    return None


def llm_backend() -> str:
    """Returns 'anthropic' if a key is resolvable, else 'none' (skip B3)."""
    return "anthropic" if get_anthropic_key() else "none"


def info() -> str:
    parts = [f"MODEL_TIER={TIER}"]
    parts.append(f"sentiment_a={CFG['sentiment_model_a']}")
    parts.append(f"sentiment_b={CFG['sentiment_model_b']}")
    parts.append(f"embed={CFG['embed_model']}")
    parts.append(f"device={CFG['device']}")
    parts.append(f"llm_backend={llm_backend()}")
    return " | ".join(parts)


if __name__ == "__main__":
    print(info())
