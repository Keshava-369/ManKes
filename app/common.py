"""Small things both the window process and the worker need.

Nothing heavy is imported here: the window process starts in a fraction of a second because it never
loads pandas or scikit-learn itself.
"""
from __future__ import annotations

import importlib.util
import math
import re

KEY_ENV = "MANKAS_WORKER_KEY"
MAX_BYTES = 1_073_741_824          # 1 GB: largest table file
MAX_UNPACKED = 8 * 1024**3         # largest unpacked media zip

# Shown in the app and in the quality report, so users know what the results do and do not mean.
LIMITS = {
    "data": "It reads tables, images, audio and video. PDF, 3-D and other special formats are not read.",
    "score": "The score shows which checks passed. Read the audit points and check flagged rows: no program can prove data is perfect.",
    "split": "Fill values, limits and encoders are learned from the training rows only. Score your model on the test rows.",
}

PROVIDERS = {
    # name: (wire, base_url, needs_key)
    "OpenAI-compatible (custom URL)": ("openai", "", True),
    "OpenAI": ("openai", "https://api.openai.com/v1", True),
    "Anthropic": ("anthropic", "https://api.anthropic.com", True),
    "Google Gemini (OpenAI-compatible)": ("openai", "https://generativelanguage.googleapis.com/v1beta/openai", True),
    "OpenRouter": ("openai", "https://openrouter.ai/api/v1", True),
    "Groq": ("openai", "https://api.groq.com/openai/v1", True),
    "DeepSeek": ("openai", "https://api.deepseek.com/v1", True),
    "Mistral": ("openai", "https://api.mistral.ai/v1", True),
    "Together AI": ("openai", "https://api.together.xyz/v1", True),
    "Ollama (local)": ("openai", "http://localhost:11434/v1", False),
    "LM Studio (local)": ("openai", "http://localhost:1234/v1", False),
}


def available_formats() -> list[str]:
    out = ["csv", "tsv", "xlsx", "json"]
    if importlib.util.find_spec("pyarrow"):
        out.append("parquet")
    return out


def safe_relpath(rel: str) -> str:
    """A relative path that cannot leave its folder."""
    parts = [re.sub(r'[<>:"|?*\x00-\x1f]', "_", p).strip(". ") for p in rel.replace("\\", "/").split("/")]
    return "/".join(p[:100] for p in parts if p) or "file"


def jsonable(v):
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if type(v).__module__ == "numpy" and hasattr(v, "item"):      # a numpy number, without importing numpy
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    return str(v)


def make_planner(cfg: dict):
    from .ai.client import AIClient
    from .ai.planner_ai import AIPlanner
    wire, _, needs_key = PROVIDERS.get(cfg.get("provider"), ("openai", "", True))
    if not (cfg.get("use_ai") and cfg.get("model") and cfg.get("base_url")) or (needs_key and not cfg.get("api_key")):
        return None
    return AIPlanner(AIClient(cfg["base_url"], cfg["api_key"], cfg["model"], wire), bool(cfg.get("share_samples")))
