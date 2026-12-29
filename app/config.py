"""Saved settings. The API key is stored only if the user ticks 'Remember key on this PC'."""
from __future__ import annotations

import json
import os

DEFAULTS = {"provider": "OpenAI", "base_url": "https://api.openai.com/v1", "model": "", "api_key": "",
            "remember_key": False, "share_samples": False, "use_ai": True, "theme": "light", "device": "auto"}


OLD_NAME = "DataPrepStudio"   # settings saved before the app was renamed are still read


def _path(name: str = "ManKas") -> str:
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, name, "settings.json")


def load() -> dict:
    cfg = dict(DEFAULTS)
    path = _path() if os.path.exists(_path()) else _path(OLD_NAME)
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    return cfg


def save(cfg: dict) -> None:
    out = dict(cfg)
    if not out.get("remember_key"):
        out["api_key"] = ""
    try:
        os.makedirs(os.path.dirname(_path()), exist_ok=True)
        with open(_path(), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    except OSError:
        pass
