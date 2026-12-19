from __future__ import annotations

import os
from typing import overload

from dotenv import load_dotenv

load_dotenv()

KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "GOOGLE_API_KEY": ("GOOGLE_API_KEY", "google_key"),
    "CIVIC_API_KEY": ("CIVIC_API_KEY", "civ_key"),
    "FEC_API_KEY": ("FEC_API_KEY", "fec_key"),
    "CONGRESS_API_KEY": ("CONGRESS_API_KEY", "con_key"),
    "OPENSTATES_API_KEY": ("OPENSTATES_API_KEY", "states_key"),
    "GOVINFO_API_KEY": ("GOVINFO_API_KEY", "govinfo_key"),
    "GROQ_API_KEY": ("GROQ_API_KEY", "groq_key", "groq_api_key", "GROQ_KEY"),
    "TAVILY_API_KEY": ("TAVILY_API_KEY", "tavily_key", "tavily_api_key"),
    "HF_TOKEN": ("HF_TOKEN", "HUGGINGFACE_API_KEY", "hf_key", "hf_token"),
    "DIGITAL_DEMOCRACY_API_KEY": ("DIGITAL_DEMOCRACY_API_KEY", "digital_democracy_key", "dd_key"),
}

_REVERSE_ALIASES: dict[str, str] = {
    alias: canonical
    for canonical, aliases in KEY_ALIASES.items()
    for alias in aliases
    if alias != canonical
}


def sync_streamlit_secrets() -> None:
    """Sync Streamlit st.secrets (including short key aliases) into os.environ."""
    try:
        import streamlit as st

        for key, value in st.secrets.items():
            if not isinstance(value, (str, int, float, bool)):
                continue
            text = str(value).strip()
            if not text:
                continue
            if not os.getenv(key):
                os.environ[key] = text
            canonical = _REVERSE_ALIASES.get(key)
            if canonical and not os.getenv(canonical):
                os.environ[canonical] = text
    except Exception:
        pass


@overload
def get_secret(key: str, default: str) -> str: ...


@overload
def get_secret(key: str, default: None = None) -> str | None: ...


def get_secret(key: str, default: str | None = None) -> str | None:
    """Read a key or setting from st.secrets first, then .env / os.environ, supporting aliases."""
    candidates = KEY_ALIASES.get(key, (key,))
    try:
        import streamlit as st

        for name in candidates:
            if name in st.secrets:
                val = st.secrets[name]
                if isinstance(val, (str, int, float, bool)):
                    text = str(val).strip()
                    if text:
                        return text
    except Exception:
        pass

    for name in candidates:
        env_val = os.getenv(name)
        if env_val is not None and env_val.strip():
            return env_val.strip()
    return default
