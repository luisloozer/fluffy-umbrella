from __future__ import annotations

import os
from typing import overload

from dotenv import load_dotenv

load_dotenv()


def sync_streamlit_secrets() -> None:
    """Sync Streamlit st.secrets into os.environ for SDKs that inspect env vars directly."""
    try:
        import streamlit as st

        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)) and str(value).strip() and not os.getenv(key):
                os.environ[key] = str(value).strip()
    except Exception:
        pass


@overload
def get_secret(key: str, default: str) -> str: ...


@overload
def get_secret(key: str, default: None = None) -> str | None: ...


def get_secret(key: str, default: str | None = None) -> str | None:
    """Read an API key or setting from Streamlit st.secrets first, then .env / os.environ."""
    try:
        import streamlit as st

        if key in st.secrets:
            val = st.secrets[key]
            if isinstance(val, (str, int, float, bool)):
                text = str(val).strip()
                if text:
                    return text
    except Exception:
        pass

    env_val = os.getenv(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return default
