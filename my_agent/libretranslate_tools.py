from __future__ import annotations

import os
from functools import lru_cache

import requests

if __package__:
    from .config import get_secret
else:
    from config import get_secret


def _base_url() -> str:
    url = get_secret("LIBRETRANSLATE_URL") or os.environ.get("LIBRETRANSLATE_URL", "http://localhost:5000")
    return url.rstrip("/")


def _error(e: Exception) -> dict:
    if isinstance(e, requests.ConnectionError):
        return {
            "status": "error",
            "message": (
                "The translation server isn't running. Start it with "
                "'docker start libretranslate' and try again in a minute."
            ),
        }
    if isinstance(e, requests.HTTPError) and e.response is not None:
        return {"status": "error", "message": f"Translation server returned HTTP {e.response.status_code}"}
    return {"status": "error", "message": f"Translation request failed ({type(e).__name__})"}


@lru_cache(maxsize=256)
def _translate(text: str, source: str, target: str) -> str:
    payload = {"q": text, "source": source, "target": target, "format": "text"}
    key = get_secret("LIBRETRANSLATE_API_KEY") or os.environ.get("LIBRETRANSLATE_API_KEY")
    if key:  # only needed if your server was started with API keys on
        payload["api_key"] = key
    r = requests.post(f"{_base_url()}/translate", json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["translatedText"]


def translate_text(text: str, target_language: str, source_language: str = "en") -> dict:
    """Machine-translate text with the local LibreTranslate server.

    Args:
        text: The text to translate. Keep each call under a few paragraphs.
        target_language: Two-letter code of the target language, e.g. "es".
        source_language: Two-letter code of the original language (default "en").
    """
    try:
        translated = _translate(text, source_language.lower(), target_language.lower())
        return {
            "status": "success",
            "translation": translated,
            "engine": "LibreTranslate (automatic, may contain errors)",
        }
    except Exception as e:
        return _error(e)


def list_translation_languages() -> dict:
    """List the languages the local translation server can translate between."""
    try:
        r = requests.get(f"{_base_url()}/languages", timeout=30)
        r.raise_for_status()
        return {
            "status": "success",
            "languages": [
                {"code": x.get("code"), "name": x.get("name")} for x in r.json()
            ],
        }
    except Exception as e:
        return _error(e)
