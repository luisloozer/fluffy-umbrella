from __future__ import annotations

import os
import re
from functools import lru_cache

import requests

if __package__:
    from .config import get_secret
else:
    from config import get_secret

MYMEMORY_URL = "https://api.mymemory.translated.net/get"

# Common languages supported by both GoogleTranslator (via deep-translator) and MyMemory.
SUPPORTED_LANGUAGES = [
    {"code": "es", "name": "Spanish"},
    {"code": "fr", "name": "French"},
    {"code": "zh-CN", "name": "Chinese (Simplified)"},
    {"code": "ar", "name": "Arabic"},
    {"code": "de", "name": "German"},
    {"code": "pt", "name": "Portuguese"},
    {"code": "vi", "name": "Vietnamese"},
    {"code": "ko", "name": "Korean"},
    {"code": "tl", "name": "Tagalog"},
    {"code": "ru", "name": "Russian"},
    {"code": "hi", "name": "Hindi"},
]


def _chunk_text(text: str, max_chars: int) -> list[str]:
    """Split text along paragraph/sentence boundaries so each chunk fits API limits."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    chunks: list[str] = []
    current = ""
    for part in re.split(r"(\n+|(?<=[.!?])\s+)", text):
        if len(current) + len(part) <= max_chars:
            current += part
            continue
        if current.strip():
            chunks.append(current.strip())
            current = ""
        if len(part) <= max_chars:
            current = part
        else:
            # Hard-split oversized segment without punctuation on word boundaries.
            words = part.split(" ")
            buf = ""
            for w in words:
                candidate = f"{buf} {w}".strip() if buf else w
                if len(candidate) <= max_chars:
                    buf = candidate
                else:
                    if buf:
                        chunks.append(buf)
                    buf = w[:max_chars]
            current = buf
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _translate_via_deep_translator(text: str, source: str, target: str) -> str:
    from deep_translator import GoogleTranslator

    translator = GoogleTranslator(source=source, target=target)
    parts = [translator.translate(chunk) for chunk in _chunk_text(text, 4000)]
    return "\n".join(p for p in parts if p)


def _translate_via_mymemory(text: str, source: str, target: str) -> str:
    email = get_secret("MYMEMORY_EMAIL") or os.environ.get("MYMEMORY_EMAIL")
    out: list[str] = []
    # MyMemory free GET requests are capped at ~500 bytes per lookup.
    for chunk in _chunk_text(text, 400):
        params = {"q": chunk, "langpair": f"{source}|{target}"}
        if email:
            params["de"] = email
        r = requests.get(MYMEMORY_URL, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        if data.get("responseStatus") not in (200, "200"):
            raise RuntimeError(data.get("responseDetails") or "MyMemory translation error")
        out.append((data.get("responseData") or {}).get("translatedText", ""))
    return " ".join(p for p in out if p).strip()


@lru_cache(maxsize=256)
def _translate_cached(text: str, source: str, target: str) -> tuple[str, str]:
    try:
        return _translate_via_deep_translator(text, source, target), "Google Translate (free via deep-translator)"
    except Exception:
        translated = _translate_via_mymemory(text, source, target)
        return translated, "MyMemory (free public API)"


def translate_text(text: str, target_language: str, source_language: str = "en") -> dict:
    """Free machine translation without API keys or local Docker servers.

    Uses `deep-translator` (GoogleTranslator) when installed and falls back to
    the free MyMemory REST API.

    Args:
        text: The text to translate.
        target_language: Two-letter or BCP-47 language code, e.g. "es" or "fr".
        source_language: Two-letter code of the original language (default "en").
    """
    try:
        src = source_language.strip().lower()
        tgt = target_language.strip()
        # Normalize zh -> zh-CN for deep-translator compatibility while keeping others lowercase.
        if tgt.lower() == "zh":
            tgt = "zh-CN"
        else:
            tgt = tgt.lower()
        translated, engine = _translate_cached(text, src, tgt)
        return {
            "status": "success",
            "translation": translated,
            "engine": f"{engine} (automatic, may contain errors)",
        }
    except Exception as e:
        return {"status": "error", "message": f"Translation request failed ({type(e).__name__}: {e})"}


def list_translation_languages() -> dict:
    """List common languages supported by the free translator."""
    return {
        "status": "success",
        "languages": SUPPORTED_LANGUAGES,
    }
