from __future__ import annotations

import html
import os
import re
from functools import lru_cache

import requests

if __package__:
    from .config import get_secret
else:
    from config import get_secret

BASE = "https://api.congress.gov/v3"


def _key() -> str:
    key = get_secret("CONGRESS_API_KEY") or os.environ.get("CONGRESS_API_KEY")
    if not key:
        raise RuntimeError("CONGRESS_API_KEY is not set. Add it to .env or Streamlit secrets.")
    return key


@lru_cache(maxsize=256)  # bill data rarely changes, so repeat lookups are free
def _get_json(path: str) -> dict:
    r = requests.get(
        f"{BASE}{path}",
        headers={"X-Api-Key": _key()},
        params={"format": "json"},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def get_bill_info(congress: int, bill_type: str, number: int) -> dict:
    """Look up basic facts about a US federal bill.

    Args:
        congress: Congress number, e.g. 119.
        bill_type: One of hr, s, hjres, sjres, hconres, sconres, hres, sres.
        number: The bill number, e.g. 1.
    """
    try:
        bill = _get_json(f"/bill/{congress}/{bill_type.lower()}/{number}")["bill"]
        return {
            "status": "success",
            "title": bill.get("title"),
            "introduced": bill.get("introducedDate"),
            "chamber": bill.get("originChamber"),
            "sponsors": [s.get("fullName") for s in bill.get("sponsors", [])],
            "latest_action": bill.get("latestAction"),
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def get_bill_text(congress: int, bill_type: str, number: int, max_chars: int = 30000) -> dict:
    """Fetch the most recent official text of a US federal bill as plain text.

    Args:
        congress: Congress number, e.g. 119.
        bill_type: One of hr, s, hjres, sjres, hconres, sconres, hres, sres.
        number: The bill number.
        max_chars: Maximum characters to return (long bills get cut off).
    """
    try:
        versions = _get_json(f"/bill/{congress}/{bill_type.lower()}/{number}/text")["textVersions"]
        if not versions:
            return {"status": "error", "message": "No text published for this bill yet."}
        versions.sort(key=lambda v: v.get("date") or "", reverse=True)
        latest = versions[0]
        url = next(
            (f["url"] for f in latest.get("formats", []) if f.get("type") == "Formatted Text"),
            None,
        )
        if not url:
            return {"status": "error", "message": "No plain-text format available."}
        raw = requests.get(url, timeout=30).text
        text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
        text = re.sub(r"\s+", " ", text).strip()
        return {
            "status": "success",
            "version": latest.get("type"),
            "truncated": len(text) > max_chars,
            "text": text[:max_chars],
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}
