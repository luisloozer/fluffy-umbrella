from __future__ import annotations

import os
from functools import lru_cache

import requests

if __package__:
    from .config import get_secret
else:
    from config import get_secret

BASE = "https://api.open.fec.gov/v1"


def _key() -> str:
    key = get_secret("FEC_API_KEY") or os.environ.get("FEC_API_KEY")
    if not key:
        raise RuntimeError("FEC_API_KEY is not set. Add it to .env or Streamlit secrets.")
    return key


@lru_cache(maxsize=256)
def _get(path: str, params: tuple = ()) -> dict:
    query = dict(params)
    query["api_key"] = _key()
    r = requests.get(f"{BASE}{path}", params=query, timeout=30)
    r.raise_for_status()
    return r.json()


def _error(e: Exception) -> dict:
    # Never return str(e): request errors can include the URL, and the URL contains the key.
    if isinstance(e, requests.HTTPError) and e.response is not None:
        return {"status": "error", "message": f"FEC API returned HTTP {e.response.status_code}"}
    if isinstance(e, RuntimeError):
        return {"status": "error", "message": str(e)}
    return {"status": "error", "message": f"Request failed ({type(e).__name__})"}


def search_candidates(name: str) -> dict:
    """Search FEC records for federal candidates by name.

    Names can match several people, so check the results before picking one.

    Args:
        name: Full or partial candidate name, e.g. "Warren".
    """
    try:
        data = _get("/candidates/search/", (("q", name), ("per_page", 10)))
        return {
            "status": "success",
            "candidates": [
                {
                    "candidate_id": c.get("candidate_id"),
                    "name": c.get("name"),
                    "office": c.get("office_full"),
                    "party": c.get("party_full"),
                    "state": c.get("state"),
                }
                for c in data.get("results", [])
            ],
        }
    except Exception as e:
        return _error(e)


def get_candidate_finances(candidate_id: str) -> dict:
    """Get campaign finance totals for a candidate, one entry per election cycle.

    Args:
        candidate_id: The FEC candidate ID from search_candidates, e.g. "P80000722".
    """
    try:
        data = _get(f"/candidate/{candidate_id}/totals/", (("per_page", 4), ("sort", "-cycle")))
        return {
            "status": "success",
            "candidate_id": candidate_id,
            "cycles": [
                {
                    "cycle": t.get("cycle"),
                    "total_raised": t.get("receipts"),
                    "total_spent": t.get("disbursements"),
                    "cash_on_hand": t.get("cash_on_hand_end_period"),
                    "coverage_end_date": t.get("coverage_end_date"),
                }
                for t in data.get("results", [])
            ],
        }
    except Exception as e:
        return _error(e)
