from __future__ import annotations

import os

import requests

if __package__:
    from .config import get_secret
else:
    from config import get_secret

BASE = "https://v3.openstates.org"


def _key() -> str:
    key = get_secret("OPENSTATES_API_KEY") or os.environ.get("OPENSTATES_API_KEY")
    if not key:
        raise RuntimeError("OPENSTATES_API_KEY is not set. Add it to .env or Streamlit secrets.")
    return key


def _get(path: str, params: list | dict | None = None) -> dict:
    # The key goes in a header, so it never appears in a URL or an error message.
    r = requests.get(
        f"{BASE}{path}",
        headers={"X-API-KEY": _key()},
        params=params or {},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def _error(e: Exception) -> dict:
    if isinstance(e, requests.HTTPError) and e.response is not None:
        return {"status": "error", "message": f"Open States returned HTTP {e.response.status_code}"}
    if isinstance(e, RuntimeError):
        return {"status": "error", "message": str(e)}
    return {"status": "error", "message": f"Open States request failed ({type(e).__name__})"}


def search_state_bills(state: str, query: str, limit: int = 5) -> dict:
    """Search state legislature bills by keyword.

    Args:
        state: Two-letter state abbreviation, e.g. "ca" or "tx".
        query: Search words, e.g. "data privacy".
        limit: How many results to return (max 20).
    """
    try:
        params = [
            ("jurisdiction", state.lower()),
            ("q", query),
            ("per_page", min(int(limit), 20)),
            ("sort", "updated_desc"),
        ]
        data = _get("/bills", params)
        return {
            "status": "success",
            "bills": [
                {
                    "identifier": b.get("identifier"),
                    "title": b.get("title"),
                    "session": b.get("session"),
                    "latest_action": b.get("latest_action_description"),
                    "latest_action_date": b.get("latest_action_date"),
                    "url": b.get("openstates_url"),
                }
                for b in data.get("results", [])
            ],
        }
    except Exception as e:
        return _error(e)


def get_state_bill(state: str, session: str, bill_id: str) -> dict:
    """Get details of one state bill: sponsors, summary, recent actions and text links.

    Args:
        state: Two-letter state abbreviation, e.g. "ca".
        session: The session identifier from a search result, e.g. "20252026".
        bill_id: The bill identifier from a search result, e.g. "AB 1".
    """
    try:
        params = [
            ("include", "sponsorships"),
            ("include", "abstracts"),
            ("include", "actions"),
            ("include", "versions"),
        ]
        b = _get(f"/bills/{state.lower()}/{session}/{bill_id}", params)
        return {
            "status": "success",
            "identifier": b.get("identifier"),
            "title": b.get("title"),
            "session": b.get("session"),
            "sponsors": [s.get("name") for s in b.get("sponsorships", [])],
            "summaries": [a.get("abstract") for a in b.get("abstracts", [])][:2],
            "recent_actions": [
                {"date": a.get("date"), "action": a.get("description")}
                for a in b.get("actions", [])[-5:]
            ],
            "text_links": [
                link.get("url")
                for v in b.get("versions", [])
                for link in v.get("links", [])
            ][:3],
            "url": b.get("openstates_url"),
        }
    except Exception as e:
        return _error(e)


def find_state_legislators(state: str, name: str = "") -> dict:
    """Find state legislators, optionally by name.

    Args:
        state: Two-letter state abbreviation, e.g. "ca".
        name: Optional full or partial name to search for.
    """
    try:
        params = [("jurisdiction", state.lower()), ("per_page", 10)]
        if name:
            params.append(("name", name))
        data = _get("/people", params)
        return {
            "status": "success",
            "legislators": [
                {
                    "name": p.get("name"),
                    "party": p.get("party"),
                    "title": (p.get("current_role") or {}).get("title"),
                    "district": (p.get("current_role") or {}).get("district"),
                    "url": p.get("openstates_url"),
                }
                for p in data.get("results", [])
            ],
        }
    except Exception as e:
        return _error(e)
