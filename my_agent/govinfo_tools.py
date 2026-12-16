from __future__ import annotations

import html
import os
import re
from datetime import datetime, timedelta, timezone

import requests

if __package__:
    from .config import get_secret
else:
    from config import get_secret

BASE = "https://api.govinfo.gov"


def _key() -> str:
    key = get_secret("GOVINFO_API_KEY") or os.environ.get("GOVINFO_API_KEY")
    if not key:
        raise RuntimeError("GOVINFO_API_KEY is not set. Add it to .env or Streamlit secrets.")
    return key


def _get(path: str, params: dict | None = None) -> requests.Response:
    # The key goes in a header, so it never appears in a URL or an error message.
    r = requests.get(
        f"{BASE}{path}",
        headers={"X-Api-Key": _key()},
        params=params or {},
        timeout=30,
    )
    r.raise_for_status()
    return r


def _error(e: Exception) -> dict:
    if isinstance(e, requests.HTTPError) and e.response is not None:
        return {"status": "error", "message": f"GovInfo returned HTTP {e.response.status_code}"}
    if isinstance(e, RuntimeError):
        return {"status": "error", "message": str(e)}
    return {"status": "error", "message": f"GovInfo request failed ({type(e).__name__})"}


def list_recent_govinfo_packages(collection: str, days: int = 7, limit: int = 10) -> dict:
    """List official documents recently added or updated in a GovInfo collection.

    Args:
        collection: Collection code, e.g. BILLS (congressional bills), CREC (Congressional Record),
            FR (Federal Register), PLAW (public laws), CFR (Code of Federal Regulations).
        days: How many days back to look (default 7).
        limit: Maximum number of packages to return (max 50).
    """
    try:
        start = (datetime.now(timezone.utc) - timedelta(days=int(days))).strftime("%Y-%m-%dT00:00:00Z")
        data = _get(
            f"/collections/{collection.upper()}/{start}",
            {"pageSize": min(int(limit), 50), "offsetMark": "*"},
        ).json()
        return {
            "status": "success",
            "collection": collection.upper(),
            "count": data.get("count"),
            "packages": [
                {"package_id": p.get("packageId"), "last_modified": p.get("lastModified")}
                for p in data.get("packages", [])
            ],
        }
    except Exception as e:
        return _error(e)


def get_govinfo_package_summary(package_id: str) -> dict:
    """Get the official details of one GovInfo document (title, date, collection, links).

    Args:
        package_id: A GovInfo package ID, e.g. "FR-2018-08-03" or "CREC-2018-10-10".
    """
    try:
        d = _get(f"/packages/{package_id}/summary").json()
        return {
            "status": "success",
            "title": d.get("title"),
            "collection": d.get("collectionName"),
            "date_issued": d.get("dateIssued"),
            "congress": d.get("congress"),
            "details_page": d.get("detailsLink"),
            "pdf": (d.get("download") or {}).get("pdfLink"),
        }
    except Exception as e:
        return _error(e)


def get_govinfo_package_text(package_id: str, max_chars: int = 30000) -> dict:
    """Fetch the plain text of a GovInfo document, when an HTML or text version exists.

    Args:
        package_id: A GovInfo package ID.
        max_chars: Maximum characters to return (long documents get cut off).
    """
    try:
        raw = _get(f"/packages/{package_id}/htm").text
        text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
        text = re.sub(r"\s+", " ", text).strip()
        return {
            "status": "success",
            "package_id": package_id,
            "truncated": len(text) > max_chars,
            "text": text[:max_chars],
        }
    except Exception as e:
        return _error(e)
