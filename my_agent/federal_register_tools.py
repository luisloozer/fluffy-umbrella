from __future__ import annotations

import html
import re

import requests

BASE = "https://www.federalregister.gov/api/v1"


def search_federal_register(term: str, document_type: str = "", limit: int = 5) -> dict:
    """Search the Federal Register for rules, proposed rules, notices and presidential documents.

    Args:
        term: Search words, e.g. "student loans".
        document_type: Optional filter. One of RULE, PRORULE, NOTICE, PRESDOCU. Leave empty for all.
        limit: How many results to return (max 20).
    """
    try:
        params = [
            ("conditions[term]", term),
            ("per_page", min(int(limit), 20)),
            ("order", "newest"),
        ]
        for field in (
            "title",
            "type",
            "abstract",
            "document_number",
            "html_url",
            "publication_date",
            "agency_names",
        ):
            params.append(("fields[]", field))
        if document_type:
            params.append(("conditions[type][]", document_type.upper()))
        r = requests.get(f"{BASE}/documents.json", params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        return {
            "status": "success",
            "total_found": data.get("count"),
            "results": data.get("results", []),
        }
    except Exception as e:
        return {"status": "error", "message": f"Federal Register request failed ({type(e).__name__})"}


def get_federal_register_document(document_number: str, max_chars: int = 30000) -> dict:
    """Get the details and plain text of one Federal Register document.

    Args:
        document_number: The document number from a search result, e.g. "2024-01234".
        max_chars: Maximum characters of text to return (long documents get cut off).
    """
    try:
        r = requests.get(f"{BASE}/documents/{document_number}.json", timeout=30)
        r.raise_for_status()
        doc = r.json()
        text = ""
        raw_url = doc.get("raw_text_url")
        if raw_url:
            raw = requests.get(raw_url, timeout=30).text
            text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
            text = re.sub(r"\s+", " ", text).strip()
        return {
            "status": "success",
            "title": doc.get("title"),
            "type": doc.get("type"),
            "publication_date": doc.get("publication_date"),
            "agencies": [a.get("name") for a in doc.get("agencies", [])],
            "abstract": doc.get("abstract"),
            "url": doc.get("html_url"),
            "truncated": len(text) > max_chars,
            "text": text[:max_chars],
        }
    except Exception as e:
        return {"status": "error", "message": f"Federal Register request failed ({type(e).__name__})"}

