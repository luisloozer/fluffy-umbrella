from __future__ import annotations

import asyncio
import datetime
import ipaddress
import re
import socket
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from cache import CacheStore
from config import get_secret

RECORDS_TTL_SECONDS = 6 * 3600
CONGRESS_STATE_TTL_SECONDS = 24 * 3600
BALLOT_TTL_SECONDS = 15 * 60
MAX_SPEECH_HTML_BYTES = 2 * 1024 * 1024
MAX_SPEECH_TEXT_CHARS = 180_000

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _name_tokens(name: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(name.casefold()) if len(t) > 1}


def _name_matches(query_name: str, candidate_name: str) -> bool:
    q_tokens = _name_tokens(query_name)
    c_tokens = _name_tokens(candidate_name)
    if not q_tokens or not c_tokens:
        return False
    # Match if all query tokens appear or at least surname + one token overlap.
    if q_tokens.issubset(c_tokens):
        return True
    last = _TOKEN_RE.findall(query_name.casefold())[-1]
    return last in c_tokens and len(q_tokens & c_tokens) >= max(1, len(q_tokens) - 1)


async def _get_json(
    client: httpx.AsyncClient,
    source: str,
    url: str,
    params: dict[str, Any],
    api_key: str | None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    if not api_key:
        return {"source": source, "status": "not configured", "url": url, "matches": []}
    try:
        resp = await client.get(url, params=params, headers=headers)
        resp.raise_for_status()
        return {"source": source, "status": "retrieved", "url": url, "raw": resp.json()}
    except (httpx.HTTPError, ValueError):
        return {"source": source, "status": "retrieval failed", "url": url, "matches": []}


def _compact_fec(raw: dict[str, Any]) -> list[dict[str, Any]]:
    results = []
    for item in raw.get("results", [])[:8]:
        cid = item.get("candidate_id")
        results.append(
            {
                "candidate_id": cid,
                "name": item.get("name"),
                "party": item.get("party_full") or item.get("party"),
                "office": item.get("office_full") or item.get("office"),
                "state": item.get("state"),
                "district": item.get("district"),
                "election_years": item.get("election_years", [])[-5:],
                "incumbent_challenge": item.get("incumbent_challenge_full"),
                "has_raised_funds": item.get("has_raised_funds"),
                "url": f"https://www.fec.gov/data/candidate/{cid}/" if cid else None,
            }
        )
    return results


def _compact_congress(raw: dict[str, Any], query_name: str) -> list[dict[str, Any]]:
    members = raw.get("members", [])
    matches = []
    for m in members:
        member_name = m.get("name") or ""
        if not _name_matches(query_name, member_name):
            continue
        bioguide = m.get("bioguideId")
        terms = (m.get("terms") or {}).get("item") or []
        recent_terms = [
            {
                "chamber": t.get("chamber"),
                "startYear": t.get("startYear"),
                "endYear": t.get("endYear"),
            }
            for t in terms[-3:]
        ]
        matches.append(
            {
                "bioguide_id": bioguide,
                "name": member_name,
                "party": m.get("partyName"),
                "state": m.get("state"),
                "district": m.get("district"),
                "recent_terms": recent_terms,
                "url": f"https://www.congress.gov/member/{bioguide}" if bioguide else None,
            }
        )
        if len(matches) >= 6:
            break
    return matches


def _compact_openstates(raw: dict[str, Any]) -> list[dict[str, Any]]:
    matches = []
    for person in raw.get("results", [])[:6]:
        role = person.get("current_role") or {}
        matches.append(
            {
                "id": person.get("id"),
                "name": person.get("name"),
                "party": person.get("party"),
                "current_role": {
                    "title": role.get("title"),
                    "org_classification": role.get("org_classification"),
                    "district": role.get("district"),
                }
                if role
                else None,
                "url": person.get("openstates_url"),
            }
        )
    return matches


async def fetch_official_records(
    client: httpx.AsyncClient,
    cache: CacheStore,
    name: str,
    state: str | None = None,
    cycle: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch, cache, filter, and compact official candidate/legislator records."""
    fec_key = get_secret("FEC_API_KEY")
    congress_key = get_secret("CONGRESS_API_KEY")
    openstates_key = get_secret("OPENSTATES_API_KEY")

    async def get_fec() -> dict[str, Any]:
        params: dict[str, Any] = {"q": name, "api_key": fec_key, "per_page": 10}
        if state:
            params["state"] = state
        if cycle:
            params["cycle"] = cycle
        cache_key = f"{name.casefold().strip()}|{state or ''}|{cycle or ''}"

        async def _load() -> dict[str, Any]:
            res = await _get_json(
                client,
                "FEC",
                "https://api.open.fec.gov/v1/candidates/search/",
                params,
                fec_key,
            )
            if "raw" in res:
                res["matches"] = _compact_fec(res.pop("raw"))
            return res

        val, _ = await cache.get_or_compute(
            "records:fec",
            cache_key,
            RECORDS_TTL_SECONDS,
            _load,
            should_cache=lambda v: v.get("status") == "retrieved",
        )
        return val

    async def get_congress() -> dict[str, Any]:
        if not state:
            return {
                "source": "Congress.gov",
                "status": "skipped (state required)",
                "url": "https://api.congress.gov/v3/member",
                "matches": [],
            }
        url = f"https://api.congress.gov/v3/member/{state}"

        async def _load_state() -> dict[str, Any]:
            return await _get_json(
                client,
                "Congress.gov",
                url,
                {"api_key": congress_key, "format": "json", "limit": 250},
                congress_key,
            )

        # Cache full state roster once per day, then filter by candidate name in Python.
        roster, _ = await cache.get_or_compute(
            "records:congress_state",
            state,
            CONGRESS_STATE_TTL_SECONDS,
            _load_state,
            should_cache=lambda v: v.get("status") == "retrieved",
        )
        out = {
            "source": roster["source"],
            "status": roster["status"],
            "url": roster["url"],
            "matches": [],
        }
        if "raw" in roster:
            out["matches"] = _compact_congress(roster["raw"], name)
        return out

    async def get_openstates() -> dict[str, Any]:
        if not state:
            return {
                "source": "Open States",
                "status": "skipped (state required)",
                "url": "https://v3.openstates.org/people",
                "matches": [],
            }
        cache_key = f"{name.casefold().strip()}|{state.lower()}"

        async def _load() -> dict[str, Any]:
            res = await _get_json(
                client,
                "Open States",
                "https://v3.openstates.org/people",
                {"name": name, "jurisdiction": state.lower()},
                openstates_key,
                headers={"X-API-KEY": openstates_key} if openstates_key else None,
            )
            if "raw" in res:
                res["matches"] = _compact_openstates(res.pop("raw"))
            return res

        val, _ = await cache.get_or_compute(
            "records:openstates",
            cache_key,
            RECORDS_TTL_SECONDS,
            _load,
            should_cache=lambda v: v.get("status") == "retrieved",
        )
        return val

    return list(await asyncio.gather(get_fec(), get_congress(), get_openstates()))


def _infer_cycle(election_day: str | None) -> int:
    if election_day and len(election_day) >= 4 and election_day[:4].isdigit():
        return int(election_day[:4])
    return datetime.date.today().year


def _parse_ballot_response(data: dict[str, Any]) -> dict[str, Any]:
    election = data.get("election") or {}
    normalized_input = data.get("normalizedInput") or {}
    state = (normalized_input.get("state") or "").upper()
    cycle = _infer_cycle(election.get("electionDay"))

    candidate_contests: list[dict[str, Any]] = []
    referendums: list[dict[str, Any]] = []

    for contest in data.get("contests", []):
        ctype = (contest.get("type") or "").casefold()
        if ctype == "referendum" or contest.get("referendumTitle"):
            referendums.append(
                {
                    "title": contest.get("referendumTitle") or contest.get("ballotTitle"),
                    "subtitle": contest.get("referendumSubtitle"),
                    "text": contest.get("referendumText"),
                    "pro_statement": contest.get("referendumProStatement"),
                    "con_statement": contest.get("referendumConStatement"),
                    "url": contest.get("referendumUrl"),
                    "district": (contest.get("district") or {}).get("name"),
                }
            )
            continue

        office = contest.get("office") or contest.get("ballotTitle") or "Unknown Office"
        parsed_candidates = []
        for cand in contest.get("candidates", []):
            cname = cand.get("name")
            if not cname:
                continue
            research_query = (
                {
                    "name": cname,
                    "state": state,
                    "cycle": cycle,
                    "office": office,
                }
                if len(state) == 2
                else {"name": cname, "cycle": cycle, "office": office}
            )
            parsed_candidates.append(
                {
                    "name": cname,
                    "party": cand.get("party"),
                    "candidate_url": cand.get("candidateUrl"),
                    "email": cand.get("email"),
                    "phone": cand.get("phone"),
                    "channels": cand.get("channels", []),
                    "research_query": research_query,
                }
            )

        candidate_contests.append(
            {
                "office": office,
                "level": contest.get("level", []),
                "roles": contest.get("roles", []),
                "district": (contest.get("district") or {}).get("name"),
                "number_elected": contest.get("numberElected"),
                "candidates": parsed_candidates,
            }
        )

    return {
        "election": election,
        "state": state or None,
        "candidate_contests": candidate_contests,
        "referendums": referendums,
        "contests": data.get("contests", []),
        "other_elections": data.get("otherElections", []),
    }


async def fetch_ballot(
    client: httpx.AsyncClient,
    cache: CacheStore,
    address: str,
    election_id: str | None = None,
) -> dict[str, Any]:
    """Lookup ballot contests for an address without persisting the raw address to disk."""
    key = get_secret("CIVIC_API_KEY")
    base_result: dict[str, Any] = {
        "election": {},
        "state": None,
        "candidate_contests": [],
        "referendums": [],
        "contests": [],
        "other_elections": [],
        "official_url": "https://www.usa.gov/state-election-office",
        "notice": "Ballot coverage unavailable. Check your official election office.",
    }
    if not key:
        return base_result

    norm_addr = " ".join(address.split()).casefold()
    cache_key = f"{norm_addr}|{election_id or ''}"

    async def _load() -> dict[str, Any]:
        params: dict[str, Any] = {"key": key, "address": address}
        if election_id:
            params["electionId"] = election_id
        try:
            resp = await client.get(
                "https://www.googleapis.com/civicinfo/v2/voterinfo", params=params
            )
            resp.raise_for_status()
            parsed = _parse_ballot_response(resp.json())
            return {
                **base_result,
                **parsed,
                "notice": (
                    "Provider ballot information may be incomplete; confirm with your official "
                    "election office. This does not verify voter registration or eligibility."
                ),
            }
        except (httpx.HTTPError, ValueError):
            return base_result

    # Memory-only cache with hashed key ensures street addresses are never written to disk.
    result, cached = await cache.get_or_compute(
        "ballot:voterinfo",
        cache_key,
        BALLOT_TTL_SECONDS,
        _load,
        memory_only=True,
        should_cache=lambda v: bool(v.get("contests") or v.get("election")),
    )
    return {**result, "cached": cached}


# --- SSRF-safe public speech transcript fetcher ---


class _ReadableHTMLParser(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and tag.lower() in {"p", "br", "li", "h1", "h2", "h3", "div"}:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data.strip():
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = " ".join(self._chunks)
        return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", raw)).strip()


def _is_public_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


async def _validate_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL must use http or https with a valid hostname.")
    if parsed.hostname.casefold() in {"localhost", "metadata.google.internal"}:
        raise ValueError("Disallowed target host.")

    infos = await asyncio.to_thread(
        socket.getaddrinfo, parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
    )
    if not infos:
        raise ValueError("Could not resolve host.")
    for info in infos:
        ip_str = info[4][0]
        if not _is_public_ip(ip_str):
            raise ValueError("Target URL resolves to a non-public IP address.")


async def fetch_speech_text(client: httpx.AsyncClient, url: str) -> str:
    """Fetch a public speech webpage or plain-text transcript with SSRF and size protections."""
    current_url = url
    for _ in range(4):
        await _validate_public_url(current_url)
        async with client.stream(
            "GET",
            current_url,
            follow_redirects=False,
            headers={"User-Agent": "CivicBrief/2.0 (+https://localhost)"},
        ) as resp:
            if resp.is_redirect:
                location = resp.headers.get("location")
                if not location:
                    raise ValueError("Redirect missing location header.")
                current_url = urljoin(current_url, location)
                continue
            resp.raise_for_status()
            buf = bytearray()
            async for chunk in resp.aiter_bytes():
                buf.extend(chunk)
                if len(buf) >= MAX_SPEECH_HTML_BYTES:
                    break
            content = bytes(buf[:MAX_SPEECH_HTML_BYTES])
            ctype = (resp.headers.get("content-type") or "").casefold()
            encoding = resp.encoding or "utf-8"

        text = content.decode(encoding, errors="replace")
        if "text/plain" in ctype:
            return text[:MAX_SPEECH_TEXT_CHARS]
        parser = _ReadableHTMLParser()
        parser.feed(text)
        extracted = parser.get_text()
        if len(extracted) < 50:
            raise ValueError("Could not extract sufficient speech text from URL.")
        return extracted[:MAX_SPEECH_TEXT_CHARS]
    raise ValueError("Too many redirects while fetching speech URL.")
