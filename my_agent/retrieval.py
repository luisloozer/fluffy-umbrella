from __future__ import annotations

import asyncio
import datetime
import html
import ipaddress
import re
import socket
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import httpx

if __package__:
    from .cache import CacheStore
    from .config import get_secret
else:
    from cache import CacheStore
    from config import get_secret

RECORDS_TTL_SECONDS = 6 * 3600
CONGRESS_STATE_TTL_SECONDS = 24 * 3600
ELECTION_LIST_TTL_SECONDS = 12 * 3600
CITIES_TTL_SECONDS = 7 * 86400
BALLOT_TTL_SECONDS = 15 * 60
MAX_SPEECH_HTML_BYTES = 2 * 1024 * 1024
MAX_SPEECH_TEXT_CHARS = 180_000

STATE_FIPS: dict[str, tuple[str, str]] = {
    "AL": ("01", "Alabama"), "AK": ("02", "Alaska"), "AZ": ("04", "Arizona"),
    "AR": ("05", "Arkansas"), "CA": ("06", "California"), "CO": ("08", "Colorado"),
    "CT": ("09", "Connecticut"), "DE": ("10", "Delaware"), "DC": ("11", "District of Columbia"),
    "FL": ("12", "Florida"), "GA": ("13", "Georgia"), "HI": ("15", "Hawaii"),
    "ID": ("16", "Idaho"), "IL": ("17", "Illinois"), "IN": ("18", "Indiana"),
    "IA": ("19", "Iowa"), "KS": ("20", "Kansas"), "KY": ("21", "Kentucky"),
    "LA": ("22", "Louisiana"), "ME": ("23", "Maine"), "MD": ("24", "Maryland"),
    "MA": ("25", "Massachusetts"), "MI": ("26", "Michigan"), "MN": ("27", "Minnesota"),
    "MS": ("28", "Mississippi"), "MO": ("29", "Missouri"), "MT": ("30", "Montana"),
    "NE": ("31", "Nebraska"), "NV": ("32", "Nevada"), "NH": ("33", "New Hampshire"),
    "NJ": ("34", "New Jersey"), "NM": ("35", "New Mexico"), "NY": ("36", "New York"),
    "NC": ("37", "North Carolina"), "ND": ("38", "North Dakota"), "OH": ("39", "Ohio"),
    "OK": ("40", "Oklahoma"), "OR": ("41", "Oregon"), "PA": ("42", "Pennsylvania"),
    "RI": ("44", "Rhode Island"), "SC": ("45", "South Carolina"), "SD": ("46", "South Dakota"),
    "TN": ("47", "Tennessee"), "TX": ("48", "Texas"), "UT": ("49", "Utah"),
    "VT": ("50", "Vermont"), "VA": ("51", "Virginia"), "WA": ("53", "Washington"),
    "WV": ("54", "West Virginia"), "WI": ("55", "Wisconsin"), "WY": ("56", "Wyoming"),
}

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


def _flip_last_first(name: str) -> str:
    if "," not in name:
        return name.strip()
    last, rest = name.split(",", 1)
    return f"{rest.strip()} {last.strip()}".strip()


async def fetch_state_cities(
    client: httpx.AsyncClient, cache: CacheStore, state_code: str
) -> list[str]:
    """Fetch incorporated places/cities for a US state from Census ACS (cached 7 days)."""
    st_upper = state_code.strip().upper()
    if st_upper not in STATE_FIPS:
        return []
    fips, state_name = STATE_FIPS[st_upper]

    async def _load() -> list[str]:
        try:
            resp = await client.get(
                "https://api.census.gov/data/2023/acs/acs5",
                params={"get": "NAME", "for": "place:*", "in": f"state:{fips}"},
            )
            resp.raise_for_status()
            rows = resp.json()
        except (httpx.HTTPError, ValueError):
            return []

        suffix_re = re.compile(
            r"\s+(?:city|town|village|borough|municipality|CDP)$", re.IGNORECASE
        )
        seen: set[str] = set()
        cities: list[str] = []
        for row in rows[1:]:
            if not row:
                continue
            raw_name = str(row[0])
            if f", {state_name}" in raw_name:
                raw_name = raw_name.split(f", {state_name}", 1)[0]
            clean = suffix_re.sub("", raw_name).strip()
            if clean and clean not in seen:
                seen.add(clean)
                cities.append(clean)
        cities.sort()
        return cities

    result, _ = await cache.get_or_compute(
        "geo:cities", st_upper, CITIES_TTL_SECONDS, _load, should_cache=bool
    )
    return result


async def fetch_civic_elections(
    client: httpx.AsyncClient, cache: CacheStore
) -> dict[str, Any]:
    """Fetch active elections list from Google Civic Information API."""
    key = get_secret("CIVIC_API_KEY")
    if not key:
        return {"status": "not_configured", "error": "CIVIC_API_KEY not configured.", "elections": []}

    async def _load() -> dict[str, Any]:
        try:
            resp = await client.get(
                "https://www.googleapis.com/civicinfo/v2/elections", params={"key": key}
            )
            if resp.status_code >= 400:
                err = _extract_google_error(resp)
                return {"status": "error", "error": err, "elections": []}
            data = resp.json()
            elections = [
                e
                for e in data.get("elections", [])
                if str(e.get("id")) != "2000"
                and not any(term in str(e.get("name", "")).casefold() for term in ('test election', 'google test', 'vip test'))  # Exclude Google's VIP Test Election by default.
            ]
            return {"status": "ok", "error": None, "elections": elections}
        except (httpx.HTTPError, ValueError) as exc:
            return {"status": "error", "error": str(exc), "elections": []}

    res, _ = await cache.get_or_compute(
        "ballot:elections:v2",
        "list",
        ELECTION_LIST_TTL_SECONDS,
        _load,
        should_cache=lambda v: v.get("status") == "ok",
    )
    return res


def _extract_google_error(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
        err = payload.get("error") or {}
        msg = err.get("message") or resp.reason_phrase or f"HTTP {resp.status_code}"
        reasons = [e.get("reason") for e in err.get("errors", []) if e.get("reason")]
        reason_str = f" ({', '.join(reasons)})" if reasons else ""
        return f"HTTP {resp.status_code}: {msg}{reason_str}"
    except ValueError:
        return f"HTTP {resp.status_code}: {resp.reason_phrase}"


async def _geocode_address_census(
    client: httpx.AsyncClient, address: str
) -> dict[str, Any] | None:
    """Resolve street address to coordinates, state, and congressional district via free US Census Geocoder."""
    try:
        today = datetime.date.today()
        congress_year = today.year if today.year % 2 else today.year - 1
        if today.year % 2 and (today.month, today.day) <= (1, 3):
            congress_year -= 2
        congress = (congress_year - 1789) // 2 + 1
        vintage = f"ACS{congress_year}_Current"
        resp = await client.get(
            "https://geocoding.geo.census.gov/geocoder/geographies/onelineaddress",
            params={
                "address": address,
                "benchmark": "Public_AR_Current",
                "vintage": vintage,
                "format": "json",
            },
        )
        resp.raise_for_status()
        matches = (resp.json().get("result") or {}).get("addressMatches") or []
        if not matches:
            return None
        match = matches[0]
        coords = match.get("coordinates") or {}
        comps = match.get("addressComponents") or {}
        geos = match.get("geographies") or {}

        cd_list = next((entries for entries in geos.values() if entries and any(str(item.get("CDSESSN")) == str(congress) for item in entries)), [])
        district = None
        if cd_list:
            cd_entry = cd_list[0]
            for k, v in cd_entry.items():
                if k in (f"CD{congress}", "BASENAME") and str(v).isdigit():
                    district = str(int(str(v)))
                    break

        counties = geos.get("Counties") or []
        county = counties[0].get("BASENAME") if counties else None

        return {
            "lat": coords.get("y"),
            "lng": coords.get("x"),
            "state": (comps.get("state") or "").upper() or None,
            "city": comps.get("city"),
            "county": county,
            "congressional_district": district,
            "geocoder": "US Census Geocoder",
        }
    except (httpx.HTTPError, ValueError):
        return None


async def _geocode_city_nominatim(
    client: httpx.AsyncClient, cache: CacheStore, city: str, state: str
) -> dict[str, Any] | None:
    """Resolve city + state to coordinates using OpenStreetMap Nominatim (cached 7 days)."""
    st_upper = state.strip().upper()
    cache_key = f"{city.casefold().strip()}|{st_upper}"

    async def _load() -> dict[str, Any] | None:
        try:
            resp = await client.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "city": city,
                    "state": STATE_FIPS.get(st_upper, ("", st_upper))[1],
                    "countrycodes": "us",
                    "format": "jsonv2",
                    "limit": 1,
                },
                headers={"User-Agent": "CivicBrief/2.1 (non-partisan-civic-research)"},
            )
            resp.raise_for_status()
            items = resp.json()
            if not items:
                return None
            return {
                "lat": float(items[0]["lat"]),
                "lng": float(items[0]["lon"]),
                "state": st_upper,
                "city": city,
                "county": None,
                "congressional_district": None,
                "geocoder": "OpenStreetMap Nominatim",
            }
        except (httpx.HTTPError, ValueError, KeyError):
            return None

    res, _ = await cache.get_or_compute(
        "geo:city_coords", cache_key, CITIES_TTL_SECONDS, _load, should_cache=bool
    )
    return res


async def _fetch_district_officials(
    client: httpx.AsyncClient,
    cache: CacheStore,
    state: str | None,
    district: str | None,
    lat: float | None,
    lng: float | None,
    city_districts: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch current federal/state representatives and active FEC candidates for a location."""
    allowed = {str(d).lstrip(chr(48)) or chr(48) for d in (city_districts or {}).get('federal_house', [])} if city_districts is not None else ({str(district).lstrip(chr(48)) or chr(48)} if district is not None else set())
    cycle = datetime.date.today().year
    if cycle % 2 == 1:
        cycle += 1

    openstates_key = get_secret("OPENSTATES_API_KEY")
    congress_key = get_secret("CONGRESS_API_KEY")
    fec_key = get_secret("FEC_API_KEY")

    async def get_openstates_geo() -> list[dict[str, Any]]:
        if city_districts is not None and state:
            from geo_districts import fetch_city_state_legislators
            try:
                return await fetch_city_state_legislators(client, openstates_key, state, city_districts, cycle)
            except (httpx.HTTPError, ValueError):
                return []
        if not openstates_key or lat is None or lng is None:
            return []
        cache_key = f"{round(lat, 3)}|{round(lng, 3)}"

        async def _load() -> list[dict[str, Any]]:
            try:
                resp = await client.get(
                    "https://v3.openstates.org/people.geo",
                    params={"lat": lat, "lng": lng},
                    headers={"X-API-KEY": openstates_key},
                )
                resp.raise_for_status()
                out = []
                for p in resp.json().get("results", []):
                    jurisdiction = p.get("jurisdiction") or {}
                    if jurisdiction.get("classification") != "state":
                        continue
                    role = p.get("current_role") or {}
                    title = role.get("title") or "State Legislator"
                    dist = role.get("district")
                    cname = p.get("name")
                    if not cname:
                        continue
                    rq = {
                        "name": cname,
                        "state": state,
                        "cycle": cycle,
                        "office": f"{title} (District {dist})" if dist else title,
                    }
                    out.append(
                        {
                            "name": cname,
                            "party": p.get("party"),
                            "office": rq["office"],
                            "chamber": role.get("org_classification"),
                            "district": str(dist) if dist else None,
                            "source": "Open States",
                            "url": p.get("openstates_url"),
                            "research_query": rq if state and len(state) == 2 else None,
                        }
                    )
                return out
            except (httpx.HTTPError, ValueError):
                return []

        res, _ = await cache.get_or_compute(
            "geo:openstates_people:v2", cache_key, RECORDS_TTL_SECONDS, _load, should_cache=bool
        )
        return res

    async def get_congress_current() -> list[dict[str, Any]]:
        if not congress_key or not state:
            return []

        async def _load_current() -> dict[str, Any]:
            return await _get_json(
                client,
                "Congress.gov",
                f"https://api.congress.gov/v3/member/{state}",
                {
                    "api_key": congress_key,
                    "currentMember": "true",
                    "format": "json",
                    "limit": 250,
                },
                congress_key,
            )

        roster, _ = await cache.get_or_compute(
            "records:congress_current",
            state,
            CONGRESS_STATE_TTL_SECONDS,
            _load_current,
            should_cache=lambda v: v.get("status") == "retrieved",
        )
        raw = roster.get("raw") or {}
        out: list[dict[str, Any]] = []
        for m in raw.get("members", []):
            m_dist = m.get("district")
            is_house = m_dist is not None
            # When exact congressional district is known, keep only Senators + matching House rep.
            if is_house and (str(m_dist).lstrip(chr(48)) or chr(48)) not in allowed:
                continue
            cname = _flip_last_first(m.get("name") or "")
            if not cname:
                continue
            office = (
                f"U.S. Representative ({state}-{m_dist})"
                if is_house
                else f"U.S. Senator ({state})"
            )
            bioguide = m.get("bioguideId")
            out.append(
                {
                    "name": cname,
                    "party": m.get("partyName"),
                    "office": office,
                    "chamber": "house" if is_house else "senate",
                    "district": str(m_dist) if is_house else None,
                    "source": "Congress.gov",
                    "url": f"https://www.congress.gov/member/{bioguide}" if bioguide else None,
                    "research_query": {
                        "name": cname,
                        "state": state,
                        "cycle": cycle,
                        "office": office,
                    },
                }
            )
        return out

    async def get_fec_candidates() -> list[dict[str, Any]]:
        if not fec_key or not state:
            return []
        cache_key = str((state, sorted(allowed), cycle))

        async def _load() -> list[dict[str, Any]]:
            params: dict[str, Any] = {
                "state": state,
                "cycle": cycle,
                "is_active_candidate": "true",
                "sort": "-receipts",
                "per_page": 100,
                "api_key": fec_key,
            }
            try:
                resp = await client.get(
                    "https://api.open.fec.gov/v1/candidates/", params=params
                )
                resp.raise_for_status()
                out = []
                for c in resp.json().get("results", []):
                    cname = _flip_last_first(c.get("name") or "")
                    cid = c.get("candidate_id")
                    office_full = c.get("office_full") or c.get("office") or "Federal Office"
                    dist = c.get("district")
                    office_code = str(c.get('office') or '').upper()
                    if office_code not in ('H', 'S'):
                        continue
                    if office_code == 'H' and (not str(dist).isdigit() or (str(dist).lstrip(chr(48)) or chr(48)) not in allowed):
                        continue
                    office_label = (
                        f"{office_full} ({state}-{dist})"
                        if dist and dist != "00"
                        else f"{office_full} ({state})"
                    )
                    if not cname:
                        continue
                    out.append(
                        {
                            "name": cname,
                            "party": c.get("party_full") or c.get("party"),
                            "office": office_label,
                            "district": dist,
                            "election_years": c.get("election_years", [])[-3:],
                            "source": "FEC",
                            "url": f"https://www.fec.gov/data/candidate/{cid}/" if cid else None,
                            "research_query": {
                                "name": cname,
                                "state": state,
                                "cycle": cycle,
                                "office": office_label,
                            },
                        }
                    )
                return out
            except (httpx.HTTPError, ValueError):
                return []

        res, _ = await cache.get_or_compute(
            "geo:fec_candidates:v2", cache_key, RECORDS_TTL_SECONDS, _load, should_cache=bool
        )
        return res

    os_reps, cong_reps, fec_cands = await asyncio.gather(
        get_openstates_geo(), get_congress_current(), get_fec_candidates()
    )
    if city_districts is None and state and openstates_key:
        from geo_districts import fetch_city_state_legislators
        async def _load_executives():
            return await fetch_city_state_legislators(client, openstates_key, state, {'state_senate': [], 'state_house': []}, cycle)
        try:
            executives, _ = await cache.get_or_compute('geo:state_executives:v1', state, RECORDS_TTL_SECONDS, _load_executives, should_cache=bool)
            os_reps = [r for r in os_reps if r.get('chamber') != 'executive'] + executives
        except (httpx.HTTPError, ValueError):
            pass
    return cong_reps + os_reps, fec_cands


async def fetch_state_candidates(
    client: httpx.AsyncClient,
    cache: CacheStore,
    state: str,
) -> dict[str, Any]:
    """Fetch federal candidates, congressional delegation, and state legislators for a state."""
    st = state.strip().upper()
    if st not in STATE_FIPS:
        return {"state": st, "state_name": st, "candidates": [], "sources_used": []}

    cycle = datetime.date.today().year
    if cycle % 2 == 1:
        cycle += 1

    openstates_key = get_secret("OPENSTATES_API_KEY")

    async def get_openstates_roster() -> list[dict[str, Any]]:
        if not openstates_key:
            return []

        async def _load() -> list[dict[str, Any]]:
            try:
                resp = await client.get(
                    "https://v3.openstates.org/people",
                    params={"jurisdiction": st.lower(), "per_page": 50},
                    headers={"X-API-KEY": openstates_key},
                )
                resp.raise_for_status()
                out = []
                for p in resp.json().get("results", []):
                    cname = p.get("name")
                    if not cname:
                        continue
                    role = p.get("current_role") or {}
                    title = role.get("title") or "State Legislator"
                    dist = role.get("district")
                    office = f"{title} (District {dist})" if dist else title
                    out.append(
                        {
                            "name": cname,
                            "party": p.get("party"),
                            "office": office,
                            "source": "Open States",
                            "url": p.get("openstates_url"),
                            "research_query": {
                                "name": cname,
                                "state": st,
                                "cycle": cycle,
                                "office": office,
                            },
                        }
                    )
                return out
            except (httpx.HTTPError, ValueError):
                return []

        res, _ = await cache.get_or_compute(
            "state:openstates_people", st, RECORDS_TTL_SECONDS, _load, should_cache=bool
        )
        return res

    (cong_reps, fec_cands), state_legs = await asyncio.gather(
        _fetch_district_officials(client, cache, st, None, None, None),
        get_openstates_roster(),
    )

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    sources_used: list[str] = []
    for item in fec_cands + cong_reps + state_legs:
        name = (item.get("name") or "").strip()
        if not name:
            continue
        norm = " ".join(name.casefold().split())
        if norm in seen:
            continue
        seen.add(norm)
        src = item.get("source")
        if src and src not in sources_used:
            sources_used.append(src)
        merged.append(item)

    merged.sort(key=lambda c: c["name"].casefold())
    return {
        "state": st,
        "state_name": STATE_FIPS[st][1],
        "candidates": merged,
        "sources_used": sources_used,
    }


async def fetch_ballot(
    client: httpx.AsyncClient,
    cache: CacheStore,
    address: str | None = None,
    city: str | None = None,
    state: str | None = None,
    election_id: str | None = None,
) -> dict[str, Any]:
    """Lookup active ballot contests (Google Civic) plus year-round district reps/candidates."""
    key = get_secret("CIVIC_API_KEY")
    effective_address = (address or f"{city}, {state}").strip()
    norm_addr = " ".join(effective_address.split()).casefold()
    cache_key = f"{norm_addr}|{state or ''}|{election_id or ''}"

    async def _query_voterinfo(eid: str | None) -> tuple[dict[str, Any] | None, str | None]:
        if not key:
            return None, "CIVIC_API_KEY not configured."
        params: dict[str, Any] = {"key": key, "address": effective_address}
        if eid:
            params["electionId"] = eid
        try:
            resp = await client.get(
                "https://www.googleapis.com/civicinfo/v2/voterinfo", params=params
            )
            if resp.status_code >= 400:
                return None, _extract_google_error(resp)
            payload = resp.json()
            election = payload.get('election') or {}
            if str(election.get('id')) == '2000' or any(term in str(election.get('name', '')).casefold() for term in ('test election', 'google test', 'vip test')):
                return None, 'Test election excluded'
            return payload, None
        except (httpx.HTTPError, ValueError) as exc:
            return None, str(exc)

    async def _load() -> dict[str, Any]:
        # Run Google Civic elections check + location geocoding in parallel.
        elections_task = fetch_civic_elections(client, cache)
        geo_task = (
            _geocode_address_census(client, address)
            if address
            else _geocode_city_nominatim(client, cache, city or "", state or "")
        )
        elections_res, geo = await asyncio.gather(elections_task, geo_task)

        # Try Google Civic voterinfo using explicit electionId or auto-detected active election.
        civic_data, civic_err = await _query_voterinfo(election_id) if address else (None, 'Street address required for ballot lookup')
        parsed = (
            _parse_ballot_response(civic_data)
            if civic_data is not None
            else {
                "election": {},
                "state": None,
                "candidate_contests": [],
                "referendums": [],
                "contests": [],
                "other_elections": [],
            }
        )

        resolved_state = parsed.get("state") or (geo or {}).get("state") or (state.upper() if state else None)
        district = (geo or {}).get("congressional_district")
        lat = (geo or {}).get("lat")
        lng = (geo or {}).get("lng")

        city_districts = None
        if not address and city and resolved_state:
            from geo_districts import resolve_city_districts
            fips = STATE_FIPS.get(resolved_state, (None, None))[0]
            if fips:
                async def _load_city_districts():
                    return await resolve_city_districts(client, city, str(fips).zfill(2))
                try:
                    city_districts, _ = await cache.get_or_compute('geo:city_districts:v1', str((city.casefold().strip(), resolved_state)), CITIES_TTL_SECONDS, _load_city_districts, should_cache=bool)
                except (httpx.HTTPError, ValueError):
                    city_districts = None

        reps, fec_cands = await _fetch_district_officials(
            client, cache, resolved_state, district, lat if address else None, lng if address else None, city_districts=city_districts
        )

        if not key:
            civic_status = "not_configured"
        elif civic_data is not None and (parsed["candidate_contests"] or parsed["referendums"]):
            civic_status = "ok"
        elif civic_data is not None:
            civic_status = "no_contests"
        else:
            civic_status = "no_active_election" if "Election" in (civic_err or "") else "error"

        missing_districts = {}
        if city_districts:
            for category, chamber in (('federal_house', 'house'), ('state_senate', 'upper'), ('state_house', 'lower')):
                found = {str(r.get('district')).lstrip(chr(48)) or chr(48) for r in reps if r.get('chamber') == chamber}
                missing = sorted(set(city_districts.get(category, [])) - found)
                if missing:
                    missing_districts[category] = missing

        if not address:
            notice = 'Enter a street address to identify your district representatives and personalized ballot information.'
            if city_districts:
                notice = 'Showing available representatives for districts intersecting city boundaries. Enter a street address to identify your personal representatives and ballot.'
                if missing_districts:
                    notice += ' Some district representative records are currently unavailable.'
            else:
                notice += ' Municipal district coverage could not be resolved.'
        elif civic_status == 'ok':
            notice = 'Ballot information may be incomplete. Confirm details with your official election office.'
        else:
            notice = 'Ballot information is currently unavailable from our provider. This does not mean there are no elections in your area. Consult your official election office.'
        if address and not district:
            notice += ' Your congressional district could not be verified.'

        return {
            **parsed,
            "state": resolved_state,
            "civic_status": civic_status,
            "civic_error": civic_err,
            "available_elections": elections_res.get("elections", []),
            'location_info': geo,
            'city_districts': city_districts,
            'missing_districts': missing_districts,
            "current_representatives": reps,
            "federal_candidates": fec_cands,
            "official_url": "https://www.usa.gov/state-election-office",
            "notice": notice,
        }

    # Memory-only cache with hashed key ensures street addresses are never written to disk.
    result, cached = await cache.get_or_compute(
        "ballot:v6",
        cache_key,
        BALLOT_TTL_SECONDS,
        _load,
        memory_only=True,
        should_cache=lambda v: bool(
            v.get("contests") or v.get("current_representatives") or v.get("federal_candidates")
        ),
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


_SRT_TIMECODE_RE = re.compile(
    r"(?:^\d+\s*$|^\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[.,]\d{3}.*$|^WEBVTT.*$)",
    re.MULTILINE,
)
_CSPAN_TOPIC_FREQ_RE = re.compile(
    r"(?:Sponsor:\s*[^\n.]{2,120}?\s*)?TOPIC\s+FREQUENCY(?:\s+[A-Za-z][A-Za-z0-9.'-]*\s+\d+\s*,?)+",
    re.IGNORECASE,
)
_CSPAN_HEADER_RE = re.compile(
    r"\b(?:CSPAN|C-SPAN)\d*\s+[A-Z][a-z]+\s+\d{1,2},\s+\d{4}\s+\d{1,2}:\d{2}(?:am|pm)?(?:-\d{1,2}:\d{2}(?:am|pm)?)?\s*(?:EST|EDT|CST|CDT|PST|PDT|UTC)?",
    re.IGNORECASE,
)
_CLOCK_STAMP_RE = re.compile(r"\b\d{1,2}:\d{2}\s*(?:am|pm)\s*(?:>>)?", re.IGNORECASE)
_NAV_CLUSTER_RE = re.compile(
    r"(?:\b(?:Jobs|Volunteer|About|Blog|Events|Projects|Help|Donate|Contact|Home|Search|Menu|Navigation|Sign\s+Up|Subscribe|Privacy\s+Policy|Terms\s+of\s+Use)\b[\s|·/•:-]*){4,}",
    re.IGNORECASE,
)
_SPONSOR_LINE_RE = re.compile(r"\bSponsor:\s*[A-Z][A-Za-z0-9 &,'()-]{2,90}(?=\s|$)")


def clean_transcript_text(raw: str) -> str:
    """Strip C-SPAN metadata, navigation menus, caption markers, and boilerplate from transcripts."""
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _CSPAN_TOPIC_FREQ_RE.sub(" ", text)
    text = _CSPAN_HEADER_RE.sub(" ", text)
    text = _CLOCK_STAMP_RE.sub(" ", text)
    text = _NAV_CLUSTER_RE.sub(" ", text)
    text = _SPONSOR_LINE_RE.sub(" ", text)
    text = text.replace(">>", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


async def _fetch_wikisource_full_text(client: httpx.AsyncClient, url: str) -> str | None:
    parsed = urlparse(url)
    if (parsed.hostname or "").casefold() != "en.wikisource.org" or "/wiki/" not in parsed.path:
        return None
    slug = parsed.path.split("/wiki/", 1)[1].strip("/")
    if not slug:
        return None
    try:
        resp = await client.get(
            "https://en.wikisource.org/w/api.php",
            params={"action": "parse", "page": slug, "prop": "text", "format": "json"},
            headers={"User-Agent": "CivicBrief/2.4 (non-partisan-civic-research)"},
            timeout=8.0,
        )
        resp.raise_for_status()
        html_body = ((resp.json().get("parse") or {}).get("text") or {}).get("*") or ""
        if not html_body:
            return None
        parser = _ReadableHTMLParser()
        parser.feed(html_body)
        extracted = clean_transcript_text(parser.get_text())
        return extracted[:MAX_SPEECH_TEXT_CHARS] if len(extracted) >= 80 else None
    except Exception:
        return None


async def _fetch_internet_archive_full_text(client: httpx.AsyncClient, url: str) -> str | None:
    parsed = urlparse(url)
    if (parsed.hostname or "").casefold() not in {"archive.org", "www.archive.org"} or "/details/" not in parsed.path:
        return None
    ident = parsed.path.split("/details/", 1)[1].split("/", 1)[0].strip()
    if not ident:
        return None
    try:
        meta_resp = await client.get(
            f"https://archive.org/metadata/{ident}/files",
            headers={"User-Agent": "CivicBrief/2.4 (non-partisan-civic-research)"},
            timeout=6.0,
        )
        meta_resp.raise_for_status()
        files = meta_resp.json().get("result") or []
    except Exception:
        return None

    # Prefer plain-text OCR/transcripts, then subtitle transcripts.
    chosen_name: str | None = None
    for priority_suffixes in (("_djvu.txt", ".txt"), (".srt", ".vtt")):
        for f in files:
            name = str(f.get("name") or "")
            low = name.casefold()
            if low.endswith(priority_suffixes) and "meta" not in low:
                chosen_name = name
                break
        if chosen_name:
            break
    if not chosen_name:
        return None

    try:
        dl_url = f"https://archive.org/download/{ident}/{chosen_name}"
        txt_resp = await client.get(
            dl_url,
            follow_redirects=True,
            headers={"User-Agent": "CivicBrief/2.4 (non-partisan-civic-research)"},
            timeout=10.0,
        )
        txt_resp.raise_for_status()
        raw = txt_resp.text[: MAX_SPEECH_TEXT_CHARS * 2]
        if chosen_name.casefold().endswith((".srt", ".vtt")):
            raw = _SRT_TIMECODE_RE.sub(" ", raw)
        cleaned = clean_transcript_text(re.sub(r"\s+", " ", raw))
        return cleaned[:MAX_SPEECH_TEXT_CHARS] if len(cleaned) >= 80 else None
    except Exception:
        return None


async def fetch_speech_text(client: httpx.AsyncClient, url: str) -> str:
    """Fetch speech text directly; fall back to the keyless Jina Reader for blocked or JS-rendered pages."""
    try:
        return await _fetch_speech_text_direct(client, url)
    except (ValueError, httpx.HTTPError) as direct_exc:
        host = (urlparse(url).hostname or "").casefold()
        if host.endswith("archive.org") or host.endswith("wikisource.org"):
            raise
        try:
            await _validate_public_url(url)
            resp = await client.get(
                f"https://r.jina.ai/{url}",
                headers={"User-Agent": "CivicBrief/2.5", "Accept": "text/plain"},
                timeout=9.0,
            )
            resp.raise_for_status()
            cleaned = clean_transcript_text(resp.text[:MAX_SPEECH_HTML_BYTES])
            if len(cleaned) >= 200:
                return cleaned[:MAX_SPEECH_TEXT_CHARS]
        except Exception:
            pass
        raise direct_exc


async def _fetch_speech_text_direct(client: httpx.AsyncClient, url: str) -> str:
    """Fetch a public speech webpage or plain-text transcript with SSRF and size protections."""
    ws_text = await _fetch_wikisource_full_text(client, url)
    if ws_text:
        return ws_text
    ia_text = await _fetch_internet_archive_full_text(client, url)
    if ia_text:
        return ia_text

    current_url = url
    for _ in range(4):
        await _validate_public_url(current_url)
        async with client.stream(
            "GET",
            current_url,
            follow_redirects=False,
            headers={"User-Agent": "CivicBrief/2.4 (+https://localhost)"},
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
            cleaned_plain = clean_transcript_text(text)
            return cleaned_plain[:MAX_SPEECH_TEXT_CHARS]
        parser = _ReadableHTMLParser()
        parser.feed(text)
        extracted = clean_transcript_text(parser.get_text())
        if len(extracted) < 50:
            raise ValueError("Could not extract sufficient speech text from URL.")
        return extracted[:MAX_SPEECH_TEXT_CHARS]
    raise ValueError("Too many redirects while fetching speech URL.")


# --- Multi-source official & public speech discovery APIs ---

_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}(?:-\d{2}(?:-\d{2})?)?)")
_MIDDLE_INITIAL_RE = re.compile(r"\b[A-Za-z]\.\s*")
_NAME_SUFFIX_RE = re.compile(r"\b(?:Jr|Sr|II|III|IV)\.?$", re.IGNORECASE)


def _clean_speaker_for_search(speaker: str) -> str:
    """Normalize ALL-CAPS, Last-First, and middle initials into 'First Last' for search."""
    cleaned = _flip_last_first(speaker).strip()
    if cleaned.isupper():
        cleaned = cleaned.title()
    cleaned = _MIDDLE_INITIAL_RE.sub("", cleaned)
    cleaned = _NAME_SUFFIX_RE.sub("", cleaned).strip(" ,")
    return " ".join(cleaned.split())


def _normalize_date_str(raw: Any) -> str:
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if not raw:
        return "Unknown"
    m = _ISO_DATE_PREFIX_RE.match(str(raw).strip())
    return m.group(1) if m else "Unknown"


async def _fetch_govinfo_speeches(
    client: httpx.AsyncClient,
    speaker: str,
    topic: str | None,
    limit: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Search GovInfo Congressional Record (CREC) & Presidential Documents (CPD) for speeches."""
    api_key = get_secret("GOVINFO_API_KEY")
    if not api_key:
        return [], None

    query_parts = [f'collection:(CREC OR CPD) "{speaker}"']
    if topic:
        query_parts.append(topic.strip())
    payload = {
        "query": " ".join(query_parts),
        "pageSize": min(max(limit, 1), 15),
        "offsetMark": "*",
        "sorts": [{"field": "publishdate", "sortOrder": "DESC"}],
    }
    try:
        resp = await client.post(
            "https://api.govinfo.gov/search",
            headers={"X-Api-Key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=6.0,
        )
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        return [], f"GovInfo speech search unavailable ({type(exc).__name__})"

    skip_titles = {"prayer", "pledge of allegiance", "daily digest", "the journal"}
    items: list[dict[str, Any]] = []
    for row in data.get("results", []):
        title = (row.get("title") or "").strip()
        if not title or title.casefold() in skip_titles:
            continue
        pkg = row.get("packageId")
        gran = row.get("granuleId")
        if pkg and gran:
            url = f"https://www.govinfo.gov/content/pkg/{pkg}/html/{gran}.htm"
        elif pkg:
            url = f"https://www.govinfo.gov/app/details/{pkg}"
        else:
            continue
        coll = (row.get("collectionCode") or "").upper()
        venue = (
            "Congressional Record (GovInfo)"
            if coll == "CREC"
            else "Compilation of Presidential Documents (GovInfo)"
            if coll == "CPD"
            else "GovInfo"
        )
        items.append(
            {
                "title": title,
                "date": _normalize_date_str(row.get("dateIssued")),
                "venue_or_event": venue,
                "url": url,
                "summary_snippet": f"Official {venue} record ({pkg}).",
                "source": "GovInfo",
            }
        )
        if len(items) >= limit:
            break
    return items, None


async def _fetch_internet_archive_speeches(
    client: httpx.AsyncClient,
    speaker: str,
    topic: str | None,
    limit: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Search Internet Archive for public political speeches, C-SPAN clips, and transcripts (no key needed)."""
    q_parts = [
        f'(creator:("{speaker}") OR title:("{speaker}") OR subject:("{speaker}") OR (("{speaker}") AND collection:cspan))',
        "(collection:cspan OR (mediatype:texts AND (speech OR remarks OR address OR essay OR transcript)) OR title:(speech OR remarks OR address OR essay OR keynote OR floor OR hearing))",
        "mediatype:(texts OR audio OR movies)",
    ]
    if topic:
        q_parts.append(f'("{topic.strip()}")')

    params: list[tuple[str, str | int]] = [
        ("q", " AND ".join(q_parts)),
        ("fl[]", "identifier"),
        ("fl[]", "title"),
        ("fl[]", "date"),
        ("fl[]", "creator"),
        ("fl[]", "description"),
        ("sort[]", "date desc"),
        ("rows", min(max(limit, 1), 8)),
        ("output", "json"),
    ]
    try:
        resp = await client.get(
            "https://archive.org/advancedsearch.php",
            params=params,
            headers={"User-Agent": "CivicBrief/2.3 (non-partisan-civic-research)"},
            timeout=6.0,
        )
        resp.raise_for_status()
        docs = (resp.json().get("response") or {}).get("docs") or []
    except (httpx.HTTPError, ValueError) as exc:
        return [], f"Internet Archive speech search unavailable ({type(exc).__name__})"

    items: list[dict[str, Any]] = []
    for doc in docs:
        ident = doc.get("identifier")
        raw_title = doc.get("title")
        title = (raw_title[0] if isinstance(raw_title, list) else raw_title or "").strip()
        if not ident or not title:
            continue
        creator = doc.get("creator")
        creator_str = ", ".join(creator) if isinstance(creator, list) else str(creator or "")
        desc = doc.get("description")
        desc_str = " ".join(desc) if isinstance(desc, list) else str(desc or "")
        if not (_name_matches(speaker, title) or _name_matches(speaker, creator_str) or _name_matches(speaker, desc_str)):
            continue
        snippet = re.sub(r"<[^>]+>", " ", desc_str)
        snippet = " ".join(snippet.split())[:220] or None
        items.append(
            {
                "title": title,
                "date": _normalize_date_str(doc.get("date")),
                "venue_or_event": "Internet Archive",
                "url": f"https://archive.org/details/{ident}",
                "summary_snippet": snippet,
                "source": "Internet Archive",
            }
        )
        if len(items) >= limit:
            break
    return items, None


async def _fetch_federal_register_speeches(
    client: httpx.AsyncClient,
    speaker: str,
    topic: str | None,
    limit: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Search Federal Register Presidential Documents (PRESDOCU) for official remarks/proclamations."""
    term = f"{speaker} {topic.strip()}".strip() if topic else speaker
    params: list[tuple[str, str | int]] = [
        ("conditions[term]", term),
        ("conditions[type][]", "PRESDOCU"),
        ("per_page", min(max(limit, 1), 5)),
        ("order", "newest"),
        ("fields[]", "title"),
        ("fields[]", "abstract"),
        ("fields[]", "html_url"),
        ("fields[]", "publication_date"),
        ("fields[]", "president"),
    ]
    try:
        resp = await client.get(
            "https://www.federalregister.gov/api/v1/documents.json",
            params=params,
            timeout=5.0,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
    except (httpx.HTTPError, ValueError) as exc:
        return [], f"Federal Register speech search unavailable ({type(exc).__name__})"

    items: list[dict[str, Any]] = []
    for doc in results:
        title = (doc.get("title") or "").strip()
        url = (doc.get("html_url") or "").strip()
        if not title or not url:
            continue
        pres_name = (doc.get("president") or {}).get("name") or ""
        abstract = doc.get("abstract") or ""
        if not (_name_matches(speaker, pres_name) or _name_matches(speaker, title)):
            continue
        items.append(
            {
                "title": title,
                "date": _normalize_date_str(doc.get("publication_date")),
                "venue_or_event": "Federal Register (Presidential Documents)",
                "url": url,
                "summary_snippet": " ".join(str(abstract).split())[:220] or None,
                "source": "Federal Register",
            }
        )
    return items, None


_SPEECH_TITLE_KW_RE = re.compile(
    r"\b(speech|remarks|address|essay|keynote|inaugural|state of the union|statement|floor)\b",
    re.IGNORECASE,
)


async def _fetch_wikisource_speeches(
    client: httpx.AsyncClient,
    speaker: str,
    topic: str | None,
    limit: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Search Wikisource for notable archived speeches and addresses (no key needed)."""
    query = f'"{speaker}" (speech OR remarks OR address)'
    if topic:
        query = f"{query} {topic.strip()}"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": min(max(limit, 1), 8),
        "format": "json",
    }
    try:
        resp = await client.get(
            "https://en.wikisource.org/w/api.php",
            params=params,
            headers={"User-Agent": "CivicBrief/2.3 (non-partisan-civic-research)"},
            timeout=5.0,
        )
        resp.raise_for_status()
        hits = (resp.json().get("query") or {}).get("search") or []
    except (httpx.HTTPError, ValueError) as exc:
        return [], f"Wikisource speech search unavailable ({type(exc).__name__})"

    items: list[dict[str, Any]] = []
    for hit in hits:
        title = (hit.get("title") or "").strip()
        if not title:
            continue
        if not (_name_matches(speaker, title) and _SPEECH_TITLE_KW_RE.search(title)):
            continue
        slug = title.replace(" ", "_")
        snippet = re.sub(r"<[^>]+>", " ", hit.get("snippet") or "")
        snippet = " ".join(snippet.split())[:220] or None
        items.append(
            {
                "title": title,
                "date": _normalize_date_str(hit.get("timestamp")),
                "venue_or_event": "Wikisource Speech Archive",
                "url": f"https://en.wikisource.org/wiki/{slug}",
                "summary_snippet": snippet,
                "source": "Wikisource",
            }
        )
        if len(items) >= limit:
            break
    return items, None


_RSS_SPEECH_KW_RE = re.compile(
    r"\b(speech|remarks|address|transcript|floor|keynote|essay|op-ed|statement|farewell|senate|house|congress|plan|act|bill|budget|policy)\b",
    re.IGNORECASE,
)
_GENERIC_GOV_PAGE_RE = re.compile(
    r"^(?:calendar of business|states in the senate|p\s*t\s*r|senators|representatives|committees?|about|contact|biography|home|press releases|newsroom)$",
    re.IGNORECASE,
)
_ANCHOR_RE = re.compile(
    r'<a\b[^>]*\bhref=["\']([^"\'#]+)["\'][^>]*>([\s\S]{15,260}?)</a>',
    re.IGNORECASE,
)
_GENERIC_CONGRESS_HOSTS = {
    "www.senate.gov",
    "senate.gov",
    "www.house.gov",
    "house.gov",
    "www.congress.gov",
    "congress.gov",
    "clerk.house.gov",
}


def _clean_rss_description(raw_desc: str, title: str = "") -> str:
    if not raw_desc:
        return ""
    txt = html.unescape(re.sub(r"<[^>]+>", " ", raw_desc))
    txt = clean_transcript_text(" ".join(txt.split()))
    if title and txt.casefold().startswith(title.casefold()):
        rest = txt[len(title) :].lstrip(" -–—:·.")
        if len(rest) >= 35:
            txt = rest
    return txt[:420]


async def _resolve_congress_website(client, cache, speaker, state):
    state = (state or "").strip().upper()
    key = get_secret('CONGRESS_API_KEY')
    if not key or state not in STATE_FIPS:
        return None
    async def load_roster():
        return await _get_json(client, 'Congress.gov', 'https://api.congress.gov/v3/member/' + state, dict(api_key=key, format='json', limit=250), key)
    roster, _ = await cache.get_or_compute('records:congress_state', state, CONGRESS_STATE_TTL_SECONDS, load_roster, should_cache=lambda v: v.get('status') == 'retrieved')
    matches = _compact_congress(roster.get('raw', {}), speaker)
    exact = [m for m in matches if _name_tokens(speaker) == _name_tokens(m.get('name') or "")]
    matches = exact or matches
    if len(matches) != 1 or not matches[0].get('bioguide_id'):
        return None
    bid = matches[0]['bioguide_id']
    async def load_detail():
        return await _get_json(client, 'Congress.gov', 'https://api.congress.gov/v3/member/' + bid, dict(api_key=key, format='json'), key)
    detail, _ = await cache.get_or_compute('records:congress_member_detail', bid, CONGRESS_STATE_TTL_SECONDS, load_detail, should_cache=lambda v: v.get('status') == 'retrieved')
    url = (detail.get('raw', {}).get('member') or {}).get('officialWebsiteUrl')
    return url or None


async def _scrape_member_press_releases(
    client: httpx.AsyncClient,
    base_url: str,
    speaker: str,
    topic: str | None,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Directly scrape recent full-text press release / speech links from an official .senate.gov or .house.gov site."""
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").casefold()
    if not host or host in _GENERIC_CONGRESS_HOSTS or not (host.endswith(".senate.gov") or host.endswith(".house.gov")):
        return []
    root_url = f"{parsed.scheme or 'https'}://{host}"
    candidate_paths = ("/press-releases", "/news/press-releases", "/media/press-releases", "/newsroom/press-releases")
    topic_cf = topic.casefold().strip() if topic else ""
    topic_terms = (topic_cf,)
    if topic_cf in ('healthcare', 'health care'):
        topic_terms = ('healthcare', 'health care', 'medicare', 'medicaid', 'health insurance', 'pharmaceutical', 'prescription drugs', 'health committee', 'help committee', 'medical care', 'public health', 'dental care')

    for path in candidate_paths:
        listing_url = f"{root_url}{path}"
        try:
            await _validate_public_url(listing_url)
            resp = await client.get(
                listing_url,
                follow_redirects=True,
                headers={"User-Agent": "CivicBrief/2.4 (non-partisan-civic-research)"},
                timeout=4.5,
            )
            if resp.status_code >= 400:
                continue
            page_html = resp.text[:350_000]
        except Exception:
            continue

        found: list[dict[str, Any]] = []
        seen_u: set[str] = set()
        for href, inner in _ANCHOR_RE.findall(page_html):
            full_u = urljoin(listing_url, html.unescape(href).strip())
            up = urlparse(full_u)
            if (up.hostname or "").casefold() != host:
                continue
            upath = up.path.rstrip("/")
            if upath == path or upath.count("/") < 2:
                continue
            if not any(seg in upath.casefold() for seg in ("press", "release", "news", "speech", "remarks", "record", "202")):
                continue
            if full_u in seen_u:
                continue
            label = clean_transcript_text(re.sub(r"<[^>]+>", " ", inner))
            if len(label) < 28 or len(label) > 220 or _GENERIC_GOV_PAGE_RE.match(label):
                continue
            if topic_cf and not any(term in label.casefold() for term in topic_terms):
                continue
            seen_u.add(full_u)
            date_m = re.search(r"\b(20\d{2})[/\-](\d{1,2})(?:[/\-](\d{1,2}))?\b", full_u)
            if date_m:
                y, mo, dy = date_m.group(1), date_m.group(2).zfill(2), (date_m.group(3) or "01").zfill(2)
                d_str = f"{y}-{mo}-{dy}" if date_m.group(3) else f"{y}-{mo}"
            else:
                d_str = "Unknown"
            found.append(
                {
                    "title": label,
                    "date": d_str,
                    "venue_or_event": f"Official Congressional Press ({host})",
                    "url": full_u,
                    "summary_snippet": f"Official release from {host}: {label}",
                    "source": "Official Congressional Site",
                }
            )
            if len(found) >= limit:
                break
        if found:
            return found
    return []


async def _fetch_official_gov_rss_speeches(
    client: httpx.AsyncClient,
    speaker: str,
    topic: str | None,
    limit: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Discover official .senate.gov, .house.gov, and .gov speeches, floor statements, and press releases."""
    topic_part = f' "{topic.strip()}"' if topic else ""
    query = f'"{speaker}"{topic_part} (site:senate.gov OR site:house.gov OR site:gov)'
    params = {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    try:
        resp = await client.get(
            "https://news.google.com/rss/search",
            params=params,
            headers={"User-Agent": "CivicBrief/2.4"},
            timeout=6.0,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
        return [], f"Official .gov RSS search unavailable ({type(exc).__name__})"

    rss_items: list[dict[str, Any]] = []
    member_hosts: list[str] = []
    for item in root.findall(".//item")[:40]:
        raw_title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        if not raw_title or not link:
            continue
        source_el = item.find("source")
        venue = (source_el.text or "").strip() if source_el is not None else "Official .gov Record"
        src_url = (source_el.attrib.get("url") or "").strip() if source_el is not None else ""
        if src_url and (".senate.gov" in src_url.casefold() or ".house.gov" in src_url.casefold()):
            if src_url not in member_hosts and _name_matches(speaker, f"{venue} {raw_title}"):
                member_hosts.append(src_url)

        title = raw_title
        if venue and title.endswith(f" - {venue}"):
            title = title[: -(len(venue) + 3)].strip()
        if _GENERIC_GOV_PAGE_RE.match(title) or len(title) < 15:
            continue
        if not (_name_matches(speaker, title) or _name_matches(speaker, venue)):
            continue

        pub_raw = (item.findtext("pubDate") or "").strip()
        date_str = "Unknown"
        if pub_raw:
            try:
                date_str = parsedate_to_datetime(pub_raw).date().isoformat()
            except Exception:
                date_str = _normalize_date_str(pub_raw)
        desc_clean = _clean_rss_description(item.findtext("description") or "", title)
        snippet = desc_clean if len(desc_clean) >= 35 else f"{title} ({venue}, {date_str})."
        rss_items.append(
            {
                "title": title,
                "date": date_str,
                "venue_or_event": venue or "Official .gov Press / Record",
                "url": link,
                "summary_snippet": snippet,
                "source": "Official .gov Press",
            }
        )

    rss_items.sort(key=lambda x: x["date"], reverse=True)

    # Also scrape up to 4 direct, full-text pages from the member's official .senate.gov/.house.gov site!
    direct_pages: list[dict[str, Any]] = []
    if member_hosts:
        direct_pages = await _scrape_member_press_releases(
            client, member_hosts[0], speaker, topic, limit=min(4, limit)
        )

    return (direct_pages + rss_items)[:limit], None


async def _fetch_bing_news_speeches(
    client: httpx.AsyncClient,
    speaker: str,
    topic: str | None,
    limit: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Fast keyless Bing News RSS search returning direct scrapeable article URLs and multi-sentence descriptions."""
    topic_part = f' "{topic.strip()}"' if topic else ""
    query = f'"{speaker}"{topic_part} (speech OR remarks OR "floor speech" OR statement OR address OR policy)'
    params = {"q": query, "format": "rss"}
    try:
        resp = await client.get(
            "https://www.bing.com/news/search",
            params=params,
            headers={"User-Agent": "CivicBrief/2.4"},
            timeout=6.0,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
        return [], f"Bing News RSS unavailable ({type(exc).__name__})"

    items: list[dict[str, Any]] = []
    for item in root.findall(".//item")[:25]:
        title = clean_transcript_text(item.findtext("title") or "")
        raw_link = (item.findtext("link") or "").strip()
        desc = _clean_rss_description(item.findtext("description") or "", title)
        if not title or not raw_link:
            continue
        if not (_name_matches(speaker, title) or _name_matches(speaker, desc)):
            continue
        # Extract the real target URL from Bing's redirect wrapper so fetch_speech_text can scrape the full article.
        qs = parse_qs(urlparse(raw_link).query)
        real_url = (qs.get("url") or [raw_link])[0].strip()
        venue = urlparse(real_url).hostname or "Public Press"
        pub_raw = (item.findtext("pubDate") or "").strip()
        date_str = "Unknown"
        if pub_raw:
            try:
                date_str = parsedate_to_datetime(pub_raw).date().isoformat()
            except Exception:
                date_str = _normalize_date_str(pub_raw)
        items.append(
            {
                "title": title,
                "date": date_str,
                "venue_or_event": venue.removeprefix("www."),
                "url": real_url,
                "summary_snippet": desc or f"{title} ({date_str}).",
                "source": "Bing News RSS",
            }
        )
        if len(items) >= limit:
            break
    items.sort(key=lambda x: x["date"], reverse=True)
    return items[:limit], None


async def _fetch_google_news_speeches(
    client: httpx.AsyncClient,
    speaker: str,
    topic: str | None,
    limit: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Fast (<1s), keyless Google News RSS search for recent public speeches, floor remarks, and transcripts."""
    topic_part = f' "{topic.strip()}"' if topic else ""
    query = f'"{speaker}"{topic_part} (speech OR remarks OR "floor speech" OR address OR transcript OR essay OR interview)'
    params = {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    try:
        resp = await client.get(
            "https://news.google.com/rss/search",
            params=params,
            headers={"User-Agent": "CivicBrief/2.4"},
            timeout=6.0,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
        return [], f"Google News RSS unavailable ({type(exc).__name__})"

    prioritized: list[tuple[int, dict[str, Any]]] = []
    for item in root.findall(".//item")[:40]:
        raw_title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        if not raw_title or not link:
            continue
        source_el = item.find("source")
        venue = (source_el.text or "").strip() if source_el is not None else "News / Official Press"
        # Strip trailing " - Publisher" suffix from Google News titles when present.
        title = raw_title
        if venue and title.endswith(f" - {venue}"):
            title = title[: -(len(venue) + 3)].strip()
        if not _name_matches(speaker, title) and not _name_matches(speaker, raw_title):
            continue
        pub_raw = (item.findtext("pubDate") or "").strip()
        date_str = "Unknown"
        if pub_raw:
            try:
                date_str = parsedate_to_datetime(pub_raw).date().isoformat()
            except Exception:
                date_str = _normalize_date_str(pub_raw)
        desc_clean = _clean_rss_description(item.findtext("description") or "", title)
        snippet = desc_clean if len(desc_clean) >= 35 else f"{title} ({venue}, {date_str})."
        is_direct_speech = 0 if _RSS_SPEECH_KW_RE.search(title) else 1
        prioritized.append(
            (
                is_direct_speech,
                {
                    "title": title,
                    "date": date_str,
                    "venue_or_event": venue or "Public Speech / Press",
                    "url": link,
                    "summary_snippet": snippet,
                    "source": "Google News RSS",
                },
            )
        )

    prioritized.sort(key=lambda pair: (pair[0], pair[1]["date"]), reverse=False)
    # Within same priority bucket, sort newest date first.
    direct = sorted([p[1] for p in prioritized if p[0] == 0], key=lambda x: x["date"], reverse=True)
    other = sorted([p[1] for p in prioritized if p[0] == 1], key=lambda x: x["date"], reverse=True)
    return (direct + other)[:limit], None


_OPINION_RE = re.compile(r"\b(opinion|op-ed|editorial|column|commentary|analysis)\b", re.IGNORECASE)
_INTERVIEW_RE = re.compile(r"\b(interview|sits down|joins|town hall|press conference|q&a|fox|cnn|msnbc|nbc|abc|cbs|npr)\b", re.IGNORECASE)


def classify_source_kind(url: str, venue: str = "", title: str = "") -> str:
    """Label a source as official publication, transcript/recording, interview, opinion, or news report."""
    host = (urlparse(url or "").hostname or "").casefold()
    blob = f"{venue} {title}"
    if host.endswith(".gov") or host.endswith(".mil") or "govinfo" in host or host.endswith("digitaldemocracy.org"):
        return "official government publication"
    if host.endswith("c-span.org") or host.endswith("archive.org") or host.endswith("wikisource.org") or host.endswith("youtube.com"):
        return "transcript or recording"
    if _OPINION_RE.search(blob):
        return "opinion article"
    if _INTERVIEW_RE.search(blob):
        return "interview"
    return "news report"


async def _fetch_tavily_speeches(
    client: httpx.AsyncClient,
    speaker: str,
    topic: str | None,
    limit: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Optional (TAVILY_API_KEY): recent web search returning cleaned full page text of speeches/interviews."""
    api_key = get_secret("TAVILY_API_KEY")
    if not api_key:
        return [], None
    start = (datetime.date.today() - datetime.timedelta(days=183)).isoformat()
    topic_part = f" {topic.strip()}" if topic else ""
    payload = {
        "query": f'"{speaker}"{topic_part} speech OR remarks OR floor statement OR interview transcript',
        "search_depth": "advanced",
        "max_results": min(max(limit, 5), 10),
        "include_raw_content": True,
        "start_date": start,
    }
    try:
        resp = await client.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=12.0,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
    except (httpx.HTTPError, ValueError) as exc:
        return [], f"Tavily search unavailable ({type(exc).__name__})"

    items: list[dict[str, Any]] = []
    for r in results:
        url = (r.get("url") or "").strip()
        title = clean_transcript_text(r.get("title") or "")
        raw = clean_transcript_text(r.get("raw_content") or r.get("content") or "")
        if not url or not title or not (_name_matches(speaker, title) or _name_matches(speaker, raw[:4000])):
            continue
        pub = _normalize_date_str(r.get("published_date"))
        host = (urlparse(url).hostname or "").removeprefix("www.")
        items.append(
            {
                "title": title,
                "date": pub,
                "venue_or_event": host,
                "url": url,
                "summary_snippet": (clean_transcript_text(r.get("content") or ""))[:300] or None,
                "full_text": raw[:MAX_SPEECH_TEXT_CHARS] if len(raw) >= 300 else None,
                "source": "Tavily Search",
            }
        )
    return items[:limit], None


_DD_SUPPORTED_STATES = {"ca", "hi"}


async def _fetch_digital_democracy_speeches(
    client: httpx.AsyncClient,
    speaker: str,
    state: str | None,
    topic: str | None,
    limit: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Fetch transcribed state legislative hearing utterances from CalMatters Digital Democracy API."""
    api_key = get_secret("DIGITAL_DEMOCRACY_API_KEY")
    if not api_key:
        return [], None
    jurisdiction = (state or "ca").strip().lower()
    if jurisdiction not in _DD_SUPPORTED_STATES:
        return [], None
    version = get_secret("DIGITAL_DEMOCRACY_VERSION", "legacy")
    try:
        resp = await client.get(
            f"https://api.digitaldemocracy.org/{version}/{jurisdiction}/elasticsearch/utterances",
            headers={"x-api-key": api_key, "Accept": "application/json"},
            params={"per_page": 100, "page": 1},
            timeout=6.0,
        )
        resp.raise_for_status()
        rows = resp.json().get("data") or []
    except (httpx.HTTPError, ValueError) as exc:
        return [], f"Digital Democracy API unavailable ({type(exc).__name__})"

    # Group matching speaker utterances by hearing so each speech has full combined text.
    by_hearing: dict[str, dict[str, Any]] = {}
    topic_cf = topic.casefold().strip() if topic else ""
    for row in rows:
        if not isinstance(row, dict):
            continue
        person_name = (
            row.get("speaker")
            or row.get("person_name")
            or f"{row.get('first', '')} {row.get('last', '')}".strip()
        )
        if not person_name or not _name_matches(speaker, str(person_name)):
            continue
        text = (row.get("text") or row.get("utterance") or "").strip()
        if not text:
            continue
        if topic_cf and topic_cf not in text.casefold():
            continue
        hid = str(row.get("hid") or row.get("hearing_id") or row.get("date") or "hearing")
        entry = by_hearing.setdefault(
            hid,
            {
                "title": (row.get("committee") or row.get("hearing_title") or f"Legislative Hearing ({hid})").strip(),
                "date": _normalize_date_str(row.get("date") or row.get("hearing_date")),
                "url": f"https://calmatters.digitaldemocracy.org/hearings/{hid}" if hid.isdigit() else "https://api.digitaldemocracy.org/docs",
                "chunks": [],
            },
        )
        entry["chunks"].append(text)

    items: list[dict[str, Any]] = []
    for entry in by_hearing.values():
        full_text = " ".join(entry["chunks"]).strip()
        if len(full_text) < 40:
            continue
        items.append(
            {
                "title": entry["title"],
                "date": entry["date"],
                "venue_or_event": f"Digital Democracy ({jurisdiction.upper()} Legislative Hearing)",
                "url": entry["url"],
                "summary_snippet": full_text[:220],
                "full_text": full_text[:MAX_SPEECH_TEXT_CHARS],
                "source": "Digital Democracy",
            }
        )
        if len(items) >= limit:
            break
    return items, None


async def fetch_official_speeches(
    client: httpx.AsyncClient,
    cache: CacheStore,
    speaker: str,
    *,
    state: str | None = None,
    office: str | None = None,
    topic: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Fast concurrent speech discovery prioritizing full-text sources (GovInfo, Digital Democracy, Wikisource, Internet Archive, Federal Register) plus Google News RSS."""
    clean_speaker = _clean_speaker_for_search(speaker)
    if not clean_speaker:
        return {"speeches": [], "sources_used": [], "errors": []}

    office_cf = (office or "").casefold()
    check_fr = (not office_cf) or ("president" in office_cf)
    st_key = (state or "").strip().upper()
    cache_key = f"{clean_speaker.casefold()}|{st_key}|{(topic or '').casefold().strip()}|{limit}|{int(check_fr)}"

    async def _load() -> dict[str, Any]:
        async def direct_official():
            try:
                website = await _resolve_congress_website(client, cache, clean_speaker, state)
                if website:
                    items = await _scrape_member_press_releases(client, website, clean_speaker, topic, min(limit, 8))
                    return items, None
            except Exception as exc:
                return [], str(exc)
            return [], None

        tasks = [
            direct_official(),
            _fetch_govinfo_speeches(client, clean_speaker, topic, limit),
            _fetch_digital_democracy_speeches(client, clean_speaker, state, topic, limit),
            _fetch_official_gov_rss_speeches(client, clean_speaker, topic, min(limit, 8)),
            _fetch_bing_news_speeches(client, clean_speaker, topic, min(limit, 6)),
            _fetch_tavily_speeches(client, clean_speaker, topic, min(limit, 8)),
            _fetch_wikisource_speeches(client, clean_speaker, topic, min(limit, 4)),
            _fetch_internet_archive_speeches(client, clean_speaker, topic, min(limit, 4)),
        ]
        if check_fr:
            tasks.append(_fetch_federal_register_speeches(client, clean_speaker, topic, min(limit, 4)))
        tasks.append(_fetch_google_news_speeches(client, clean_speaker, topic, limit))

        results = await asyncio.gather(*tasks)
        speeches: list[dict[str, Any]] = []
        sources_used: list[str] = []
        errors: list[str] = []
        seen_urls: set[str] = set()
        seen_titles: set[str] = set()

        for items, err in results:
            if err:
                errors.append(err)
            for item in items:
                url = (item.get("url") or "").strip()
                norm_title = " ".join((item.get("title") or "").casefold().split())
                if (url and url in seen_urls) or (norm_title and norm_title in seen_titles):
                    continue
                if url:
                    seen_urls.add(url)
                if norm_title:
                    seen_titles.add(norm_title)
                src = item.pop("source", None)
                if src and src not in sources_used:
                    sources_used.append(src)
                item.setdefault("source_kind", classify_source_kind(url, item.get("venue_or_event") or "", item.get("title") or ""))
                speeches.append(item)

        return {
            "speeches": speeches[: max(limit, 12)],
            "sources_used": sources_used,
            "errors": errors,
        }

    result, _ = await cache.get_or_compute(
        "speech_api:v8",
        cache_key,
        RECORDS_TTL_SECONDS,
        _load,
        should_cache=lambda v: bool(v.get("speeches")),
    )
    return {**result, "speeches": (result.get("speeches") or [])[:limit]}
