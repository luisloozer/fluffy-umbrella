import httpx
from shapely.geometry import shape
from shapely import make_valid

BASE = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"

async def query_layer(client, service, layer, params):
    url = f"{BASE}{service}/MapServer/{layer}/query"
    response = await client.get(url, params=params, timeout=90)
    response.raise_for_status()
    data = response.json()
    if data.get("error") or data.get("exceededTransferLimit"):
        raise ValueError("Incomplete geographic response")
    return data.get("features", [])

async def resolve_city_districts(client, city, state_fips):
    city = city.strip()
    if not city or not state_fips.isdigit() or len(state_fips) != 2:
        return None
    q = chr(39)
    safe = city.upper().replace(q, q + q)
    names = [safe] + [safe + " " + suffix for suffix in ("CITY", "TOWN", "VILLAGE", "BOROUGH", "CDP", "MUNICIPALITY")]
    where = "STATE=" + q + state_fips + q + " AND UPPER(NAME) IN (" + ",".join(q + name + q for name in names) + ")"
    places = []
    for layer in (4, 5):
        places.extend(await query_layer(client, "Places_CouSub_ConCity_SubMCD", layer, {"where": where, "outFields": "GEOID,NAME,STATE", "returnGeometry": "true", "outSR": 4326, "f": "geojson"}))
    if len(places) != 1:
        return None
    place = places[0]
    geometry = make_valid(shape(place["geometry"]))
    result = {"city": place["properties"]["NAME"], "geoid": place["properties"]["GEOID"], "source": "US Census TIGERweb"}
    layers = {"federal_house": 8, "state_senate": 9, "state_house": 10}
    for category, layer in layers.items():
        features = await query_layer(client, "Legislative", layer, {"where": "STATE=" + q + state_fips + q, "geometry": ",".join(map(str, geometry.bounds)), "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects", "outFields": "GEOID,NAME", "returnGeometry": "true", "outSR": 4326, "f": "geojson"})
        districts = set()
        for feature in features:
            district_geometry = make_valid(shape(feature["geometry"]))
            if geometry.intersection(district_geometry).area > 0:
                district = str(feature["properties"]["GEOID"])[2:]
                districts.add(district.lstrip("0") or "0")
        result[category] = sorted(districts)
    return result

async def fetch_city_state_legislators(client, api_key, state, districts, cycle):
    if not api_key or not districts:
        return []
    results = []
    seen = set()
    page = 1
    while True:
        response = await client.get("https://v3.openstates.org/people", headers={"X-API-KEY": api_key}, params={"jurisdiction": state.lower(), "per_page": 50, "page": page}, timeout=60)
        response.raise_for_status()
        data = response.json()
        for person in data.get("results", []):
            role = person.get("current_role") or {}
            chamber = role.get("org_classification")
            if chamber not in ('upper', 'lower', 'executive'):
                continue
            district = str(role.get('district') or '').lstrip('0') or '0'
            if chamber != 'executive':
                category = 'state_senate' if chamber == 'upper' else 'state_house'
                if district not in districts.get(category, []):
                    continue
            else:
                district = None
            name = person.get("name")
            identity = person.get("id") or (name, chamber, district)
            if not name or identity in seen:
                continue
            seen.add(identity)
            title = role.get("title") or "State Legislator"
            title = title.replace('_', ' ').title().replace('Lt Governor', 'Lieutenant Governor')
            office = title if chamber == 'executive' else f"{title} (District {district})"
            results.append({"name": name, "party": person.get("party"), "office": office, "chamber": chamber, "district": district, "source": "Open States", "url": person.get("openstates_url"), "research_query": {"name": name, "state": state, "cycle": cycle, "office": office}})
        if page >= int((data.get("pagination") or {}).get("max_page") or 1):
            break
        page += 1
    return sorted(results, key=lambda p: (p["chamber"] != "upper", str(p["district"] or '')))
