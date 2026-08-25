"""
Single source of truth for where the shortlist comes from.
Both main.py (console) and streamlit_app.py (web) call get_shortlist().

Dietary constraints do two things here: they steer the Places text query
(the only step that changes which restaurants come back), and they annotate
each restaurant's notes so the debating agents can see them. The annotation
is worded so silence reads as "not stated", never as a pass.
"""

import os

import dietary
from models import Restaurant
from shortlist import fetch_from_places, load_from_file, manual_input

SOURCES = {
    "sample_json": "Local sample file (free, no setup)",
    "places_api": "Google Places API (needs billing)",
    "manual": "Hardcoded manual list",
}


def _annotate(shortlist, constraints):
    if not constraints:
        return shortlist

    out = []
    for r in shortlist:
        base = r.notes.split("; dietary constraints —")[0]
        result = dietary.scan(base, constraints)
        line = dietary.constraint_note(constraints, result)
        out.append(Restaurant(name=r.name, notes=f"{base}; {line}" if line else base))
    return out

def get_shortlist(
    source: str,
    query: str = None,
    lat: float = None,
    lng: float = None,
    radius_m: int = 3000,
    use_cache: bool = True,
    constraints: list[str] = None,
) -> list[Restaurant]:
    constraints = constraints or []

    if source == "sample_json":
        return _annotate(load_from_file(), constraints)

    if source == "manual":
        return _annotate(manual_input(), constraints)

    if source == "places_api":
        api_key = os.getenv("GOOGLE_PLACES_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_PLACES_API_KEY not set in .env")

        # Constraint terms go into the query itself — this is the step that
        # actually changes which restaurants Places returns.
        suffix = dietary.query_suffix(constraints)
        full_query = f"{suffix} {query or 'restaurants'}".strip()

        found = fetch_from_places(
            query=full_query,
            api_key=api_key,
            lat=lat,
            lng=lng,
            radius_m=radius_m,
            use_cache=use_cache,
        )
        return _annotate(found, constraints)

    raise ValueError(f"Unknown source: {source}. Options: {list(SOURCES.keys())}")