"""
Shortlist sources. This is the ONLY module that makes a billed external call.

Three sources:
  manual_input()      - hardcoded, zero calls
  load_from_file()    - examples/*.json, zero calls
  fetch_from_places() - 1 Google Places call, cached by query+location

Review snippets are pulled deliberately. Without them the agents argue about
star counts and review volume instead of food, and invent the rest — the
Health Agent inferred "whole grains" from a rating count in one run. Reviews
give each agent actual material.

NOTE ON COST: places.reviews sits in Google's Enterprise + Atmosphere pricing
tier, which is more expensive than the Essentials fields. One call per unique
query+location, cached thereafter, so volume stays trivial — but check the
Places pricing page so the number is not a surprise.

The Places call passes config.CA_BUNDLE explicitly rather than relying on
REQUESTS_CA_BUNDLE being exported, so it works on TLS-intercepting networks
(Zscaler and similar) without depending on shell state.
"""

import hashlib
import json
from pathlib import Path

import config
from models import Restaurant

BASE_DIR = Path(__file__).parent
CACHE_DIR = BASE_DIR / ".cache"

PLACES_URL = "https://places.googleapis.com/v1/places:searchText"

FIELD_MASK = (
    "places.displayName,"
    "places.priceLevel,"
    "places.editorialSummary,"
    "places.rating,"
    "places.userRatingCount,"
    "places.primaryTypeDisplayName,"
    "places.reviews"
)


def manual_input() -> list[Restaurant]:
    """Hardcoded shortlist. Zero external calls."""
    return [
        Restaurant("Thai Basil", "authentic, spicy curries, mid-price, some fried apps"),
        Restaurant("Green Bowl", "salads and grain bowls, healthy, a bit pricey"),
        Restaurant("Burger Barn", "cheap, classic burgers and fries, heavy/greasy"),
    ]


def load_from_file(path: str = None) -> list[Restaurant]:
    """Load a shortlist JSON. Zero external calls.

    Default path is anchored to this file's location, so it works regardless
    of which directory you run from.
    """
    file_path = Path(path) if path else BASE_DIR / "examples" / "sample_shortlist.json"

    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found")

    text = file_path.read_text()
    if not text.strip():
        raise ValueError(f"{file_path} is empty — did the JSON content get saved?")

    data = json.loads(text)
    return [Restaurant(name=r["name"], notes=r["notes"]) for r in data["shortlist"]]


def _clean_review(review: dict, max_chars: int) -> str:
    """One review as a quoted snippet, or empty string if unusable."""
    text = (review.get("text") or {}).get("text", "").strip()
    if not text:
        # originalText is present when the review was auto-translated
        text = (review.get("originalText") or {}).get("text", "").strip()
    if not text:
        return ""

    text = " ".join(text.split())  # collapse newlines and runs of spaces
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + "…"

    stars = review.get("rating")
    return f'"{text}"' + (f" ({stars}/5)" if stars else "")


def _describe(place: dict, max_reviews: int = 3, review_chars: int = 220) -> str:
    """Build a notes string for one place, richest signal first.

    editorialSummary is absent for most listings — Google only writes them for
    a fraction. Reviews are the substitute that actually gives agents
    something to argue about.
    """
    bits = []

    summary = place.get("editorialSummary", {}).get("text")
    if summary:
        bits.append(summary)

    kind = place.get("primaryTypeDisplayName", {}).get("text")
    if kind:
        bits.append(kind.lower())

    price = (
        place.get("priceLevel", "")
        .replace("PRICE_LEVEL_", "")
        .replace("_", " ")
        .lower()
    )
    bits.append(f"price: {price}" if price else "price: unlisted")

    rating = place.get("rating")
    if rating:
        count = place.get("userRatingCount")
        bits.append(f"rated {rating}/5" + (f" across {count} reviews" if count else ""))

    quotes = [
        q for q in (
            _clean_review(r, review_chars)
            for r in place.get("reviews", [])[:max_reviews]
        ) if q
    ]

    if quotes:
        bits.append("reviews say: " + " | ".join(quotes))
    elif not summary:
        bits.append("no editorial description or reviews available")

    return "; ".join(bits)


def fetch_from_places(
    query: str,
    api_key: str,
    lat: float = None,
    lng: float = None,
    radius_m: int = 3000,
    max_results: int = 5,
    use_cache: bool = True,
) -> list[Restaurant]:
    """One Google Places (New) searchText call, biased to coordinates if given.

    Cached to .cache/ keyed by query + location + radius. Delete .cache/ after
    changing FIELD_MASK or _describe, or you will keep reading stale notes.
    """
    CACHE_DIR.mkdir(exist_ok=True)

    loc_part = (
        f"{lat:.3f},{lng:.3f},{radius_m}"
        if lat is not None and lng is not None
        else "noloc"
    )
    # Cache key includes a schema tag so bumping the notes format invalidates
    # old entries instead of silently serving them.
    raw_key = f"v2|{query.lower().strip()}|{loc_part}|{max_results}"
    cache_file = CACHE_DIR / f"places_{hashlib.sha256(raw_key.encode()).hexdigest()[:16]}.json"

    if use_cache and cache_file.exists():
        data = json.loads(cache_file.read_text())
        print("[cache hit] no Places call made")
        return [Restaurant(**r) for r in data]

    import requests

    body = {"textQuery": query, "maxResultCount": max_results}
    if lat is not None and lng is not None:
        body["locationBias"] = {
            "circle": {
                "center": {"latitude": lat, "longitude": lng},
                "radius": float(radius_m),
            }
        }

    kwargs = {
        "headers": {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": api_key,
            "X-Goog-FieldMask": FIELD_MASK,
        },
        "json": body,
        "timeout": 20,
    }
    # Explicit bundle for TLS-intercepting networks. Passing None would mean
    # "no verification" to requests, so only set it when actually configured.
    if config.CA_BUNDLE:
        kwargs["verify"] = config.CA_BUNDLE

    resp = requests.post(PLACES_URL, **kwargs)

    if resp.status_code != 200:
        # Google puts the real reason in the body; raise_for_status hides it.
        print("Places API error body:", resp.text)
    resp.raise_for_status()

    places = resp.json().get("places", [])
    results = [
        Restaurant(name=p["displayName"]["text"], notes=_describe(p))
        for p in places[:max_results]
    ]

    with_reviews = sum(1 for r in results if "reviews say" in r.notes)
    print(f"[cache miss] 1 Places call made — {len(results)} results, "
          f"{with_reviews} with review text, cached")

    cache_file.write_text(json.dumps([r.__dict__ for r in results], indent=2))
    return results