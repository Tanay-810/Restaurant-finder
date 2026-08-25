"""
Dietary constraints: religious/lifestyle restrictions and allergens.

Three jobs, in descending order of reliability:

1. STEER THE SEARCH. Places text search responds well to positive terms —
   "halal", "vegan", "gluten free". It has NO negation. Sending "no beef"
   matched the word "beef" and returned a shortlist of steakhouses, which is
   the exact opposite of the request. So exclusion-style constraints are
   scan-only: `query` is None and they never touch the search string.

2. SCAN THE NOTES. Look for evidence in the description and review text.
   Produces one of three states per constraint, and the distinction between
   the last two is the entire point of this module:
     CONFIRMED       — the notes say so
     CONTRAINDICATED — the notes say the opposite
     NO EVIDENCE     — the notes are silent

3. REPORT. NO EVIDENCE is not a pass. It is the common case, because most
   listings carry no dietary information at all.

On allergens specifically: nothing here establishes allergen safety. Review
text cannot tell you whether a kitchen shares fryers, uses the same prep
surfaces, or trains staff on cross-contamination. A restaurant can list a
gluten-free menu and still put a coeliac in hospital. This module surfaces
what was written and refuses to convert that into a safety judgement — the
only reliable step is calling the restaurant, and for anaphylaxis the answer
has to come from the kitchen, not from a search result.

One implementation trap worth knowing: scan() must never run over notes that
already carry a constraint annotation. The annotation contains the allergen
names, so rescanning it matches its own output and flags everything for
everything. strip_annotation() exists for that, and router calls it before
every scan.
"""

import re

ANNOTATION_PREFIX = "dietary constraints —"


# --- Religious and lifestyle restrictions -------------------------------
# `query` steers the Places search, or is None for constraints that can only
# be expressed as an exclusion. `positive` and `negative` are scanned against
# the notes. Negative markers are deliberately conservative: a menu
# mentioning pork is strong evidence against halal, but the absence of pork
# means nothing.

RESTRICTIONS = {
    "halal": {
        "label": "Halal",
        "query": "halal",
        "positive": [r"\bhalal\b", r"\bzabiha\b"],
        "negative": [r"\bpork\b", r"\bbacon\b", r"\bham\b", r"\bpepperoni\b",
                     r"\bprosciutto\b", r"\bchorizo\b", r"\blardo?\b",
                     r"\bwine bar\b", r"\bcocktail\b", r"\bbrewery\b", r"\bpub\b"],
    },
    "kosher": {
        "label": "Kosher",
        "query": "kosher",
        "positive": [r"\bkosher\b", r"\bglatt\b", r"\bparve\b", r"\bpareve\b"],
        "negative": [r"\bpork\b", r"\bbacon\b", r"\bham\b", r"\bshellfish\b",
                     r"\bshrimp\b", r"\bprawn\b", r"\blobster\b", r"\bcrab\b",
                     r"\bcheeseburger\b", r"\bcalamari\b", r"\boyster\b"],
    },
    "vegetarian": {
        "label": "Vegetarian",
        "query": "vegetarian",
        "positive": [r"\bvegetarian\b", r"\bveggie\b", r"\bvegan\b",
                     r"\bmeat[- ]free\b", r"\bplant[- ]based\b"],
        "negative": [r"\bsteakhouse\b", r"\bsteak house\b", r"\bbarbecue\b", r"\bbbq\b",
                     r"\bwhole[- ]animal\b", r"\bbutcher", r"\bmeat\b", r"\bmeat[- ]lovers\b",
                     r"\bk[ae]b+[aou]b", r"\bshawarma\b", r"\btikka\b", r"\bbiry?ani\b",
                     r"\bgrill house\b", r"\brotisserie\b", r"\bchicken\b", r"\bmutton\b",
                     r"\bbeef\b", r"\bpork\b", r"\blamb\b", r"\bseafood\b", r"\bfish\b",
                     r"\bsteak", r"\bburger", r"\bpulao\b", r"\bkofta\b"],
    },
    "vegan": {
        "label": "Vegan",
        "query": "vegan",
        "positive": [r"\bvegan\b", r"\bplant[- ]based\b", r"\bdairy[- ]free\b"],
        "negative": [r"\bsteakhouse\b", r"\bsteak house\b", r"\bbarbecue\b", r"\bbbq\b",
                     r"\bcheese", r"\bcreamery\b", r"\bbutcher", r"\bmeat\b",
                     r"\bwhole[- ]animal\b", r"\bgrill house\b", r"\brotisserie\b",
                     r"\bk[ae]b+[aou]b", r"\bshawarma\b", r"\btikka\b", r"\bbiry?ani\b",
                     r"\bchicken\b", r"\bmutton\b", r"\bbeef\b", r"\bpork\b",
                     r"\blamb\b", r"\bseafood\b", r"\bfish\b", r"\bsteak",
                     r"\bburger", r"\bpaneer\b", r"\bghee\b", r"\bkofta\b"],
    },
    "jain": {
        "label": "Jain",
        "query": "jain vegetarian",
        "positive": [r"\bjain\b", r"\bsatvik\b", r"\bsattvic\b",
                     r"\bno onion no garlic\b"],
        "negative": [r"\bnon[- ]?veg\b", r"\bmeat\b", r"\bchicken\b",
                     r"\begg\b", r"\bmutton\b", r"\bseafood\b", r"\bfish\b",
                     r"\bk[ae]b+[aou]b", r"\bshawarma\b", r"\bbeef\b", r"\bpork\b",
                     r"\blamb\b", r"\bsteak", r"\bburger", r"\bbutcher",
                     r"\bonion\b", r"\bgarlic\b", r"\bpotato\b"],
    },
    # Exclusion-only. Places cannot express "not beef" — sending "no beef"
    # returns steakhouses. Scan-only, so the search stays neutral.
    "no_beef": {
        "label": "No beef",
        "query": None,
        "positive": [r"\bbeef[- ]free\b", r"\bno beef\b"],
        "negative": [r"\bbeef\b", r"\bsteak", r"\bburger\b", r"\bwagyu\b",
                     r"\bbrisket\b", r"\bpastrami\b", r"\bveal\b", r"\bsteakhouse\b",
                     r"\bsteak house\b"],
    },
    "no_pork": {
        "label": "No pork",
        "query": None,
        "positive": [r"\bpork[- ]free\b", r"\bhalal\b", r"\bkosher\b"],
        "negative": [r"\bpork\b", r"\bbacon\b", r"\bham\b", r"\bpepperoni\b",
                     r"\bchar siu\b", r"\bcarnitas\b", r"\bprosciutto\b",
                     r"\bchorizo\b"],
    },
}


# --- Allergens ----------------------------------------------------------
# Positive markers mean "the notes mention accommodating this", NOT "this is
# safe". Negative markers mean the allergen is explicitly present, which is
# the only signal here that reliably tells you to look elsewhere.
#
# `query` is None for most: "peanut free" as a search term matches listings
# that merely say "peanut". Only constraints where the positive phrase is
# itself a common listing term keep a query.

ALLERGENS = {
    "peanut": {
        "label": "Peanut",
        "query": None,
        "positive": [r"\bpeanut[- ]free\b", r"\bnut[- ]free\b",
                     r"\ballergy friendly\b", r"\ballergen menu\b"],
        "negative": [r"\bpeanut", r"\bsatay\b", r"\bgroundnut\b",
                     r"\bkung pao\b", r"\bpad thai\b"],
    },
    "tree_nut": {
        "label": "Tree nut",
        "query": None,
        "positive": [r"\bnut[- ]free\b", r"\ballergy friendly\b",
                     r"\ballergen menu\b"],
        "negative": [r"\balmond", r"\bcashew", r"\bwalnut", r"\bpistachio",
                     r"\bhazelnut", r"\bpecan", r"\bpraline\b", r"\bmarzipan\b",
                     r"\bpesto\b", r"\bbaklava\b", r"\bnutella\b"],
    },
    "shellfish": {
        "label": "Shellfish",
        "query": None,
        "positive": [r"\bshellfish[- ]free\b", r"\ballergen menu\b"],
        "negative": [r"\bshellfish\b", r"\bshrimp", r"\bprawn", r"\blobster",
                     r"\bcrab\b", r"\bcrayfish\b", r"\bscallop", r"\bmussel",
                     r"\boyster", r"\bclam\b", r"\bcalamari\b", r"\bsquid\b"],
    },
    "fish": {
        "label": "Fish",
        "query": None,
        "positive": [r"\bfish[- ]free\b", r"\ballergen menu\b"],
        "negative": [r"\bfish\b", r"\bsalmon\b", r"\btuna\b", r"\banchov",
                     r"\bsashimi\b", r"\bsushi\b", r"\bcod\b", r"\bmackerel\b",
                     r"\bfish sauce\b", r"\bworcestershire\b", r"\bseafood\b"],
    },
    "dairy": {
        "label": "Dairy",
        "query": "dairy free",
        "positive": [r"\bdairy[- ]free\b", r"\bvegan\b", r"\blactose[- ]free\b",
                     r"\bplant[- ]based\b"],
        "negative": [r"\bdairy\b", r"\bcheese", r"\bcream\b", r"\bbutter\b",
                     r"\bghee\b", r"\bpaneer\b", r"\byogh?urt\b", r"\bmilk\b",
                     r"\bgelato\b", r"\bice cream\b", r"\bcreamery\b"],
    },
    "egg": {
        "label": "Egg",
        "query": None,
        "positive": [r"\begg[- ]free\b", r"\bvegan\b", r"\beggless\b"],
        "negative": [r"\begg", r"\bomelet", r"\bmayo", r"\bmeringue\b",
                     r"\bcustard\b", r"\bfrittata\b", r"\bcarbonara\b"],
    },
    "gluten": {
        "label": "Gluten / wheat",
        "query": "gluten free",
        "positive": [r"\bgluten[- ]free\b", r"\bgf menu\b", r"\bcoeliac\b",
                     r"\bceliac\b"],
        "negative": [r"\bpasta\b", r"\bbread", r"\bnoodle", r"\bpizza\b",
                     r"\bparatha\b", r"\bnaan\b", r"\bbun\b", r"\bdumpling",
                     r"\bbeer\b", r"\bsoy sauce\b", r"\bsandwich"],
    },
    "soy": {
        "label": "Soy",
        "query": None,
        "positive": [r"\bsoy[- ]free\b", r"\ballergen menu\b"],
        "negative": [r"\bsoy\b", r"\btofu\b", r"\bedamame\b", r"\bmiso\b",
                     r"\btempeh\b", r"\bteriyaki\b"],
    },
    "sesame": {
        "label": "Sesame",
        "query": None,
        "positive": [r"\bsesame[- ]free\b", r"\ballergen menu\b"],
        # Patterns are deliberately loose. Review text is full of
        # misspellings — a real review wrote "humaas" — and for an allergen a
        # false positive costs the user one phone call while a miss costs
        # considerably more.
        "negative": [r"\bsesame\b", r"\btah[aiu]n[iy]\b",
                     r"\bh[ou]{1,2}m{1,2}[oua]{1,2}s\b", r"\bhalva\b",
                     r"\bza'?atar\b", r"\bfal+af+el\b",
                     r"\bbaba ?gh?anoush\b"],
    },
}

CONFIRMED = "confirmed"
CONTRAINDICATED = "contraindicated"
NO_EVIDENCE = "no_evidence"


def strip_annotation(notes: str) -> str:
    """Remove any constraint line previously appended to these notes.

    Without this, scanning annotated notes matches the annotation's own
    allergen names and flags every restaurant for every constraint.
    """
    if not notes:
        return notes
    return notes.split(ANNOTATION_PREFIX)[0].rstrip("; ").rstrip()


def _matches(patterns, text: str) -> list[str]:
    """Return the distinct matched substrings, for showing the user why."""
    found = []
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            found.append(m.group(0).lower().strip())
    return sorted(set(found))


def spec(key: str) -> dict | None:
    """Look up a constraint by key from either table."""
    return RESTRICTIONS.get(key) or ALLERGENS.get(key)


def label(key: str) -> str:
    s = spec(key)
    return s["label"] if s else key


def is_allergen(key: str) -> bool:
    return key in ALLERGENS


def query_suffix(keys: list[str]) -> str:
    """Terms to append to the Places text query.

    Only constraints with a `query` contribute. Exclusion-style constraints
    return nothing, because text search has no negation and sending the
    excluded term retrieves exactly what the user is avoiding.

    Kept short — Places degrades with long queries — so at most two terms,
    restrictions before allergens.
    """
    if not keys:
        return ""

    terms = [RESTRICTIONS[k]["query"] for k in keys
             if k in RESTRICTIONS and RESTRICTIONS[k]["query"]]
    terms += [ALLERGENS[k]["query"] for k in keys
              if k in ALLERGENS and ALLERGENS[k]["query"]]

    seen, out = set(), []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append(t)

    return " ".join(out[:2])


def scan_only(keys: list[str]) -> list[str]:
    """Constraints that cannot steer the search, for telling the user so."""
    return [k for k in keys if (spec(k) or {}).get("query") is None]


def scan(notes: str, keys: list[str], name: str = "") -> dict:
    """Check one restaurant against each requested constraint.

    The NAME is scanned alongside the notes, and often carries more signal
    than the notes do. "BUKHARI MADINA KABAB" is obviously not vegetarian,
    but Google returned no description and no reviews for it, so scanning
    notes alone reported no evidence. Most listings are like this.

    Returns {key: {"status", "evidence"}}. Any prior annotation is stripped
    first. Contraindication wins over confirmation: a place advertising a
    gluten-free menu whose reviews rave about the bread is not a clean pass,
    and the user should see both.
    """
    out = {}
    text = f"{name} {strip_annotation(notes or '')}".strip()

    for key in keys:
        s = spec(key)
        if not s:
            continue

        neg = _matches(s["negative"], text)
        pos = _matches(s["positive"], text)

        if neg:
            status, evidence = CONTRAINDICATED, neg
        elif pos:
            status, evidence = CONFIRMED, pos
        else:
            status, evidence = NO_EVIDENCE, []

        out[key] = {"status": status, "evidence": evidence}

    return out


def triage(shortlist, keys: list[str]) -> dict:
    """Scan every restaurant, name included. Returns {name: scan_result}."""
    return {r.name: scan(r.notes, keys, name=r.name) for r in shortlist}


def worst_status(result: dict) -> str:
    """Collapse one restaurant's per-constraint results to a single state."""
    statuses = {v["status"] for v in result.values()}
    if CONTRAINDICATED in statuses:
        return CONTRAINDICATED
    if NO_EVIDENCE in statuses:
        return NO_EVIDENCE
    return CONFIRMED if statuses else NO_EVIDENCE


def constraint_note(keys: list[str], result: dict) -> str:
    """A line appended to a restaurant's notes so agents can see constraints.

    Phrased so an agent cannot read silence as a pass — "not stated" rather
    than any word implying safety. Always begins with ANNOTATION_PREFIX so
    strip_annotation can find and remove it.
    """
    if not keys:
        return ""

    parts = []
    for key, r in result.items():
        name = label(key)
        if r["status"] == CONTRAINDICATED:
            parts.append(f"{name}: conflict — notes mention {', '.join(r['evidence'])}")
        elif r["status"] == CONFIRMED:
            parts.append(f"{name}: notes mention {', '.join(r['evidence'])}")
        else:
            parts.append(f"{name}: not stated in the notes")

    return f"{ANNOTATION_PREFIX} " + "; ".join(parts)