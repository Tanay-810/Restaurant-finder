"""
Triage orchestrator.

The first thing a user message hits. Its only job is to decide whether the
request is complete enough to run the debate, and if not, to ask for exactly
what is missing.

It never picks restaurants and never argues — that is the agents' job. Keeping
it narrow is what makes it work on a 9B: it fills three slots and emits a
small JSON object, which is close to the extraction task the local model
already does reliably.

History is passed on every call in the shape the caller specified:

    [{"user_Query": "...", "Bot response": "..."}, ...]

so context survives across turns. "Within 2km" three messages ago still counts
as answered.

Output contract (the whole schema, deliberately tiny):

    {
      "cuisine":  string | null,   # what they want to eat
      "diet":     string | null,   # veg / non-veg / vegan / halal / "any"
      "distance": string | null,   # free text, parsed to metres downstream
      "complete": bool,
      "question": string | null,   # one question, only when incomplete
      "reply":    string | null    # short acknowledgement when complete
    }

A slot is filled if the user gave a value OR explicitly declined to care.
"anything" is an answer, not a gap — otherwise the bot interrogates people who
genuinely have no preference.
"""

import json
import re

from llm_client import call_llm

SLOTS = ("cuisine", "diet", "distance")

TRIAGE_SYSTEM = """You are the intake step for a restaurant finder. You do not
recommend restaurants. You collect three things and nothing else:

  cuisine  — what kind of food they want (e.g. "thai", "pizza", "anything")
  diet     — veg, non-veg, vegan, halal, kosher, jain, or "any"
  distance — how far they will travel (e.g. "2km", "walking distance", "any")

Read the conversation history. A slot stays filled once answered — do not ask
again for something already given, even several turns ago.

A slot counts as FILLED if the user gave a value OR said they do not mind
("anything", "whatever", "no preference", "don't care", "any"). Record that as
"any". Someone with no preference has answered the question.

Reply with ONE JSON object and nothing else. No markdown fence, no commentary.

{"cuisine": <string or null>, "diet": <string or null>, "distance": <string or null>, "complete": <true or false>, "question": <string or null>, "reply": <string or null>}

Rules:
- complete is true only when all three of cuisine, diet and distance are non-null.
- When complete is false: "question" asks for ONE missing slot, warmly and in
  one short sentence. "reply" is null.
- When complete is true: "question" is null and "reply" is a short
  acknowledgement of what you understood, under 20 words.
- Never invent a value the user did not give. Unstated means null.
- If the user changes their mind, the newer value wins.

Examples.

History empty, user says "I'm hungry":
{"cuisine": null, "diet": null, "distance": null, "complete": false, "question": "What sort of food are you in the mood for?", "reply": null}

User has said "thai food" and "veg", now says "anywhere nearby is fine":
{"cuisine": "thai", "diet": "veg", "distance": "any", "complete": true, "question": null, "reply": "Thai, vegetarian, nearby — let me find some options."}

User says "non veg biryani within 3km":
{"cuisine": "biryani", "diet": "non-veg", "distance": "3km", "complete": true, "question": null, "reply": "Non-veg biryani within 3km. On it."}"""


def _extract_json(text: str) -> dict | None:
    """Pull the first JSON object out of possibly noisy model output.

    Small models wrap JSON in fences or prose despite instructions, and
    reasoning models sometimes prepend a monologue. Scan for the outermost
    braces rather than trusting the whole string to parse.
    """
    if not text:
        return None

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    if start == -1:
        return None

    # Walk forward to the matching close brace so trailing prose is ignored.
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _clean(value):
    """Normalise a slot value. Empty strings and 'null' become None."""
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.lower() in {"null", "none", "unknown", "n/a", ""}:
        return None
    return s


def _format_history(history: list[dict]) -> str:
    """Render history in the exact shape the caller keeps it in."""
    if not history:
        return "[]"
    return json.dumps(history, indent=2, ensure_ascii=False)


def _merge(previous: dict, incoming: dict) -> dict:
    """Carry forward slots the model dropped.

    A small model will sometimes return null for a slot it filled two turns
    ago. History should prevent that, but merging makes it structural rather
    than hopeful — a slot never un-fills unless the user changes it.
    """
    out = dict(incoming)
    for slot in SLOTS:
        if out.get(slot) is None and previous.get(slot) is not None:
            out[slot] = previous[slot]
    return out


def triage(history: list[dict], user_query: str, state: dict = None) -> dict:
    """Run one triage turn.

    history: [{"user_Query": ..., "Bot response": ...}, ...] — prior turns only.
    user_query: the message just received.
    state: slots filled so far, carried forward if the model drops one.

    Returns the parsed object with `complete`, the three slots, and either
    `question` or `reply`. Never raises on bad model output — a parse failure
    degrades to asking for the first missing slot.
    """
    state = state or {}

    prompt = f"""CONVERSATION HISTORY:
{_format_history(history)}

SLOTS FILLED SO FAR:
{json.dumps({k: state.get(k) for k in SLOTS}, ensure_ascii=False)}

NEW USER MESSAGE:
{user_query}

Reply with the JSON object."""

    raw = call_llm(prompt, TRIAGE_SYSTEM, max_tokens=300)
    parsed = _extract_json(raw)

    if not isinstance(parsed, dict):
        # Model produced unusable output. Fall back to asking for whatever is
        # still missing, rather than surfacing a parse error to the user.
        return _fallback(state)

    merged = _merge(state, {s: _clean(parsed.get(s)) for s in SLOTS})
    missing = [s for s in SLOTS if merged.get(s) is None]
    complete = not missing

    question = _clean(parsed.get("question"))
    reply = _clean(parsed.get("reply"))

    # Trust our own slot check over the model's `complete` flag — it is the
    # field small models get wrong most often.
    if complete:
        question = None
        reply = reply or "Got it — let me find some options."
    else:
        reply = None
        question = question or _ask_for(missing[0])

    return {
        **merged,
        "complete": complete,
        "missing": missing,
        "question": question,
        "reply": reply,
    }


QUESTIONS = {
    "cuisine": "What sort of food are you in the mood for?",
    "diet": "Any dietary preference — vegetarian, non-veg, vegan, halal?",
    "distance": "How far are you willing to travel?",
}


def _ask_for(slot: str) -> str:
    return QUESTIONS.get(slot, "Could you tell me a bit more about what you want?")


def _fallback(state: dict) -> dict:
    """Used when the model returns unparseable output."""
    merged = {s: state.get(s) for s in SLOTS}
    missing = [s for s in SLOTS if merged.get(s) is None]
    return {
        **merged,
        "complete": not missing,
        "missing": missing,
        "question": _ask_for(missing[0]) if missing else None,
        "reply": "Got it — let me find some options." if not missing else None,
    }


# --- Turning filled slots into search parameters -------------------------

_DISTANCE_ANY = {"any", "anywhere", "no preference", "doesn't matter",
                 "does not matter", "whatever", "don't care"}

_WALKING = {"walking", "walking distance", "walkable", "close", "nearby",
            "near", "close by", "around the corner"}


def to_radius_m(distance: str | None, default: int = 3000) -> int:
    """Parse free-text distance into metres.

    Deliberately forgiving — people write "2km", "2 km", "about 2 kilometres",
    "20 min walk". Anything unrecognised falls back to the default rather than
    failing the request.
    """
    if not distance:
        return default

    d = distance.lower().strip()

    if d in _DISTANCE_ANY:
        return 10000
    if any(w in d for w in _WALKING):
        return 1000

    km = re.search(r"(\d+(?:\.\d+)?)\s*(?:km|kilomet)", d)
    if km:
        return max(500, min(50000, int(float(km.group(1)) * 1000)))

    m = re.search(r"(\d+)\s*(?:m\b|met(?:re|er))", d)
    if m:
        return max(500, min(50000, int(m.group(1))))

    mi = re.search(r"(\d+(?:\.\d+)?)\s*(?:mi\b|mile)", d)
    if mi:
        return max(500, min(50000, int(float(mi.group(1)) * 1609)))

    walk_min = re.search(r"(\d+)\s*min", d)
    if walk_min:
        # ~80 m per minute at walking pace.
        return max(500, min(10000, int(walk_min.group(1)) * 80))

    bare = re.search(r"\b(\d+(?:\.\d+)?)\b", d)
    if bare:
        n = float(bare.group(1))
        # A bare small number almost always means kilometres.
        return max(500, min(50000, int(n * 1000) if n <= 50 else int(n)))

    return default


_DIET_TO_CONSTRAINT = {
    "veg": "vegetarian",
    "vegetarian": "vegetarian",
    "pure veg": "vegetarian",
    "vegan": "vegan",
    "halal": "halal",
    "kosher": "kosher",
    "jain": "jain",
    "no beef": "no_beef",
    "beef free": "no_beef",
    "no pork": "no_pork",
    "pork free": "no_pork",
}


def to_constraints(diet: str | None) -> list[str]:
    """Map a stated diet to dietary.py constraint keys.

    "non-veg" and "any" map to nothing — they are not restrictions, and
    filtering on them would narrow the search for no reason.
    """
    if not diet:
        return []

    d = diet.lower().strip()
    if d in {"any", "non-veg", "nonveg", "non veg", "no preference", "anything"}:
        return []

    # Longest phrase first: "veg" is a substring of "vegan", so unordered
    # matching maps vegan diners to the vegetarian constraint.
    for phrase in sorted(_DIET_TO_CONSTRAINT, key=len, reverse=True):
        if phrase in d:
            return [_DIET_TO_CONSTRAINT[phrase]]
    return []


def to_query(cuisine: str | None) -> str:
    """Build the Places text query from the stated cuisine."""
    if not cuisine:
        return "restaurants"
    c = cuisine.lower().strip()
    if c in {"any", "anything", "whatever", "no preference", "don't care"}:
        return "restaurants"
    return f"{cuisine} restaurants"