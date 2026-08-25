"""
Streamlit frontend with Google Places, geolocation, and dietary constraints.

    streamlit run streamlit_app.py

Layout note: the ruling is generated LAST but displayed FIRST, above the
arguments. Streamlit containers hold their position regardless of when they
are written to, so a placeholder is reserved before the agent sections render.

Dietary note: constraints steer the Places query and are scanned against the
notes, but scanning review text cannot establish allergen safety. The triage
table keeps "no evidence" visually distinct from "confirmed" for exactly that
reason — most listings carry no dietary information at all, and silence must
not read as a pass.

Restart fully (Ctrl+C) after editing .env — config.py reads it once at import.
"""

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

import config
import dietary
from debate import STAGE_OPENING, STAGE_REBUTTAL, run_debate
from prompts.debate_agents import AGENTS
from router import SOURCES, get_shortlist

try:
    from streamlit_geolocation import streamlit_geolocation
    HAS_GEO = True
except ImportError:
    HAS_GEO = False

AGENT_NAMES = [cfg["name"] for cfg in AGENTS.values()]

STATUS_ICON = {
    dietary.CONFIRMED: "✅",
    dietary.CONTRAINDICATED: "⛔",
    dietary.NO_EVIDENCE: "❔",
}

st.set_page_config(page_title="Restaurant Debate", page_icon="🍽️")
st.title("🍽️ Restaurant Debate")
st.caption("Three agents argue their own mandate, rebut each other, and a "
           "separate judge rules on what they surfaced.")

with st.sidebar:
    st.subheader("Agents")
    st.code(f"{config.MODEL}\n{config.BASE_URL}", language=None)

    st.subheader("Judge")
    if config.JUDGE_MODEL:
        st.code(f"{config.JUDGE_MODEL}\n{config.JUDGE_BASE_URL}", language=None)
        st.caption(f"reasoning: {config.JUDGE_REASONING_EFFORT or 'off'}")
    else:
        st.warning("Not configured. Set JUDGE_MODEL in .env and restart "
                   "Streamlit to enable the ruling stage.")

    st.divider()
    st.caption(f"temperature: {config.TEMPERATURE}")
    st.caption("8 LLM calls per debate (7 local, 1 hosted)")
    st.caption("1 Places call per unique query+location, then cached")

source_labels = {v: k for k, v in SOURCES.items()}
source_choice = st.selectbox("Shortlist source", list(SOURCES.values()))
source_key = source_labels[source_choice]

# --- Dietary constraints ------------------------------------------------
with st.expander("Dietary requirements", expanded=False):
    restriction_labels = {v["label"]: k for k, v in dietary.RESTRICTIONS.items()}
    allergen_labels = {v["label"]: k for k, v in dietary.ALLERGENS.items()}

    chosen_restrictions = st.multiselect(
        "Religious / lifestyle",
        list(restriction_labels),
        help="These are added to the search query, so they change which "
             "restaurants come back.",
    )
    chosen_allergens = st.multiselect(
        "Allergens to avoid",
        list(allergen_labels),
        help="Scanned against listing text. This finds mentions; it cannot "
             "verify a kitchen.",
    )

    if chosen_allergens:
        st.warning(
            "Allergen scanning reads review and description text only. It can "
            "tell you an allergen was **mentioned**, never that a kitchen is "
            "safe — shared fryers and prep surfaces do not appear in reviews. "
            "Call the restaurant before relying on any result here."
        )

constraints = (
    [restriction_labels[l] for l in chosen_restrictions]
    + [allergen_labels[l] for l in chosen_allergens]
)

lat = lng = None
query = "restaurants"
radius_m = 3000
use_cache = True

if source_key == "places_api":
    st.write("**Location**")

    if HAS_GEO:
        col1, col2 = st.columns([1, 3])
        with col1:
            loc = streamlit_geolocation()
        with col2:
            if loc and loc.get("latitude"):
                lat, lng = loc["latitude"], loc["longitude"]
                st.success(f"Using your location: {lat:.4f}, {lng:.4f}")
            else:
                st.info("Click the icon to share your location, "
                        "or enter coordinates manually below.")
    else:
        st.warning("streamlit-geolocation not installed. "
                   "Run: pip install streamlit-geolocation")

    if lat is None:
        manual = st.text_input("Manual coordinates (lat, lng)",
                               placeholder="19.0760, 72.8777")
        if manual and "," in manual:
            try:
                lat, lng = (float(x.strip()) for x in manual.split(",", 1))
                st.caption(f"Parsed: {lat:.4f}, {lng:.4f}")
            except ValueError:
                st.warning("Couldn't parse those coordinates.")

    query = st.text_input(
        "What kind of food?",
        value="restaurants",
        help="locationBias handles the geography, so no city name is needed",
    )

    suffix = dietary.query_suffix(constraints)
    if suffix:
        st.caption(f"Search query will be: `{suffix} {query}`")

    radius_m = st.slider("Search radius (metres)", 500, 10000, 3000, step=500)
    use_cache = st.checkbox(
        "Use cached results",
        value=True,
        help="Uncheck to make a fresh (billed) Places call",
    )

if st.button("Run the debate", type="primary"):
    if source_key == "places_api" and lat is None:
        st.error("Need a location first — share it or enter coordinates manually.")
        st.stop()

    try:
        with st.spinner("Fetching shortlist..."):
            shortlist = get_shortlist(
                source_key,
                query=query,
                lat=lat,
                lng=lng,
                radius_m=radius_m,
                use_cache=use_cache,
                constraints=constraints,
            )

        if not shortlist:
            st.warning("No restaurants found. Try a wider radius, a broader "
                       "query, or fewer constraints.")
            st.stop()

        # --- Dietary triage, before anything else -----------------------
        if constraints:
            st.subheader("Dietary check")
            results = dietary.triage(shortlist, constraints)

            rows = []
            for r in shortlist:
                res = results[r.name]
                row = {"Restaurant": r.name}
                for key in constraints:
                    hit = res.get(key, {})
                    icon = STATUS_ICON.get(hit.get("status"), "❔")
                    ev = ", ".join(hit.get("evidence", []))
                    row[dietary.label(key)] = f"{icon} {ev}" if ev else icon
                rows.append(row)

            st.dataframe(rows, width='stretch', hide_index=True)
            st.caption(
                "✅ the listing mentions it · ⛔ the listing mentions a conflict · "
                "❔ the listing says nothing either way"
            )

            unknown = [r.name for r in shortlist
                       if dietary.worst_status(results[r.name]) == dietary.NO_EVIDENCE]
            if unknown:
                st.info(
                    f"{len(unknown)} of {len(shortlist)} listings say nothing "
                    "about your requirements. That is the normal case — most "
                    "Google listings carry no dietary information — and it is "
                    "not evidence either way."
                )

            blocked = [r.name for r in shortlist
                       if dietary.worst_status(results[r.name]) == dietary.CONTRAINDICATED]
            if blocked:
                st.error(
                    "Conflicts found for: " + ", ".join(blocked) +
                    ". These stay in the debate — the agents argue on their own "
                    "mandates — but the conflict above is the thing to act on."
                )

        thin = [r for r in shortlist
                if "no editorial description" in r.notes and "reviews say" not in r.notes]
        if thin:
            st.info(
                f"{len(thin)} of {len(shortlist)} places have no description or "
                "reviews from Google. Those agents are arguing from price tier "
                "and star rating alone — expect vaguer, more invented reasoning."
            )

        with st.expander(f"Shortlist ({len(shortlist)})", expanded=False):
            for r in shortlist:
                st.markdown(f"- **{r.name}** — {r.notes}")

        # --- Reserved slots, claimed before anything is generated -------
        status_slot = st.empty()
        warning_slot = st.container()
        ruling_slot = st.container()
        positions_slot = st.container()

        st.subheader("Round 1 — Opening arguments")
        opening_slots = {name: st.empty() for name in AGENT_NAMES}
        for name, slot in opening_slots.items():
            slot.info(f"{name} — thinking…")

        st.subheader("Round 2 — Rebuttals")
        rebuttal_slots = {name: st.empty() for name in AGENT_NAMES}
        for name, slot in rebuttal_slots.items():
            slot.caption(f"{name} — waiting for openings")

        download_slot = st.empty()

        notes = []

        def on_progress(msg):
            notes.append(msg)
            status_slot.info(msg)

        def on_result(stage, name, text):
            slots = opening_slots if stage == STAGE_OPENING else rebuttal_slots
            slot = slots.get(name)
            if slot is None:
                return
            with slot.container():
                with st.expander(name, expanded=(stage == STAGE_OPENING)):
                    st.markdown(text)

        result = run_debate(shortlist, progress=on_progress, on_result=on_result)
        status_slot.empty()

        with warning_slot:
            for msg in notes:
                low = msg.lower()
                if "failed" in low or "no verdict" in low:
                    st.warning(msg)

        with ruling_slot:
            if result.ruling:
                st.subheader("Ruling")
                st.markdown(result.ruling)
                st.caption(f"judged by {result.judge_model}")
                if constraints:
                    st.caption(
                        "The judge rules on craft, cost and nutrition — not on "
                        "your dietary requirements. Check those against the "
                        "table above."
                    )
            elif config.JUDGE_MODEL:
                st.error(
                    f"Judge ({config.JUDGE_MODEL}) returned nothing. Check the "
                    "warning above, or the terminal for [retry] and [info] lines."
                )

        with positions_slot:
            st.subheader("Where they landed")
            st.code(result.summary, language=None)

        download_slot.download_button(
            "Download transcript",
            data=result.as_markdown(),
            file_name="debate_transcript.md",
            mime="text/markdown",
        )

    except Exception as e:
        st.error(f"Something went wrong: {e}")
        st.exception(e)