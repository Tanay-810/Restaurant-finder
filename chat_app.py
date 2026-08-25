"""
Chat frontend.

    streamlit run chat_app.py

Flow: every user message goes to the triage orchestrator first. It fills three
slots — cuisine, diet, distance — and returns structured JSON. Only when all
three are filled does the debate run.

History is kept in the shape:

    [{"user_Query": "...", "Bot response": "..."}, ...]

and passed to the orchestrator on every call, so context survives across
turns. Location comes from the browser, not the conversation, because asking
someone to type coordinates into a chat is worse than a button.

The form UI in streamlit_app.py still works and shares all the same modules.
"""

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

import config
import dietary
import orchestrator
from debate import STAGE_OPENING, STAGE_REBUTTAL, run_debate
from router import get_shortlist

try:
    from streamlit_geolocation import streamlit_geolocation
    HAS_GEO = True
except ImportError:
    HAS_GEO = False

STATUS_ICON = {
    dietary.CONFIRMED: "✅",
    dietary.CONTRAINDICATED: "⛔",
    dietary.NO_EVIDENCE: "❔",
}

st.set_page_config(page_title="Restaurant Debate", page_icon="🍽️")
st.title("🍽️ Restaurant Debate")

# --- Session state ------------------------------------------------------
# `history` is the exact structure passed to the orchestrator.
# `messages` is what gets rendered, which includes rich blocks history omits.
if "history" not in st.session_state:
    st.session_state.history = []
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant",
         "content": "Hi — what are you in the mood for? Tell me the kind of "
                    "food, any dietary preference, and how far you'll travel."}
    ]
if "slots" not in st.session_state:
    st.session_state.slots = {}
if "location" not in st.session_state:
    st.session_state.location = None

# --- Sidebar ------------------------------------------------------------
with st.sidebar:
    st.subheader("Location")
    if HAS_GEO:
        loc = streamlit_geolocation()
        if loc and loc.get("latitude"):
            st.session_state.location = (loc["latitude"], loc["longitude"])
    else:
        st.caption("streamlit-geolocation not installed")

    if st.session_state.location:
        lat, lng = st.session_state.location
        st.success(f"{lat:.4f}, {lng:.4f}")
    else:
        manual = st.text_input("Or enter coordinates", placeholder="19.0760, 72.8777")
        if manual and "," in manual:
            try:
                st.session_state.location = tuple(
                    float(x.strip()) for x in manual.split(",", 1)
                )
                st.rerun()
            except ValueError:
                st.warning("Couldn't parse those.")

    st.divider()
    st.subheader("What I have so far")
    for slot in orchestrator.SLOTS:
        val = st.session_state.slots.get(slot)
        st.caption(f"{'✅' if val else '❔'} **{slot}**: {val or '—'}")

    st.divider()
    st.caption(f"agents: {config.MODEL}")
    st.caption(f"judge: {config.JUDGE_MODEL or 'not configured'}")

    if st.button("Start over"):
        for key in ("history", "messages", "slots"):
            st.session_state.pop(key, None)
        st.rerun()


def render(msg):
    """Render one stored message. Rich blocks carry a `kind`."""
    kind = msg.get("kind", "text")

    if kind == "text":
        st.markdown(msg["content"])

    elif kind == "shortlist":
        with st.expander(f"Shortlist ({len(msg['rows'])})", expanded=False):
            for name, notes in msg["rows"]:
                st.markdown(f"- **{name}** — {notes}")

    elif kind == "dietary":
        st.dataframe(msg["rows"], width="stretch", hide_index=True)
        st.caption("✅ mentioned · ⛔ conflict · ❔ nothing either way")
        if msg.get("note"):
            st.info(msg["note"])

    elif kind == "ruling":
        st.markdown(msg["content"])
        st.caption(f"judged by {msg['model']}")

    elif kind == "rounds":
        st.markdown("**Round 1 — Opening arguments**")
        for name, text in msg["openings"].items():
            with st.expander(name, expanded=False):
                st.markdown(text)
        st.markdown("**Round 2 — Rebuttals**")
        for name, text in msg["rebuttals"].items():
            with st.expander(name, expanded=False):
                st.markdown(text)

    elif kind == "positions":
        with st.expander("Where they landed", expanded=False):
            st.code(msg["content"], language=None)


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        render(msg)


def say(content, **extra):
    """Append an assistant message and render it immediately."""
    msg = {"role": "assistant", "content": content, **extra}
    st.session_state.messages.append(msg)
    render(msg)


# --- Turn handling ------------------------------------------------------
if prompt := st.chat_input("Tell me what you're after..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("…"):
            try:
                result = orchestrator.triage(
                    st.session_state.history,
                    prompt,
                    st.session_state.slots,
                )
            except Exception as e:
                st.error(f"Triage failed: {e}")
                st.stop()

        st.session_state.slots = {s: result.get(s) for s in orchestrator.SLOTS}

        # --- Incomplete: ask for one missing slot and stop ---------------
        if not result["complete"]:
            question = result["question"]
            say(question)
            st.session_state.history.append(
                {"user_Query": prompt, "Bot response": question}
            )
            st.stop()

        # --- Complete: acknowledge, then run the pipeline ----------------
        say(result["reply"])
        st.session_state.history.append(
            {"user_Query": prompt, "Bot response": result["reply"]}
        )

        if not st.session_state.location:
            say("I need your location before I can search — share it from the "
                "sidebar, or paste coordinates there.")
            st.stop()

        lat, lng = st.session_state.location
        query = orchestrator.to_query(result["cuisine"])
        radius = orchestrator.to_radius_m(result["distance"])
        constraints = orchestrator.to_constraints(result["diet"])

        st.caption(f"Searching: `{query}` · {radius}m"
                   + (f" · {', '.join(dietary.label(c) for c in constraints)}"
                      if constraints else ""))

        # --- Fetch -------------------------------------------------------
        with st.spinner("Finding places nearby..."):
            try:
                shortlist = get_shortlist(
                    "places_api",
                    query=query,
                    lat=lat,
                    lng=lng,
                    radius_m=radius,
                    use_cache=True,
                    constraints=constraints,
                )
            except Exception as e:
                say(f"Couldn't fetch restaurants: {e}")
                st.stop()

        if not shortlist:
            say("Nothing came back for that. Want to try a wider radius or a "
                "different kind of food?")
            st.stop()

        say(f"Found {len(shortlist)} places. Sending them to the agents.",
            kind="shortlist",
            rows=[(r.name, r.notes) for r in shortlist])

        # --- Dietary triage ----------------------------------------------
        if constraints:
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

            blocked = [r.name for r in shortlist
                       if dietary.worst_status(results[r.name])
                       == dietary.CONTRAINDICATED]
            note = None
            if blocked:
                note = ("Conflicts found for: " + ", ".join(blocked) +
                        ". They stay in the debate, but that's the thing to act on.")
            elif any(dietary.worst_status(results[r.name]) == dietary.NO_EVIDENCE
                     for r in shortlist):
                note = ("Most listings say nothing about dietary requirements. "
                        "That's normal, and it isn't evidence either way.")

            say("Dietary check:", kind="dietary", rows=rows, note=note)

        # --- Debate -------------------------------------------------------
        status = st.empty()
        result_obj = run_debate(
            shortlist,
            progress=lambda m: status.info(m),
            on_result=None,
        )
        status.empty()

        if result_obj.ruling:
            say(result_obj.ruling, kind="ruling", model=result_obj.judge_model)
            if constraints:
                st.caption("The judge rules on craft, cost and nutrition — not "
                           "on your dietary requirements.")
        else:
            say("The agents argued it out, but the judge didn't return a "
                "verdict. Their positions are below.")

        say(result_obj.summary, kind="positions")
        say("", kind="rounds",
            openings=result_obj.openings,
            rebuttals=result_obj.rebuttals)

        # Record the outcome so the next turn has context for follow-ups.
        verdict = (result_obj.ruling or result_obj.summary).splitlines()[0]
        st.session_state.history.append(
            {"user_Query": "(ran the debate)", "Bot response": verdict}
        )

        say("Want me to try something else — different food, wider area?")