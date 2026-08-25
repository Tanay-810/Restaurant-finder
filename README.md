# Restaurant Debate

Three AI agents with deliberately incompatible mandates argue over a shortlist
of restaurants, rebut each other, and a separate judge model rules on what
they surfaced.

It is a working restaurant picker. It is also a testbed for a question that
turned out to be more interesting than the food: **which stages of a
multi-agent pipeline actually need a large model, and which are made worse by
one?**

---

## What it does

```
location ──▶ Google Places ──▶ dietary triage ──▶ debate ──▶ ruling
             (1 call, cached)   (regex scan)      (7 local)   (1 hosted)
```

1. **Fetch** up to five restaurants near you, with review snippets, from
   Google Places. One billed call per unique query + location, then cached.
2. **Triage** them against religious/lifestyle restrictions and allergens.
   This is a *report*, not a filter — see [Dietary constraints](#dietary-constraints).
3. **Debate.** Three agents each argue for one restaurant from their own
   mandate, then each reads the others' arguments and attacks the weakest
   reasoning.
4. **Extract** the positions into a table, with a quoted evidence phrase for
   every claim.
5. **Rule.** A larger model reads the table and picks one, saying what you
   give up by taking it.

Total: 8 model calls, 7 of them local and free.

---

## The agents

Each mandate states what the agent **does not** care about. That negative
constraint is what keeps them distinct — without it, a small model drifts
toward one reasonable-sounding consensus voice.

| Agent | Cares only about | Explicitly ignores |
|---|---|---|
| **Foodie** | Craft, authenticity, technique | Price, health, calories |
| **Budget** | Quantity of food per unit of currency | Prestige, nutrition, hygiene, oil quality |
| **Health** | Nutritional impact | Cost, whether the food is impressive |

Every mandate also carries a shared **grounding** block: argue only from the
notes, do not infer from cuisine labels or star ratings, and say so plainly
when the notes do not tell you what you need to know.

---

## Setup

### Requirements

- Python 3.11+
- [Ollama](https://ollama.com) with a local model (default `qwen3.5:9b`)
- An OpenRouter API key, for the ruling stage (optional — see below)
- A Google Cloud project with **Places API (New)** enabled, for real
  restaurant data (optional — a sample shortlist works without it)

### Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then fill it in
```

### Start Ollama

```bash
ollama list                          # confirm your exact model tag
OLLAMA_NUM_PARALLEL=3 ollama serve   # 3 slots so the agents run concurrently
```

If port 11434 is already in use, the desktop app is serving — quit it from the
menu bar first, or the parallel slots will not apply.

### Configure `.env`

```bash
# --- Agents (local, free) ---
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3.5:9b
LLM_MAX_TOKENS=400
LLM_EXTRACT_MAX_TOKENS=300
LLM_REASONING_EFFORT=none       # REQUIRED for Qwen3.x — see Gotchas
LLM_TEMPERATURE=0               # 0 makes prompt changes measurable
LLM_MAX_WORKERS=3

# --- Judge (hosted, ruling only) ---
JUDGE_BASE_URL=https://openrouter.ai/api/v1
JUDGE_API_KEY=sk-or-v1-...
JUDGE_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
JUDGE_REASONING_EFFORT=
LLM_RULE_MAX_TOKENS=6000

# --- Google Places (optional) ---
GOOGLE_PLACES_API_KEY=

# --- TLS (only on intercepting networks — see Gotchas) ---
SSL_CA_BUNDLE=
```

Leave `JUDGE_MODEL` blank and the pipeline runs entirely locally, producing
the positions table with no verdict.

### Run

```bash
streamlit run streamlit_app.py                          # web UI
python main.py                                          # console
python main.py --shortlist examples/hard_shortlist.json # a specific test set
```

---

## Model routing, and why

The central finding of this project:

> **Judgment goes to the big model. Everything else goes to the small one.**
> Not because the tasks are hard or easy, but because deliberation is an asset
> for weighing evidence and a liability for mechanical compliance.

| Stage | Model | Why |
|---|---|---|
| Openings | 9B local | Holding a distinct voice for four sentences. Works well once mandates carry negative constraints. |
| Rebuttals | 9B local | Same. Produced the best output in the project — agents catching each other's unsupported inferences. |
| Extraction | 9B local | Read six paragraphs, emit four lines, stop. ~300 tokens, reliably. |
| Ruling | 550B hosted | Weighing three grounded claims against three sets of drawbacks. The 9B cannot do this. |

### Why extraction is *not* on the big model

It was tried, three ways, and failed all three:

- Merged with the ruling in one call → ran past 8000 tokens without finishing.
- As its own call → spent 2500 tokens deliberating over whether a
  disagreement counted as "factual" and emitted no table at all.
- Another run produced one correct line, then wrote *"Wait, the evidence field
  should be..."* and second-guessed itself until the budget ran out.

The 550B reasons unconditionally. That is exactly what you want when the
answer requires judgment, and exactly what you do not want when the correct
behaviour is "don't think, just transcribe."

### Why the ruling is *not* on the small model

Its verdicts contradicted the input. On one run it returned **"Verdict:
Rendered fat"** — an ingredient, not a restaurant, grabbed as the most salient
noun phrase in the summary. On another it praised a restaurant for avoiding
oxidised lipids when that restaurant's own description said it used cream and
rendered fat in nearly every dish.

---

## Findings

Everything below came from a measurement, at `temperature=0`, changing one
variable at a time. That determinism is what made the pipeline debuggable —
without it, every prompt change is uninterpretable.

**Mandates bind, but only when precise.** The Budget Agent kept rejecting a
cheap restaurant for reused oil — health reasoning from an agent told to
ignore health. Adding *"you do not care about hygiene or oil quality; a cheap
meal cooked in bad oil is still a good deal"* fixed it immediately.

**Separate contexts stop personas blurring.** The first version simulated all
three agents inside one prompt. They converged on a single voice. Giving each
its own call with its own system prompt fixed it — an agent cannot blur into
the others when it cannot see them.

**Rebuttals are where the value is.** An agent defending a position against a
specific named objection reasons far better than one writing a standalone
paragraph. Round 2 is consistently sharper than Round 1.

**Grounding stops hallucination and exposes what is underneath.** The Health
Agent once argued a place "avoids refined carbs" from the word *vegetarian*,
while that restaurant's reviews mentioned chat and desserts. Forcing arguments
back onto the notes fixed the invention — and revealed a food-knowledge gap
underneath, when it then cited chat and sizzlers as "non-fried items." You
cannot prompt in knowledge the model lacks; the fix was to forbid the claim
class instead.

**Conditional formatting rules do not fire.** An instruction to prefix hedged
claims with `[UNSUPPORTED]` was ignored every single time — a 9B running
extraction will not also evaluate a branch condition. Replacing it with a
*mandatory* field on every line worked immediately.

**Certification without evidence gets abused.** Once tagging worked, the
extractor tagged a hedged claim `GROUNDED` — stripping *"suggests potential
for"* and asserting the result flat. Since the judge trusts the tag, a
mis-tag was worse than no tag: it made the 9B authoritative over the 550B. The
fix was requiring the supporting quote, so the extractor cannot certify a
claim merely by asserting it.

**Judges count votes unless stopped.** Early rulings tracked the loudest agent
and echoed its phrasing. One verdict flipped on a *formatting* instruction,
which is a strong signal it was never tracking argument quality at all.

---

## Dietary constraints

Two categories, treated differently on purpose.

**Religious and lifestyle restrictions** are steered at the search. Places
text search responds well to `halal`, `vegan`, `gluten free`, and this is the
only step that actually changes which restaurants you see.

**Exclusions cannot be searched for.** Text search has no negation — sending
`no beef` matched the word "beef" and returned a shortlist of steakhouses.
Those constraints are scan-only.

**Allergens are reported, never certified.** Every result is one of:

| | meaning |
|---|---|
| ✅ | the listing mentions it |
| ⛔ | the listing mentions a conflict |
| ❔ | the listing says nothing either way |

❔ is the common case and is **not** a pass. Nothing in review text tells you
whether a kitchen shares fryers, uses the same prep surfaces, or trains staff
on cross-contamination. A restaurant can advertise a gluten-free menu and
still put a coeliac in hospital. The ⛔ state is genuinely useful — a Lebanese
place whose reviews mention hummus is worth skipping if you react to sesame —
but the only reliable step is calling the restaurant, and for anaphylaxis the
answer has to come from the kitchen.

The scanner reads the restaurant **name** as well as the notes, because most
listings have nothing else. `BUKHARI MADINA KABAB` is obviously not
vegetarian, and Google returned no description and no reviews for it.

Patterns are deliberately loose. A real review spelled hummus *"humaas"*.
Over-flagging costs one phone call; a miss costs considerably more.

---

## Project structure

```
Restaurant-finder/
├── .env                     # keys and tuning (gitignored)
├── requirements.txt
│
├── config.py                # every provider-specific value; nothing else reads env
├── models.py                # Restaurant, DebateResult
├── dietary.py               # constraint tables, query steering, evidence scanning
├── shortlist.py             # the only billed external call, with caching
├── router.py                # single source of truth for shortlist selection
├── llm_client.py            # one chat completion, two providers, retries
├── debate.py                # 4-stage orchestration, parallel agents
├── output.py                # console formatting
│
├── main.py                  # console entry point
├── streamlit_app.py         # web entry point
│
├── prompts/
│   ├── debate_agents.py     # mandates, grounding, extraction prompt
│   └── adjudicate.py        # ruling prompt (judge model)
│
├── examples/
│   ├── sample_shortlist.json
│   ├── hard_shortlist.json      # each option strong on two axes, weak on one
│   ├── split_shortlist.json     # forces a 1-1-1 split, no majority to follow
│   ├── duplicate_shortlist.json # near-identical pair plus a decoy
│   └── no_good_options.json     # everything is bad; tests whether agents concede
│
└── .cache/                  # gitignored; one file per unique Places query
```

### Test shortlists

`examples/` contains hand-built shortlists that probe specific failure modes.
`split_shortlist.json` is the most useful: each agent has exactly one obvious
champion and no second choice, plus a mediocre fourth option nobody argues
for. If the judge picks the compromise, it is dodging rather than weighing.

---

## Gotchas

Each of these cost real debugging time.

**Qwen3.x reasons by default and will return empty content.** It spent 950
tokens thinking and 0 answering. The reasoning arrives in a separate
`reasoning_content` field, so a regex stripping `<think>` tags does nothing.
Fix: `LLM_REASONING_EFFORT=none`, which Ollama's OpenAI shim honours.

**Not every provider honours reasoning parameters.** OpenRouter's
`{"reasoning": {"exclude": true}}` is ignored on some routes; the chain of
thought comes back in `content` regardless. `debate.py` strips it by anchoring
on the expected output shape rather than trusting the flag.

**Reasoning tokens count against `max_tokens`.** Every truncation in this
project traced back to this. If output is empty or cut off, the budget went to
invisible thinking.

**`choices` can be `None`.** A truncated provider response makes
`response.choices[0]` raise `TypeError`, which escapes the retry handlers and
surfaces as an opaque error. `llm_client.py` guards every attribute access.

**TLS-intercepting proxies break Python but not curl.** On a corporate network
(Zscaler and similar), traffic is re-signed with a root that lives in the OS
keychain but not in `certifi`. `curl` works, `pip` and `httpx` fail with
`CERTIFICATE_VERIFY_FAILED`. Fix:

```bash
security find-certificate -a -p /System/Library/Keychains/SystemRootCertificates.keychain > ~/mac-roots.pem
security find-certificate -a -p /Library/Keychains/System.keychain >> ~/mac-roots.pem
```

then set `SSL_CA_BUNDLE` to that path. Diagnose with:

```bash
openssl s_client -connect openrouter.ai:443 -servername openrouter.ai </dev/null 2>/dev/null | grep issuer
```

A corporate name in the issuer confirms interception.

**Streamlit reads `.env` once at import.** Editing it requires a full restart
(Ctrl+C), not a hot reload.

**Streamlit's API is not thread-safe.** Agent results stream in via
`as_completed` consumed in the *calling* thread, so the UI callback never
fires from a worker.

**The ruling is generated last but displayed first.** Streamlit containers
claim their position when created, not when written, so a placeholder is
reserved above the agent sections and filled at the end.

---

## Known limitations

**Real Places data is much thinner than test shortlists.** Most listings have
no editorial description — you get a category, a price tier, and a star
rating. Review snippets help enormously, which is why they are in the field
mask, but plenty of places have nothing quotable. When that happens the agents
argue about review counts instead of food, and the debate is worth little.

**`places.reviews` is on Google's most expensive pricing tier.** Caching keeps
volume trivial, but check the pricing page rather than assuming.

**The judge does not account for dietary constraints.** It rules on craft,
cost and nutrition. Dietary fitness is a separate axis, shown in its own table
above the verdict, deliberately not folded into it.

**A strictly grounded Health Agent has very little to say.** Google reviews
almost never state cooking methods, so once it is forbidden from guessing, it
frequently concludes it cannot assess anything. That is honest, and close to
useless. It is a limit of the data source rather than a bug.

---

## Extending it

The architecture is not about restaurants. Swap `prompts/debate_agents.py` and
the same pipeline handles any decision where the interesting part is
stakeholders wanting incompatible things:

- **Code review** — security vs. performance vs. readability
- **Contract review** — plain-language vs. risk-flagging vs. negotiation
- **Content critique** — SEO vs. brand voice vs. fact-checking

Keep the shape: contrastive mandates that each name what the agent ignores, a
rebuttal round, extraction with quoted evidence, and a ruling on a model large
enough to weigh it. Keep `temperature=0` while tuning, or you will not be able
to tell your changes from the sampling.