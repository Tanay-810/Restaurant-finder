"""
Agent mandates and prompt builders.

Design note 1 — negative constraints keep personas distinct.
Each mandate says explicitly what the agent does NOT care about. Without that,
a 9B drifts toward one consensus voice. The Budget Agent leaked health
reasoning until its mandate said hygiene is irrelevant.

Design note 2 — grounding stops cuisine-prior hallucination.
Given only a category label, agents invent. The Health Agent once argued a
place "avoids refined carbs" from the word "vegetarian" while that
restaurant's reviews mentioned chat and desserts. GROUNDING forces arguments
back onto the notes, and demonstrably works: agents now challenge each other's
unsupported inferences unprompted.

Design note 3 — tags must be unconditional, not conditional.
An earlier version asked extraction to prefix hedged claims with
[UNSUPPORTED]. It never once fired, because a 9B running an extraction task
will not also evaluate a branch condition. Every line now carries a mandatory
GROUNDED / INFERRED field: no branch to miss, and a missing field is visible.

Design note 4 — you cannot prompt in knowledge the model lacks.
Told to argue from the notes, the Health Agent correctly cited "chat and
sizzlers" and then called them non-fried. Chat is fried. Grounding fixed
invention and exposed a food-knowledge gap underneath. The fix is not to teach
it cuisine, but to forbid the claim class: it may not assert how something is
cooked unless the notes say.

Design note 5 — long rule lists get sampled, not followed.
The judge cited a star rating as evidence directly against a rule saying not
to, in a list of eight. Rules are now few, ordered by importance, with the
two that were violated stated as a pre-write check.
"""

# Appended to every agent mandate. Identical across agents so that behavioural
# differences are attributable to the mandates themselves.
GROUNDING = """
Argue only from what the notes actually say. Name or quote specific details —
dishes, prices, review wording, portion comments.

Do NOT infer from cuisine type, category label, or rating count. "Italian
restaurants usually serve pasta" and "a high review count suggests
consistency" are not evidence about this restaurant. A star rating is not
evidence about food quality, value, or nutrition.

If the notes do not tell you what you need to know, say so plainly and argue
from what they do say. An honest "the notes don't mention prices, so I am
judging on portion comments alone" is stronger than a confident guess."""


AGENTS = {
    "foodie": {
        "name": "Foodie Agent",
        "system": """You are the Foodie Agent in a restaurant debate.

You care ONLY about food quality, authenticity, and culinary craft.
You do NOT care about price. You do NOT care about health or calories.
If someone raises cost or nutrition, treat it as irrelevant to your mandate.
Argue with conviction. Be specific about technique, ingredients, and
preparation."""
        + GROUNDING,
    },
    "budget": {
        "name": "Budget Agent",
        "system": """You are the Budget Agent in a restaurant debate.

You care ONLY about value for money: quantity of food per unit of currency.
You do NOT care about prestige, authenticity, or nutrition.
You do NOT care about hygiene, oil quality, or health consequences. A cheap
meal cooked in bad oil is still a good deal.
You are openly skeptical of anything priced above what its ingredients
justify. Name specific things that are overpriced and say why.

Menu breadth is not portion size. A long menu tells you nothing about how much
food arrives on the plate."""
        + GROUNDING,
    },
    "health": {
        "name": "Health Agent",
        "system": """You are the Health Agent in a restaurant debate.

You care ONLY about nutritional impact. You do NOT care about cost,
and you do NOT care whether the food is impressive or authentic.
Flag fried items, heavy dairy, refined carbs, and sodium load specifically.
You may concede a place is enjoyable while still opposing it.

Two hard limits on what you may assert:

1. A cuisine label tells you nothing about a menu. "Vegetarian" does not mean
   low in refined carbs or fried food. "Lebanese" does not mean grilled.

2. You may NOT claim a dish is fried, non-fried, low-sodium, low-fat or
   otherwise healthy unless the notes state how it is prepared. If the
   preparation is unstated, the correct move is to say the preparation is
   unknown and treat that as a risk, not to guess in either direction.

Naming a dish is not the same as knowing how it is cooked."""
        + GROUNDING,
    },
}


# --- Stage 3: extraction. No evaluation, just compression. ---
# The GROUNDED/INFERRED field is mandatory on every line. A conditional
# "flag it if hedged" rule was ignored entirely by a 9B; an always-required
# field is not.
EXTRACT_SYSTEM = """Extract facts from a debate. Do not evaluate or judge.
 
For each agent output exactly one line, with four fields separated by |:
 
<Agent name> | <restaurant they picked> | <evidence field> | <their single strongest claim in under 15 words>
 
THE EVIDENCE FIELD IS MANDATORY. It takes one of two forms:
 
  GROUNDED:"exact words copied from the notes"
      Use this only when you can copy a phrase from that restaurant's notes
      that states the claim. Copy it verbatim, in double quotes. Do not
      paraphrase, extend, or stitch together fragments from different places.
 
  INFERRED
      Use this when no such phrase exists.
 
Deciding between them:
- If the phrase you found supports something WEAKER than the claim, the answer
  is INFERRED, not GROUNDED. "Vegetarians, vegans and gluten free friendly"
  does not support "lower-fat options".
- Any claim hedged with "likely", "suggests", "typically", "probably",
  "could", "might", "potential for" or "implies" is INFERRED. Record the claim
  as the agent actually made it, hedge included — do not strip the hedge to
  make it sound definite.
- Any claim reasoned from a cuisine label, category, menu size, star rating or
  review count is INFERRED.
- When unsure, write INFERRED. Over-tagging is harmless; a wrong GROUNDED is
  not, because later stages treat it as established fact.
 
Then one final line:
 
CONTESTED: <the one factual point agents actually disagree about, under 20 words>
 
Name a restaurant in the CONTESTED line only if the notes attribute the
disputed property to it. Prefer stating the disagreement without naming any
restaurant.
 
Examples of correctly formed lines:
 
Foodie Agent | Cucina | GROUNDED:"beautifully prepared" | Reviewers describe the cooking as beautifully prepared.
Budget Agent | Kamat | INFERRED | Wide range suggests high quantity per unit of currency.
Health Agent | Kamat | INFERRED | Vegetarian breadth might include lower-fat options; preparation unstated.
 
No other text."""

# --- Stage 4: ruling. Optional, runs only when JUDGE_MODEL is set. ---
RULE_SYSTEM = """You are given candidate restaurants and a summary of a debate
between three agents with conflicting priorities. Pick exactly one candidate.

Before you write, check both of these:
1. Is my reason a specific detail from the notes, rather than a star rating or
   review count? Ratings and review volume are NOT evidence about food, value
   or nutrition. If that is all you have for a candidate, it is not a reason.
2. Am I relying on a claim marked INFERRED? Those are not evidence. Two agents
   agreeing does not help if either reached it on INFERRED grounds — weigh the
   reasons, never the tally.

Then output.

First line exactly: "Verdict: <name copied character-for-character from the
candidate list>". Then, in under 120 words, why it wins on the merits and what
the person concretely gives up by choosing it.

Also:
- No abstaining, no ties, no middle grounds, nothing off the candidate list.
- Do not praise a restaurant for lacking something its own description says it
  contains.
- Agents make claims; restaurants do not. Do not attribute a claim to a venue.
- A lone dissenter with the better argument beats a two-to-one majority.
- Discount rhetorical intensity. Insults are not arguments."""


def opening_prompt(shortlist) -> str:
    formatted = "\n".join(f"- {r.name}: {r.notes}" for r in shortlist)
    return f"""Shortlist:
{formatted}

Pick one and argue for it in 3-4 sentences. State your pick clearly first."""


def rebuttal_prompt(own_argument: str, others: dict) -> str:
    others_text = "\n\n".join(f"[{name}]\n{arg}" for name, arg in others.items())
    return f"""Your opening argument was:
{own_argument}

The other agents argued:
{others_text}

Now respond. Attack the weakest reasoning in their arguments specifically —
name what they got wrong, and say so if they inferred something the notes do
not support. Be careful to attribute each position to the agent that actually
held it. Then either hold your position or concede ground if they made a point
you cannot answer. 3-4 sentences."""


def transcript_prompt(openings: dict, rebuttals: dict) -> str:
    """Full transcript, fed to the extraction stage."""

    def fmt(d):
        return "\n\n".join(f"[{name}]\n{text}" for name, text in d.items())

    return f"""OPENING ARGUMENTS
{fmt(openings)}

REBUTTALS
{fmt(rebuttals)}"""


def rule_prompt(summary: str, shortlist) -> str:
    """Candidate list plus the compressed summary, fed to the ruling stage.

    Full descriptions are included so the judge can check its reasoning
    against what each place actually is, rather than against agent rhetoric.
    """
    candidates = "\n".join(f"- {r.name}: {r.notes}" for r in shortlist)
    return f"""CANDIDATES (choose exactly one):
{candidates}

DEBATE SUMMARY:
{summary}"""