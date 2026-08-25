"""
LEGACY: single-call version. All three personas simulated inside one prompt.

Kept as a cheap comparison mode — useful for seeing how much the multi-call
architecture in debate.py actually buys you, and for hosted providers where
7 calls would burn through a free tier.

Usage:
    from prompts.agent_debate import build_prompt
    result = call_llm(build_prompt(shortlist))

Note: needs a higher MAX_TOKENS than the multi-call flow (~2500), since one
response has to contain all three personas plus the synthesis.
"""

PERSONA_DEBATE_PROMPT = """You are running a 3-persona restaurant debate to help someone pick where to eat.

Here is the shortlist:
{shortlist}

Run this as three distinct personas, each arguing independently:

1. FOODIE AGENT — argues for the most interesting/authentic food. Ignores price entirely.
2. BUDGET AGENT — argues for best value. Explicitly flags anything overpriced.
3. HEALTH AGENT — flags heavy/salty/fried-heavy menus. Favors lighter options.

For each persona, give:
- Their pick from the shortlist
- 1-2 sentence reasoning

Then write a SYNTHESIS section:
- Note the vote split (e.g. "2-1 for X")
- State the final recommendation
- Mention the strongest objection raised, and whether it's easy to work around

Return as clean markdown, not JSON."""


def build_prompt(shortlist) -> str:
    formatted = "\n".join(f"- {r.name}: {r.notes}" for r in shortlist)
    return PERSONA_DEBATE_PROMPT.format(shortlist=formatted)