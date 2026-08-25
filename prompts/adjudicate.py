"""
Ruling prompt for the judge model.

This file once held an extraction prompt too. It was removed: the judge model
reasons unconditionally, and asked to transcribe a debate into four table
lines it deliberated past its entire token budget without emitting a table.
Extraction now runs on the local model via EXTRACT_SYSTEM in debate_agents.py,
which does the same job in ~300 tokens because it does not stop to
interrogate the task.

What remains is the one stage where deliberation is an asset: weighing three
grounded claims against three sets of drawbacks and picking one. The local
model cannot do this — its verdicts contradicted the shortlist — and the
judge model does it well, because the input is a small table rather than six
paragraphs.

History of the adjudication design, since the shape is not obvious:

v1  9B extraction + 9B ruling. Ruling contradicted the shortlist
    ("Verdict: Rendered fat"), so the ruling was dropped entirely.
v2  9B extraction + 550B ruling. Worked. Failures lived in the seam: the 9B
    stripped hedges and mis-tagged claims, and the 550B inherited them as
    fact. Fixed by requiring quoted evidence in the table.
v3  550B doing both in one call. Removed the seam, but could not finish
    inside 8000 tokens.
v4  550B doing both in two calls. Extraction still never completed.
v5  (this) 9B extraction + 550B ruling, with quoted evidence. Back to v2's
    shape, with the seam closed by the evidence requirement rather than by
    moving the work.
"""

RULE_JUDGE_SYSTEM = """You are given candidate restaurants and a table of three
agents' positions. Pick exactly one candidate.

You are ruling for a diner with no stated preference among craft, cost and
nutrition. Do not try to work out whose mandate matters most — none does. Your
question is narrower: whose case is best supported by grounded evidence, given
that every candidate's drawbacks are also on the record.

Do not enumerate the candidates before deciding. Do not restate the table.
Find the strongest grounded claim, and write the verdict.

First line exactly: Verdict: <name copied character-for-character from the
candidate list>

Then under 120 words: why it wins on the merits, and what the person
concretely gives up.

Weighing rules:
- INFERRED claims are not evidence. Neither are star ratings or review counts.
- Check each GROUNDED quote against its claim. If the quote supports something
  weaker, treat the claim as INFERRED regardless of the label.
- Two agents agreeing is not corroboration if either got there on INFERRED
  grounds. Weigh reasons, never the tally.
- Do not praise a restaurant for lacking something its own notes say it has.
- No abstaining, no ties, no middle grounds, nothing off the candidate list.

If no candidate is well supported, still pick one and say the evidence is thin."""


def rule_judge_prompt(summary: str, shortlist) -> str:
    """Positions table plus notes.

    The notes are included so the judge can check a quoted phrase against what
    the restaurant actually is, without re-reading the full transcript.
    """
    candidates = "\n".join(f"- {r.name}: {r.notes}" for r in shortlist)

    return f"""CANDIDATES (choose exactly one):
{candidates}

AGENT POSITIONS:
{summary}"""