"""
Debate orchestration.

Stage 1: each agent argues from the shortlist alone, in its own clean context.
Stage 2: each agent sees the others' arguments and attacks the weakest reasoning.
Stage 3: extraction — positions table, LOCAL model.
Stage 4: ruling — verdict from that table, JUDGE model.

Why extraction is local and only the ruling is hosted:

The judge model reasons unconditionally, and that is an asset for weighing
evidence and a liability for mechanical transcription. Asked to extract a
four-line table, it spent 2500 tokens deliberating over whether a
disagreement counted as "factual" and emitted no table at all. In another run
it produced one correct line, then wrote "Wait, the evidence field should
be..." and second-guessed itself until the budget ran out. Merging extraction
and ruling into one judge call failed the same way at 8000 tokens.

The local 9B does the same extraction in ~300 tokens, reliably, because it
does not stop to interrogate the task. It cannot, however, rule: its verdicts
contradicted the shortlist ("Verdict: Rendered fat" on one run, praising a
cream-heavy restaurant for avoiding oxidised lipids on another).

So: judgment goes to the big model, everything else to the small one. That is
one hosted call out of eight.

Results stream out as they land via on_result, fired from the calling thread.

LLM calls: 8 with a judge (3 + 3 + 1 + 1), 7 without.
Billed external calls: unchanged — the Places fetch happens once, before any
of this, in router.get_shortlist().
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from llm_client import call_llm
from models import DebateResult
from prompts.adjudicate import RULE_JUDGE_SYSTEM, rule_judge_prompt
from prompts.debate_agents import (
    AGENTS,
    EXTRACT_SYSTEM,
    opening_prompt,
    rebuttal_prompt,
    transcript_prompt,
)

STAGE_OPENING = "opening"
STAGE_REBUTTAL = "rebuttal"


def _strip_preamble(text: str) -> str:
    """Drop any reasoning that precedes the verdict line.

    Provider-side reasoning exclusion is not honoured on every route, so a
    chain of thought can arrive in content. Anchor on the verdict.
    """
    if not text:
        return text

    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("verdict:"):
            return "\n".join(lines[i:]).strip()
    return text.strip()


def _run_agents(stage, make_call, note, on_result):
    """Run all agents concurrently, emitting each result as it completes.

    as_completed is consumed in the caller's thread, so on_result never fires
    from a worker — Streamlit's API is not safe to call from worker threads.
    """
    workers = min(config.MAX_WORKERS, len(AGENTS))
    out = {}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(make_call, key): key for key in AGENTS}

        for future in as_completed(futures):
            key = futures[future]
            name = AGENTS[key]["name"]
            try:
                text = future.result()
            except Exception as e:
                text = f"_{type(e).__name__}: {e}_"
                note(f"{name} failed during {stage}: {e}")

            out[name] = text
            if on_result:
                on_result(stage, name, text)

    # Re-key in declared order so downstream output is stable regardless of
    # which agent happened to finish first.
    return {AGENTS[k]["name"]: out[AGENTS[k]["name"]] for k in AGENTS}


def run_debate(shortlist, progress=None, on_result=None) -> DebateResult:
    """Run the full debate.

    progress:  optional callable(str) for status messages.
    on_result: optional callable(stage, agent_name, text), per agent.
    """

    def note(msg):
        if progress:
            progress(msg)

    # --- Stage 1: openings (local) ---
    note("Round 1: opening arguments...")
    task = opening_prompt(shortlist)

    openings = _run_agents(
        STAGE_OPENING,
        lambda key: call_llm(task, AGENTS[key]["system"]),
        note,
        on_result,
    )

    # --- Stage 2: rebuttals (local) ---
    note("Round 2: rebuttals...")

    def rebut(key):
        own_name = AGENTS[key]["name"]
        others = {n: a for n, a in openings.items() if n != own_name}
        return call_llm(
            rebuttal_prompt(openings[own_name], others),
            AGENTS[key]["system"],
        )

    rebuttals = _run_agents(STAGE_REBUTTAL, rebut, note, on_result)

    # --- Stage 3: extraction (local, deliberately — see module docstring) ---
    note("Round 3: extracting positions...")
    summary = call_llm(
        transcript_prompt(openings, rebuttals),
        EXTRACT_SYSTEM,
        max_tokens=config.EXTRACT_MAX_TOKENS,
    )

    # --- Stage 4: ruling (judge model) ---
    ruling = ""
    judge_model = ""

    if config.JUDGE_MODEL and summary:
        note(f"Round 4: ruling ({config.JUDGE_MODEL})...")
        try:
            ruling = _strip_preamble(
                call_llm(
                    rule_judge_prompt(summary, shortlist),
                    RULE_JUDGE_SYSTEM,
                    max_tokens=config.RULE_MAX_TOKENS,
                    use_judge=True,
                )
            )
            judge_model = config.JUDGE_MODEL

            if "verdict:" not in ruling.lower():
                note("Judge produced no verdict line — showing its raw output.")

        except Exception as e:
            # A dead judge should not lose the debate you already ran.
            note(f"Judge ruling failed ({type(e).__name__}: {e}). Table only.")

    return DebateResult(
        openings=openings,
        rebuttals=rebuttals,
        summary=summary,
        ruling=ruling,
        judge_model=judge_model,
        shortlist=list(shortlist),
    )