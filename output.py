"""Console formatting. Swap this out for JSON export or a file writer without
touching anything else."""

from models import DebateResult

BAR = "=" * 60


def print_shortlist(shortlist) -> None:
    print(f"\n{BAR}\nSHORTLIST\n{BAR}")
    for r in shortlist:
        print(f"  - {r.name}: {r.notes}")


def print_debate(result: DebateResult) -> None:
    for label, block in [
        ("ROUND 1 — OPENINGS", result.openings),
        ("ROUND 2 — REBUTTALS", result.rebuttals),
    ]:
        print(f"\n{BAR}\n{label}\n{BAR}")
        for name, text in block.items():
            print(f"\n### {name}\n{text}")

    print(f"\n{BAR}\nEXTRACTED POSITIONS\n{BAR}\n{result.summary}")

    if result.ruling:
        print(f"\n{BAR}\nRULING  ({result.judge_model})\n{BAR}\n{result.ruling}")

    print()