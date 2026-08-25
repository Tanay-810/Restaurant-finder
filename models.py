"""Data structures passed between modules."""

from dataclasses import dataclass, field


@dataclass
class Restaurant:
    name: str
    notes: str = "no notes provided"


@dataclass
class DebateResult:
    """Full transcript of a debate. `ruling` is empty when no judge is configured."""

    openings: dict = field(default_factory=dict)   # agent name -> argument
    rebuttals: dict = field(default_factory=dict)  # agent name -> rebuttal
    summary: str = ""                              # stage 3 extraction
    ruling: str = ""                               # stage 4, optional
    judge_model: str = ""                          # which model ruled, if any
    shortlist: list = field(default_factory=list)

    def as_markdown(self) -> str:
        parts = []

        if self.shortlist:
            parts.append("## Shortlist")
            parts.append("\n".join(f"- **{r.name}** — {r.notes}" for r in self.shortlist))

        if self.ruling:
            parts.append(f"## Ruling\n_{self.judge_model}_\n\n{self.ruling}")

        parts.append(f"## Where they landed\n```\n{self.summary}\n```")

        parts.append("## Round 1 — Opening arguments")
        for name, text in self.openings.items():
            parts.append(f"### {name}\n{text}")

        parts.append("## Round 2 — Rebuttals")
        for name, text in self.rebuttals.items():
            parts.append(f"### {name}\n{text}")

        return "\n\n".join(parts)