from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


JsonDict = dict[str, Any]


@dataclass(frozen=True)
class AgentDecision:
    testing_goal: str
    action: JsonDict
    reason: str


@dataclass
class SessionResult:
    session_id: str
    game: str
    mutant: str
    agent: str
    repetition: int
    seed: int
    actions_executed: int
    invalid_actions: int
    detected: bool
    first_failure_action: int | None
    oracle_failures: list[str] = field(default_factory=list)
    state_coverage: int = 0
    transition_coverage: int = 0
    interaction_coverage: int = 0
    js_coverage: int = 0
    runtime_errors: int = 0
    elapsed_seconds: float = 0.0

    def to_row(self) -> JsonDict:
        return {
            "session_id": self.session_id,
            "game": self.game,
            "mutant": self.mutant,
            "agent": self.agent,
            "repetition": self.repetition,
            "seed": self.seed,
            "actions_executed": self.actions_executed,
            "invalid_actions": self.invalid_actions,
            "detected": int(self.detected),
            "first_failure_action": "" if self.first_failure_action is None else self.first_failure_action,
            "oracle_failures": "|".join(sorted(set(self.oracle_failures))),
            "state_coverage": self.state_coverage,
            "transition_coverage": self.transition_coverage,
            "interaction_coverage": self.interaction_coverage,
            "js_coverage": self.js_coverage,
            "runtime_errors": self.runtime_errors,
            "elapsed_seconds": f"{self.elapsed_seconds:.4f}",
        }

