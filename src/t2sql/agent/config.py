"""Pipeline configuration.

Every Phase 3 improvement is a field here, so an ablation is one changed value
and all configurations run through the same code. If each ablation had its own
module, differences between rows in the table would include whatever else
drifted between those modules, and the comparison would mean nothing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """What the agent is allowed to do on one question."""

    name: str = "baseline"

    # Phase 2
    include_evidence: bool = True
    max_tokens: int = 512
    temperature: float = 0.0

    # Phase 3.1 - schema linking
    schema_linking: bool = False
    max_tables: int = 6
    expand_foreign_keys: bool = True

    # Phase 3.2 - few-shot retrieval
    few_shot_k: int = 0

    # Phase 3.3 - self-correction on execution error
    self_correction: bool = False
    max_retries: int = 2

    # Phase 3.4 - result plausibility check
    plausibility_check: bool = False
    max_plausibility_retries: int = 1

    # Execution
    query_timeout: float = 30.0

    def describe(self) -> dict[str, Any]:
        """Recorded in every run report, so a number names its configuration."""
        return asdict(self)


# The ablation sequence from the build order. Each step adds exactly one thing
# to the one before it, which is what makes the deltas attributable.
BASELINE = PipelineConfig(name="baseline")

SCHEMA_LINKED = PipelineConfig(name="schema-linking", schema_linking=True)

FEW_SHOT = PipelineConfig(name="few-shot-k3", schema_linking=True, few_shot_k=3)

SELF_CORRECTING = PipelineConfig(
    name="self-correction",
    schema_linking=True,
    few_shot_k=3,
    self_correction=True,
    max_retries=2,
)

FULL = PipelineConfig(
    name="plausibility",
    schema_linking=True,
    few_shot_k=3,
    self_correction=True,
    max_retries=2,
    plausibility_check=True,
)

ABLATION_SEQUENCE: tuple[PipelineConfig, ...] = (
    BASELINE,
    SCHEMA_LINKED,
    FEW_SHOT,
    SELF_CORRECTING,
    FULL,
)


# k sweep for the few-shot step, reported separately.
def few_shot_sweep(values: tuple[int, ...] = (1, 3, 5)) -> tuple[PipelineConfig, ...]:
    """Few-shot configurations differing only in k."""
    return tuple(
        PipelineConfig(name=f"few-shot-k{k}", schema_linking=True, few_shot_k=k) for k in values
    )
