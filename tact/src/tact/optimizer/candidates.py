"""Candidate schedule generation: pure combinatorics over already-profiled operators, no new
LLM calls. Every profiled operator alone is one candidate -- its plain (repeats=1) form, plus
its repeats=2 OR form (accept if either call says yes). A language-model filter also gets a
repeats=2 AND form (accept only if both calls say yes). An embedding does not: its correlation
is 1, so AND-of-two-calls is the same decision as one call. Every unordered pair of two
DIFFERENT profiled operators, under both AND and OR, is another candidate -- no self-pairing,
unlike the reference implementation's `for i in range(n): for j in range(i, n)` loop, which
included i==j. The repeat forms already model those self-pairs.

LLM+LLM and embedding+LLM pairs are generated. Embedding+embedding pairs are not: two cutoffs on
the same similarity score are nested, so AND is exactly the stricter operator and OR exactly the
looser one -- both already single-operator candidates. Scoring the pair with the estimator's
independent-errors formula would badly overstate its accuracy."""
from __future__ import annotations

from itertools import combinations
from typing import Sequence

from tact.operators.types import EmbeddingOperator, Operator, Schedule
from tact.optimizer.ensemble import repeated_invocation_profile
from tact.profiling.engine import OperatorProfile


def _repeated_operators(profile: OperatorProfile) -> list[Operator]:
    """OR-of-two-calls for every filter. AND-of-two-calls only for a language-model filter,
    where the two calls can disagree. An embedding's second call cannot."""
    repeated = [repeated_invocation_profile(profile).operator]
    if profile.operator.kind == "grid_llm":
        repeated.append(repeated_invocation_profile(profile, mode="AND").operator)
    return repeated


def generate_candidate_pairs(profiles: Sequence[OperatorProfile]) -> list[Schedule]:
    operators: list[Operator] = [p.operator for p in profiles]
    repeated_operators: list[Operator] = [op for p in profiles for op in _repeated_operators(p)]

    schedules: list[Schedule] = [Schedule(op_a=op) for op in operators]
    schedules += [Schedule(op_a=op) for op in repeated_operators]

    for op_a, op_b in combinations(operators, 2):  # unordered, distinct pairs only
        if isinstance(op_a, EmbeddingOperator) and isinstance(op_b, EmbeddingOperator):
            continue
        schedules.append(Schedule(op_a=op_a, op_b=op_b, mode="AND"))
        schedules.append(Schedule(op_a=op_a, op_b=op_b, mode="OR"))

    return schedules
