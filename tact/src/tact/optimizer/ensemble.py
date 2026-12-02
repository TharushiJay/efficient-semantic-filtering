"""repeated_invocation_profile(): models running the same operator twice and combining the
results. mode="OR" accepts if either call says yes. mode="AND" accepts only if both do.
correlation=0.0 (fully independent trials), OR: FPR'=1-(1-FPR)**2, FNR'=FNR**2; AND:
FPR'=FPR**2, FNR'=1-(1-FNR)**2. correlation=1.0 (deterministic -- repeating changes nothing):
FPR'=FPR, FNR'=FNR either way. Linearly interpolates between the two. Cost and time double
regardless of correlation, so a deterministic operator's optimizer-estimated benefit from
repeating correctly drops to zero (all cost, no accuracy gain) -- the optimizer naturally never
selects repeats>1 for it. AND repeats are only generated for language-model filters; an
embedding's correlation is 1, so AND-of-two-calls is the same decision as one call.

Default correlation is per operator kind: near 1 for the (near-)deterministic embedding
operator, near 0 for an LLM call -- concrete values taken from how the reference implementation
actually used this transform (c=1 for embedding, c=0 for grid-LLM), not placeholders.

Applied to every point of the measured HoeffdingCI (mean, lo, hi) via the same formula, keeping
n/eps as originally measured. This is an approximation -- the true sampling uncertainty of a
repeated operator's rate is a harder question this doesn't attempt to solve -- but a monotonic,
simple, and correct one for the point estimates the optimizer actually ranks on."""
from __future__ import annotations

from dataclasses import replace
from typing import Literal

from tact.profiling.engine import OperatorProfile
from tact.stats import HoeffdingCI

DEFAULT_CORRELATION: dict[str, float] = {"embedding": 1.0, "grid_llm": 0.0}


def _combine(rate: float, correlation: float, *, is_fpr: bool, mode: Literal["AND", "OR"]) -> float:
    if mode == "OR":
        independent = 1.0 - (1.0 - rate) ** 2 if is_fpr else rate ** 2
    else:
        independent = rate ** 2 if is_fpr else 1.0 - (1.0 - rate) ** 2
    return (1.0 - correlation) * independent + correlation * rate


def _transform_ci(
    ci: HoeffdingCI | None, correlation: float, *, is_fpr: bool, mode: Literal["AND", "OR"]
) -> HoeffdingCI | None:
    if ci is None:
        return None
    return HoeffdingCI(
        n=ci.n,
        mean=_combine(ci.mean, correlation, is_fpr=is_fpr, mode=mode),
        eps=ci.eps,
        lo=_combine(ci.lo, correlation, is_fpr=is_fpr, mode=mode),
        hi=_combine(ci.hi, correlation, is_fpr=is_fpr, mode=mode),
    )


def repeated_invocation_profile(
    profile: OperatorProfile,
    correlation: float | None = None,
    mode: Literal["AND", "OR"] = "OR",
) -> OperatorProfile:
    if correlation is None:
        correlation = DEFAULT_CORRELATION[profile.operator.kind]
    repeat_fields: dict = {"repeats": 2}
    if profile.operator.kind == "grid_llm":
        repeat_fields["repeat_mode"] = mode

    return OperatorProfile(
        operator=replace(profile.operator, **repeat_fields),
        profiling_run_id=profile.profiling_run_id,
        n_samples=profile.n_samples,
        fpr=_transform_ci(profile.fpr, correlation, is_fpr=True, mode=mode),
        fnr=_transform_ci(profile.fnr, correlation, is_fpr=False, mode=mode),
        cost_usd_total=profile.cost_usd_total * 2,
        cost_usd_per_image=profile.cost_usd_per_image * 2,
        time_sec_total=profile.time_sec_total * 2,
        score_cutoff=profile.score_cutoff,
    )
