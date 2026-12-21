"""Conservative screening rules for archived joint-inverse estimates.

The predictive check consumes an additional reserved current measurement.
It is not a five-measurement acquisition policy or calibrated abstention rule.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reasons: tuple[str, ...]


def screen_diffusivity(width_log10: float, holdout_pit: float | None = None,
                       max_width: float = 1.0) -> Decision:
    """Accept only a sufficiently narrow D interval and, if given, in-range PIT.

    Width is the full equal-tail 90% interval in log10(D).
    One decade is a transparent illustrative tolerance, not an oil specification.
    PIT is evaluated on one observation reserved from posterior inference.
    """
    if not math.isfinite(max_width) or max_width <= 0:
        raise ValueError("max_width must be positive and finite")
    if not math.isfinite(width_log10) or width_log10 < 0:
        raise ValueError("width must be nonnegative and finite")
    if holdout_pit is not None and (
        not math.isfinite(holdout_pit) or not 0 <= holdout_pit <= 1
    ):
        raise ValueError("PIT must be in [0, 1]")
    reasons = []
    if width_log10 > max_width:
        reasons.append("wide_interval")
    if holdout_pit is not None and not 0.05 <= holdout_pit <= 0.95:
        reasons.append("predictive_tail")
    return Decision(not reasons, tuple(reasons))
