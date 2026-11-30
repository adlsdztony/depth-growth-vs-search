"""Protocol identifiers and paid-search accounting, independent of any learner."""
from dataclasses import dataclass

COST_MODELS = {
    "mt10": "estimated_learner_flops_or_equal_training_steps",
    "mt50": "charged_dense_learner_matmul_flops",
    "walker2d": "charged_dense_learner_matmul_flops",
}

@dataclass(frozen=True)
class PaidSearch:
    """Lifetime winner work + lifetime discarded work + all selection forwards.

    Do not sum intermediate prefixes at multiple rungs. Assessment and rollout
    inference have separate counters under the dense-matmul protocol.
    """
    winner_lifetime: int
    discarded_lifetimes: tuple[int, ...]
    selection_forwards: tuple[int, ...]

    def __post_init__(self):
        for x in (self.winner_lifetime, *self.discarded_lifetimes, *self.selection_forwards):
            if type(x) is not int or x < 0:
                raise ValueError("Compute counts must be nonnegative integers.")

    @property
    def total(self):
        return self.winner_lifetime + sum(self.discarded_lifetimes) + sum(self.selection_forwards)
