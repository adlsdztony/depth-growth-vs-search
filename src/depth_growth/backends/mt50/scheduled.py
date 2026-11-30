"""Prespecified MT50 growth schedule with a protected adaptation runway.

No success observations or reference run are needed. Spend on complete depth-2
collects as long as at least half the equal-budget fixed depth-3 policy's
optimizer repeats remain available *after* growing. Give the newborn layer the
remaining depth-3 repeats, including a truncated last PPO block. Both the
policy pass charged once per collect and the per-repeat matmuls count.

The half-reference runway is an intentionally simple design choice to test
whether a longer period at depth 3 helps after insertion. It was not selected
to maximize prior evaluation results. This module changes *when* the same
identity insertion happens, not the birth transform, and cannot promise a win.
"""

from dataclasses import dataclass

from learner_matmul_budget import (
    BLOCK_TRANSITIONS, UPDATES_PER_EPOCH, BlockCost, cost_for_depth,
)


@dataclass(frozen=True)
class Allocation:
    full_blocks: int
    final_repeats: int
    repeats: int
    flops: int


@dataclass(frozen=True)
class Schedule:
    cap_flops: int
    max_repeats: int
    runway_fraction: tuple[int, int]
    fixed_repeats: int
    minimum_deep_repeats: int
    grow_after_blocks: int
    shallow_flops: int
    deep: Allocation

    @property
    def grow_after_transitions(self) -> int:
        return self.grow_after_blocks * BLOCK_TRANSITIONS

    @property
    def total_adam_steps(self) -> int:
        return UPDATES_PER_EPOCH * (
            self.grow_after_blocks * self.max_repeats + self.deep.repeats
        )

    @property
    def total_flops(self) -> int:
        return self.shallow_flops + self.deep.flops

    def should_grow(self, *, completed_blocks: int, spent_flops: int, depth: int) -> bool:
        """Call after a successful collect + Adam receipt, before next collect.

        Refuse to silently train a different schedule if the native loop and
        planned boundary disagree. The caller must apply the edit before
        computing the next block's affordable repeat count.
        """
        if depth == 3:
            if completed_blocks < self.grow_after_blocks or spent_flops < self.shallow_flops:
                raise ValueError('depth changed before the prespecified growth boundary')
            return False
        if depth != 2:
            raise ValueError('schedule supports only depth 2 to depth 3')
        if completed_blocks > self.grow_after_blocks:
            raise ValueError('prespecified growth boundary was missed')
        if spent_flops != completed_blocks * cost_for_depth(2).charge(self.max_repeats):
            raise ValueError('native shallow FLOP receipt does not match the planned prefix')
        return completed_blocks == self.grow_after_blocks


def affordable_allocation(cost: BlockCost, cap_flops: int, max_repeats: int = 16) -> Allocation:
    """Maximum repeats at a single depth; pack epochs into full blocks first."""
    if cap_flops < 0 or max_repeats <= 0:
        raise ValueError('need a nonnegative cap and a positive block repeat count')
    blocks, left = divmod(cap_flops, cost.charge(max_repeats))
    tail = cost.affordable_repeats(left, max_repeats)
    spent = blocks * cost.charge(max_repeats) + (cost.charge(tail) if tail else 0)
    return Allocation(blocks, tail, blocks * max_repeats + tail, spent)


def make_schedule(
    cap_flops: int, *, runway_fraction: tuple[int, int] = (1, 2), max_repeats: int = 16
) -> Schedule:
    """Choose the latest full shallow block preserving the declared runway.

    The fraction is rounded up in *whole native PPO repeats*, not rounds,
    wall time or frames. Raise if there is no allocation with at least one
    complete shallow block and at least the required deep repeats.
    """
    numerator, denominator = runway_fraction
    if not 0 < numerator < denominator or max_repeats <= 0 or cap_flops <= 0:
        raise ValueError('need an interior runway fraction, positive repeats and positive cap')
    shallow_cost, deep_cost = cost_for_depth(2), cost_for_depth(3)
    fixed = affordable_allocation(deep_cost, cap_flops, max_repeats)
    min_deep_repeats = (fixed.repeats * numerator + denominator - 1) // denominator
    if not min_deep_repeats:
        raise ValueError('cap cannot fund even one depth-3 PPO repeat')
    full, tail = divmod(min_deep_repeats, max_repeats)
    reserve = full * deep_cost.charge(max_repeats) + (deep_cost.charge(tail) if tail else 0)
    shallow_block = shallow_cost.charge(max_repeats)
    count = (cap_flops - reserve) // shallow_block
    if count < 1:
        raise ValueError('cap cannot fund a full shallow block and the protected deep runway')
    shallow_flops = count * shallow_block
    actual_deep = affordable_allocation(deep_cost, cap_flops - shallow_flops, max_repeats)
    assert actual_deep.repeats >= min_deep_repeats
    return Schedule(
        cap_flops, max_repeats, runway_fraction, fixed.repeats, min_deep_repeats,
        count, shallow_flops, actual_deep,
    )
