"""Projected learner matmul budget for width-400 fixed-depth MT50 controls.

For depths >3, validate the exact graph and replay the native FLOP counter
before admitting a run. Assumes only an additional 400x400 actor matmul
per hidden layer, identical critic, and no new extra learner passes.
"""
from learner_matmul_budget import (ACTOR_FWD, ACTOR_FWD_BWD, BLOCK_TRANSITIONS,
    CRITIC_FWD, CRITIC_FWD_BWD, MINIBATCH, UPDATES_PER_EPOCH, BlockCost, cost_for_depth)
from scheduled import affordable_allocation

CAP = 1_035_875_400_000_000


def fixed_cost(depth):
    if type(depth) is not int or depth < 1:
        raise ValueError('positive integer depth required')
    if depth <= 3:
        return cost_for_depth(depth)
    extras = depth - 3
    fwd = ACTOR_FWD[3] + extras*2*400*400
    fwd_bwd = ACTOR_FWD_BWD[3] + extras*6*400*400
    return BlockCost(
        BLOCK_TRANSITIONS*fwd,
        MINIBATCH*UPDATES_PER_EPOCH*(fwd_bwd+CRITIC_FWD_BWD+CRITIC_FWD)+2*BLOCK_TRANSITIONS*CRITIC_FWD,
    )


if __name__ == '__main__':
    for depth in (1,2,3,5,10):
        cost=fixed_cost(depth)
        a=affordable_allocation(cost,CAP)
        assert a.flops<=CAP
        assert a.full_blocks*cost.charge(16)+cost.charge(a.final_repeats+1)>CAP
        print(depth,a.full_blocks,a.final_repeats,(a.full_blocks+bool(a.final_repeats))*BLOCK_TRANSITIONS,
            a.repeats, a.flops, (1-a.flops/CAP)*100)
