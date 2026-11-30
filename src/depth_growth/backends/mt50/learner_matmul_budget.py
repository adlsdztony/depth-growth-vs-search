"""Pinned MT50 learner matmul ledger and whole-PPO-repeat cap arithmetic."""
from dataclasses import dataclass

ACTOR_FWD = {1: 74_400, 2: 394_400, 3: 714_400}
ACTOR_FWD_BWD = {1: 152_000, 2: 1_112_000, 3: 2_072_000}
CRITIC_FWD_BWD = 2_064_800
CRITIC_FWD = 712_000
MINIBATCH = 15_625
UPDATES_PER_EPOCH = 31
BLOCK_TRANSITIONS = 500_000

@dataclass(frozen=True)
class BlockCost:
    old_policy_matmul: int
    per_repeat_matmul: int

    def charge(self, repeats):
        if repeats <= 0:
            raise ValueError("no collect should occur when no complete repeat fits")
        return self.old_policy_matmul + repeats * self.per_repeat_matmul

    def affordable_repeats(self, remaining, max_repeats=16):
        return max(0, min(max_repeats, (remaining - self.old_policy_matmul) // self.per_repeat_matmul))

def cost_for_depth(depth, *, residual=False):
    assert not residual or depth == 3
    actor_fb = 1_592_000 if residual else ACTOR_FWD_BWD[depth]
    actor_f = 554_400 if residual else ACTOR_FWD[depth]
    per_minibatch_example = actor_fb + CRITIC_FWD_BWD + CRITIC_FWD
    return BlockCost(
        old_policy_matmul=BLOCK_TRANSITIONS * actor_f,
        per_repeat_matmul=MINIBATCH * UPDATES_PER_EPOCH * per_minibatch_example
                         + 2 * BLOCK_TRANSITIONS * CRITIC_FWD,
    )

if __name__ == '__main__':
    shallow, deep = cost_for_depth(2), cost_for_depth(3)
    fixed = 21 * deep.charge(16)
    old_growth = 16 * shallow.charge(16) + 8 * deep.charge(16) + deep.charge(10)
    already_spent = 16 * shallow.charge(16) + 7 * deep.charge(16)
    repeats = deep.affordable_repeats(fixed - already_spent)
    candidate = already_spent + deep.charge(repeats)
    assert (fixed, old_growth, repeats, candidate) == (1035875400000000,1093221175000000,7,1034711862500000)
    assert candidate <= fixed < already_spent + deep.charge(repeats+1)
    assert deep.affordable_repeats(deep.charge(1)-1)==0
    assert deep.affordable_repeats(deep.charge(1))==1
    print(f"Fixed {fixed:,}; historical growth {old_growth:,}; feasible cap stop {candidate:,} ({repeats} repeats, {(1-candidate/fixed)*100:.4f}% slack)")
