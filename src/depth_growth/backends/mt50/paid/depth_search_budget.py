"""One-budget depth search: charge discarded pilots, continue the winner."""
from dataclasses import dataclass
from fixed_depth_budget import fixed_cost, CAP
from learner_matmul_budget import BLOCK_TRANSITIONS

@dataclass(frozen=True)
class DepthSearch:
    menu: tuple
    pilot_collects: int
    pilot_learner_flops: int
    dev_actor_flops: int
    continued_full_collects: int
    continued_tail_repeats: int
    deployed_transitions: int
    total_flops: int
    unused_flops: int

def plan(menu, winner, cap=CAP, *, pilot_collects=2, dev_steps_per_depth=0):
    """Dev probes are charged by actor-forward matmuls; endpoints are separate.

    The winner must actually be continuable (policy/Adam/collector and RNG).
    No label for the winner is inferred from the budget or final scores.
    """
    if len(menu)<2 or len(set(menu))!=len(menu) or winner not in menu or pilot_collects<=0 or dev_steps_per_depth<0:
        raise ValueError('invalid search')
    costs={d:fixed_cost(d) for d in menu}
    pilots=pilot_collects*sum(c.charge(16) for c in costs.values())
    probes=dev_steps_per_depth*sum(c.old_policy_matmul//BLOCK_TRANSITIONS for c in costs.values())
    remaining=cap-pilots-probes
    if remaining<0: raise ValueError('pilots and probes exceed cap')
    c=costs[winner]
    full,left=divmod(remaining,c.charge(16))
    tail=c.affordable_repeats(left)
    continuation=full*c.charge(16)+(c.charge(tail) if tail else 0)
    total=pilots+probes+continuation
    return DepthSearch(tuple(menu),pilot_collects,pilots,probes,full,tail,
                       (pilot_collects+full+bool(tail))*BLOCK_TRANSITIONS,total,cap-total)
