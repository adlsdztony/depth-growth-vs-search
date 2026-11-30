"""Offline arithmetic and validation for a common pilot FLOP cap."""
from dataclasses import dataclass
from fixed_depth_budget import CAP, fixed_cost

DEPTHS=(2,3,5)
PILOT_CAP=117_395_287_500_000


@dataclass(frozen=True)
class Allocation:
    repeats: tuple
    flops: int

    @property
    def steps(self):
        return 500_000*len(self.repeats)

    @property
    def adam(self):
        return 31*sum(self.repeats)


def allocate(depth,cap):
    assert cap>=0
    cost=fixed_cost(depth)
    full, rem=divmod(cap,cost.charge(16))
    tail=cost.affordable_repeats(rem)
    repeats=(16,)*full+((tail,) if tail else ())
    flops=sum(cost.charge(q) for q in repeats)
    assert 0<=flops<=cap
    return Allocation(repeats,flops)


def select(receipts,*,pilot_cap=PILOT_CAP,total_cap=CAP,goals=5,coverage=0.997):
    assert set(receipts)==set(DEPTHS)
    plan={d:allocate(d,pilot_cap) for d in DEPTHS}
    assert all(coverage*pilot_cap<=p.flops<=pilot_cap for p in plan.values())
    ref=None
    scores={}
    for d,p in plan.items():
        r=receipts[d]
        assert (p.steps,p.adam,p.flops)==(r['training_steps'],r['adam_steps'],r['learner_flops'])
        rows=r['episodes']
        a={(x['task_name'],x['goal_index'],x['reset_rng_hash']):x['success'] for x in rows}
        assert all(x['length']==500 for x in rows)
        assert len(a)==len(rows)==50*goals and set(a.values())<={0,1}
        tasks={k[0] for k in a}
        assert len(tasks)==50 and all({g for t,g,_ in a if t==task}==set(range(goals)) for task in tasks)
        assert ref is None or set(a)==ref
        ref=set(a)
        scores[d]=sum(a.values())
    winner=min(scores,key=lambda d:(-scores[d],d))
    eval_cost=sum(fixed_cost(d).old_policy_matmul//500_000*50*goals*500 for d in DEPTHS)
    spent=sum(p.flops for p in plan.values())+eval_cost
    assert spent<total_cap
    continuation=allocate(winner,total_cap-spent)
    combined=spent+continuation.flops
    return dict(winner=winner,scores=scores,selection_actor_flops=eval_cost,combined_flops=combined,
                unused_flops=total_cap-combined,continuation=continuation,
                winner_local_learner_cap=plan[winner].flops+total_cap-spent,
                deployed_transitions=plan[winner].steps+continuation.steps)


