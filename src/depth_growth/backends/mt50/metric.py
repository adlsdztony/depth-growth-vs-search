"""Reference-free MT50 growth trigger: persistent stalls in learnable skills.

Only native online training batches may drive this decision. Wilson/Newcombe
bands are a precision guard, not p-values: policies change across batches and
episode outcomes in a task may be dependent. No final scores or fixed policy
curves are needed.
"""
from dataclasses import dataclass
from math import hypot, isclose, sqrt
from typing import Mapping, Sequence


@dataclass(frozen=True)
class Round:
    index: int
    learner_flops: int
    outcomes: Mapping[str, tuple[int, int]]  # (success count, episode count)

    @classmethod
    def from_native(cls, row, learner_flops=None):
        if row['stream'] != 'online_train':
            raise ValueError('metric trigger requires online training receipts')
        counts, rates = row['episode_counts'], row['per_task_success']
        if set(counts) != set(rates):
            raise ValueError('episode count/rate task sets differ')
        outcomes = {}
        for task, count in counts.items():
            raw = rates[task] * count
            if not isclose(raw, round(raw), abs_tol=1e-7, rel_tol=0):
                raise ValueError(f'rounded rate cannot reconstruct {task} successes')
            outcomes[task] = round(raw), count
        return cls(row['round'], row['learner_matmul_flops'] if learner_flops is None else learner_flops, outcomes)


@dataclass(frozen=True)
class Result:
    action: str
    reason: str
    full_blocks_left_at_deep_depth: int
    active: tuple[str, ...] = ()
    persistent_plateau: tuple[str, ...] = ()
    required_plateau: int = 0


WINDOW = 5                       # two successive 2.5M-transition blocks
MIN_EPISODES = 100               # per task, per window
Z = 1.281551565545               # nominal central 80% small-count precision guard
MIN_RATE, MAX_RATE = .10, .85   # not an exploration floor or solved-task ceiling
TOLERANCE = .15                  # whole estimated change band must be within ±15 pp
MIN_SUPPORT = 4
MIN_SHARE_NUM, MIN_SHARE_DEN = 3, 10  # 30% of tasks active on both decisions
MIN_DEEP_BLOCKS = 6               # 3M transitions at full deep update cadence


def _wilson(k, n):
    p = k/n
    den = 1+Z*Z/n
    mean = (p+Z*Z/(2*n))/den
    half = Z*sqrt(p*(1-p)/n+Z*Z/(4*n*n))/den
    return max(0., mean-half), min(1., mean+half)


def _window_result(previous, recent):
    active, plateau = set(), set()
    for task in recent[-1].outcomes:
        n0 = sum(r.outcomes[task][1] for r in previous)
        n1 = sum(r.outcomes[task][1] for r in recent)
        if min(n0,n1) < MIN_EPISODES:
            continue
        k0 = sum(r.outcomes[task][0] for r in previous)
        k1 = sum(r.outcomes[task][0] for r in recent)
        p0, p1 = k0/n0, k1/n1
        if not (MIN_RATE <= min(p0,p1) and max(p0,p1) <= MAX_RATE):
            continue
        active.add(task)
        l0,u0 = _wilson(k0,n0)
        l1,u1 = _wilson(k1,n1)
        d = p1-p0
        lo = d-hypot(p1-l1, u0-p0)
        hi = d+hypot(u1-p1, p0-l0)
        if lo >= -TOLERANCE and hi <= TOLERANCE:
            plateau.add(task)
    return active,plateau


def decide(history: Sequence[Round], *, cap_flops: int, deep_block_flops: int,
           already_grown: bool = False, edit_flop_reserve: int = 0) -> Result:
    """Evaluate once at end of a full PPO block; next block can be deep if grow.

    Use observed FLOPs at the last completed block and a full-depth block charge
    from the pinned native ledger. The optional reserve is in the same units;
    if set, the caller must also use that reserve for budget accounting.
    """
    if cap_flops <= 0 or deep_block_flops <= 0 or edit_flop_reserve < 0:
        raise ValueError('bad FLOP ledger inputs')
    consumed = history[-1].learner_flops if history else 0
    if consumed < 0 or consumed > cap_flops:
        raise ValueError('history crosses cap')
    runway = max(0, cap_flops-consumed-edit_flop_reserve)//deep_block_flops
    if already_grown:
        return Result('keep', 'already_grown', runway)
    if runway < MIN_DEEP_BLOCKS:
        return Result('keep', 'insufficient_runway', runway)
    if len(history) < 2*WINDOW+1:
        return Result('keep', 'warmup', runway)

    h = history[-(2*WINDOW+1):]
    tasks = set(h[-1].outcomes)
    if not tasks or any(set(r.outcomes)!=tasks for r in h):
        raise ValueError('task panels differ across windows')
    if any(b.index!=a.index+1 or b.learner_flops<=a.learner_flops for a,b in zip(h,h[1:])):
        raise ValueError('need contiguous native rounds and increasing FLOPs')
    if any(type(k) is not int or type(n) is not int or not 0 <= k <= n
           for r in h for k,n in r.outcomes.values()):
        raise ValueError('invalid episode counts')
    a0,s0 = _window_result(h[:WINDOW],h[WINDOW:-1])
    a1,s1 = _window_result(h[1:WINDOW+1],h[WINDOW+1:])
    active, persistent = a0&a1, s0&s1
    # Persistence across two shifted windows is a debounce, not a second independent test.
    needed = max(MIN_SUPPORT,(MIN_SHARE_NUM*len(active)+MIN_SHARE_DEN-1)//MIN_SHARE_DEN)
    if len(active)<MIN_SUPPORT:
        action, reason = 'keep','insufficient_active_tasks'
    elif len(persistent)<needed:
        action, reason = 'keep','no_persistent_intermediate_plateau'
    else:
        action, reason = 'grow','persistent_intermediate_plateau'
    return Result(action, reason, runway, tuple(sorted(active)), tuple(sorted(persistent)), needed)
