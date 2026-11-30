"""Deterministic selection for a live, one-budget fixed-depth pilot comparison."""
from dataclasses import dataclass
from depth_search_budget import plan
from fixed_depth_budget import CAP


@dataclass(frozen=True)
class Pilot:
    depth: int
    training_steps: int
    adam_steps: int
    episodes: dict  # keyed by (task, goal index, initial RNG hash), success is binary


def select(prespecified_depths, pilots, *, pilot_collects=4, goals_per_task=5, cap=CAP):
    """Use only the paid selection panel. Exact ties prefer lower depth."""
    if pilot_collects <= 0 or not 1 <= goals_per_task <= 20:
        raise ValueError("invalid selection budget")
    got = {p.depth: p for p in pilots}
    if len(got) != len(pilots) or set(got) != set(prespecified_depths):
        raise ValueError("incomplete or repeated pilot")
    ref = None
    scores = {}
    for d in prespecified_depths:
        p = got[d]
        if p.training_steps != pilot_collects * 500_000 or p.adam_steps != pilot_collects * 16 * 31:
            raise ValueError("selection before paid pilot completed")
        keys = frozenset(p.episodes)
        if ref is None:
            ref = keys
        if keys != ref or len(keys) != 50 * goals_per_task:
            raise ValueError("selection reset panel mismatch")
        tasks = {t for t, _, _ in keys}
        if len(tasks) != 50 or any({g for t, g, _ in keys if t == task} != set(range(goals_per_task)) for task in tasks):
            raise ValueError("missing task/goal")
        if set(p.episodes.values()) - {0, 1}:
            raise ValueError("score must be binary")
        scores[d] = sum(p.episodes.values())
    winner = min(scores, key=lambda depth: (-scores[depth], depth))
    budget = plan(prespecified_depths, winner, cap=cap, pilot_collects=pilot_collects,
                  dev_steps_per_depth=50 * goals_per_task * 500)
    return winner, scores, budget


def worker_decisions(depths, pilots, *, pilot_collects=4, goals_per_task=5, cap=CAP):
    """Return per-worker local learner caps; one live worker continues, others stop.

    The winner's local cap includes its already-paid pilot, but removes the
    other pilots' training and every selection-panel actor forward.
    """
    from fixed_depth_budget import fixed_cost

    winner, scores, budget = select(depths, pilots, pilot_collects=pilot_collects,
                                    goals_per_task=goals_per_task, cap=cap)
    paid = {d: pilot_collects * fixed_cost(d).charge(16) for d in depths}
    expected = {d: {"decision": "discard", "pilot_learner_flops": paid[d]} for d in depths}
    winner_cap = cap - (sum(paid.values()) - paid[winner]) - budget.dev_actor_flops
    expected[winner].update(decision="continue", local_learner_cap=winner_cap,
                            expected_training_steps=budget.deployed_transitions)
    assert budget.total_flops + budget.unused_flops == cap
    assert winner_cap > paid[winner]
    return {"winner": winner, "scores": scores, "workers": expected,
            "selection_actor_flops": budget.dev_actor_flops,
            "expected_combined_flops": budget.total_flops,
            "unused_flops": budget.unused_flops}
