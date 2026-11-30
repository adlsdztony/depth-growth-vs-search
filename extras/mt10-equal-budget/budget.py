"""Replay a one-round fixed-depth search under the 3M-step growth budget."""

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path


RUNS = Path(__file__).resolve().parents[2] / "results" / "runs"
GROW_AT = (500_000, 1_000_000, 1_500_000)
DEPTHS = (1, 2, 3, 4)
RUNG = 500_000
BUDGET = 3_000_000
SEARCH_ENDPOINT = BUDGET - (len(DEPTHS) - 1) * RUNG
ROLLOUT_STEPS = 100_000
SEED_COUNT = 5
T_CRITICAL = 2.7764451051977987  # Two-sided 95% Student t interval, 4 df.


@dataclass
class Run:
    directory: Path
    state: dict

    def log(self, filename):
        with (self.directory / filename).open() as source:
            return [json.loads(line) for line in source if line.strip()]

    def score(self, step, split):
        if step == BUDGET and split == "test":
            if self.state["training_steps"] != BUDGET:
                raise ValueError(f"{self.directory}: expected {BUDGET} completed training steps")
            return fraction(self.state["final_success"])
        metric = f"success_{split}"
        values = {
            fraction(row[metric])
            for row in self.log("evaluations.jsonl")
            if row["training_steps"] == step
        }
        if len(values) != 1:
            raise ValueError(f"{self.directory}: missing or conflicting {metric} at {step}")
        return values.pop()

    def pflop(self, step):
        metrics = [row for row in self.log("metrics.jsonl") if row["training_steps"] <= step]
        if sorted(row["training_steps"] for row in metrics) != list(
            range(ROLLOUT_STEPS, step + 1, ROLLOUT_STEPS)
        ):
            raise ValueError(f"{self.directory}: incomplete rollout metrics through {step}")
        critic = self.state["critic_parameters"]
        # 2P rollout FLOPs and 16 PPO epochs at 6P each per sample.
        return sum(
            ROLLOUT_STEPS * (2 + 16 * 6) * (row["actor_parameters"] + critic)
            for row in metrics
        ) / 1e15


def fraction(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid success fraction: {value!r}")
    return value


def find_runs(width):
    grow = {}
    fixed = {}
    for path in sorted(RUNS.glob("*/state.json")):
        state = json.loads(path.read_text())
        if state["width"] != width or state["phase"] != "development" or state["status"] != "completed":
            continue
        seed, depth = state["seed"], state["start_depth"]
        if state["method"] == "fixed" and depth in DEPTHS:
            index, key = fixed, (seed, depth)
        elif state["method"] == "grow" and depth == 1 and tuple(state["grow_at"]) == GROW_AT:
            config = json.loads(path.with_name("config.json").read_text())
            if config["insert"] != "identity":
                continue
            index, key = grow, seed
        else:
            continue
        if key in index:
            raise ValueError(f"Duplicate run for {key}: {index[key].directory} and {path.parent}")
        index[key] = Run(path.parent, state)
    if len(grow) != SEED_COUNT:
        raise ValueError(f"Expected {SEED_COUNT} published growth seeds, found {sorted(grow)}")
    return grow, fixed


def replay(width):
    grow, fixed = find_runs(width)
    pairs = []
    for seed, identity in sorted(grow.items()):
        missing = [depth for depth in DEPTHS if (seed, depth) not in fixed]
        if missing:
            raise ValueError(f"Width {width}, seed {seed}: missing fixed depths {missing}")
        candidates = {depth: fixed[seed, depth] for depth in DEPTHS}
        validation = {depth: run.score(RUNG, "dev") for depth, run in candidates.items()}
        selected = min(DEPTHS, key=lambda depth: (-validation[depth], depth))
        winner = candidates[selected]
        cost = winner.pflop(SEARCH_ENDPOINT) + sum(
            run.pflop(RUNG) for depth, run in candidates.items() if depth != selected
        )
        identity_score = identity.score(BUDGET, "test")
        baseline_score = winner.score(SEARCH_ENDPOINT, "test")
        pairs.append({
            "seed": seed,
            "identity_run_id": identity.state["run_id"],
            "selected_depth": selected,
            "baseline_run_id": winner.state["run_id"],
            "rung_validation_fractions": validation,
            "identity_success_pct": identity_score * 100,
            "baseline_success_pct": baseline_score * 100,
            "identity_minus_baseline_pp": (identity_score - baseline_score) * 100,
            "identity_learner_pflop": identity.pflop(BUDGET),
            "baseline_learner_pflop": cost,
        })

    differences = [row["identity_minus_baseline_pp"] for row in pairs]
    mean = statistics.mean(differences)
    half_interval = T_CRITICAL * statistics.stdev(differences) / math.sqrt(len(pairs))
    return {
        "width": width,
        "baseline": "one-rung depth search (log replay)",
        "n_pairs": len(pairs),
        "mean_identity_success_pct": statistics.mean(row["identity_success_pct"] for row in pairs),
        "mean_baseline_success_pct": statistics.mean(row["baseline_success_pct"] for row in pairs),
        "mean_identity_minus_baseline_pp": mean,
        "paired_95_ci_pp": [mean - half_interval, mean + half_interval],
        "mean_identity_learner_pflop": statistics.mean(row["identity_learner_pflop"] for row in pairs),
        "mean_baseline_learner_pflop": statistics.mean(row["baseline_learner_pflop"] for row in pairs),
        "environment_steps_per_strategy": BUDGET,
        "search_rung_steps_per_depth": RUNG,
        "search_winner_total_steps": SEARCH_ENDPOINT,
        "pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(128, 400), required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.width), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
