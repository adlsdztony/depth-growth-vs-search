#!/usr/bin/env python3
"""Re-derive the submission's aggregate MT10 inputs from the historical logs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "extras" / "mt10-equal-budget" / "budget.py"


def build():
    # Reuse the historical loading, FLOP and selection definitions unchanged.
    import make_figures as original

    original.RUNS = ROOT / "results" / "runs"
    runs = original.load()
    cohorts = []
    mapping = {
        "grow_to_depth_four": "early4",
        "fixed_depth_four": "d4",
        "full_grid_search": "grid",
        "successive_halving": "sh",
    }
    for width in (128, 400):
        sub = [r for r in runs if r["width"] == width]
        strategies, contrasts = original.summarise(original.strategies(sub), sub)
        replay = json.loads(subprocess.check_output(
            [sys.executable, str(REPLAY), "--width", str(width)], text=True
        ))
        aggregates = {
            name: dict(
                n=strategies[key]["n"],
                success_pct=strategies[key]["mean"],
                learner_pflop=strategies[key]["pflop"],
                steps=int(round(1e6 * strategies[key]["steps_M"])),
            )
            for name, key in mapping.items()
        }
        aggregates["equal_step_search_replay"] = dict(
            n=replay["n_pairs"],
            success_pct=replay["mean_baseline_success_pct"],
            learner_pflop=replay["mean_baseline_learner_pflop"],
            steps=replay["environment_steps_per_strategy"],
        )
        cohort = dict(
            width=width,
            strategies=aggregates,
            equal_step_search_comparison=dict(
                n=replay["n_pairs"],
                grow_minus_search_pp=replay["mean_identity_minus_baseline_pp"],
                paired_95_ci_pp=replay["paired_95_ci_pp"],
                wins=sum(p["identity_minus_baseline_pp"] > 0 for p in replay["pairs"]),
                pilot_steps_per_depth=replay["search_rung_steps_per_depth"],
                winner_steps=replay["search_winner_total_steps"],
            ),
        )
        if "early - early_rand" in contrasts:
            effect = contrasts["early - early_rand"]
            cohort["historical_depth_three_identity_minus_random"] = dict(
                n=effect["n"], mean_pp=effect["mean"], paired_95_ci_pp=[
                    round(effect["mean"] - effect["ci95"], 2),
                    round(effect["mean"] + effect["ci95"], 2),
                ],
            )
        cohorts.append(cohort)
    return {"widths": cohorts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(build(), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.write_text(rendered)


if __name__ == "__main__":
    main()
