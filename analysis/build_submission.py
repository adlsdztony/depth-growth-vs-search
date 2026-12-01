#!/usr/bin/env python3
"""Render the paper's aggregate-only figures and numeric tables on CPU."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "paper"


def read_json(name):
    return json.loads((DATA / name).read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        csv.writer(output, lineterminator="\n").writerows(rows)


def build_tables(output):
    for filename, rows in read_json("numeric_tables.json").items():
        write_csv(output / filename, rows)
    mt10 = read_json("mt10_aggregates.json")
    rows = [("width", "strategy", "n", "heldout_success_pct", "training_steps",
             "estimated_learner_pflop")]
    for cohort in mt10["widths"]:
        for name, arm in cohort["strategies"].items():
            rows.append((cohort["width"], name, arm["n"], arm["success_pct"],
                         arm["steps"], arm["learner_pflop"]))
    write_csv(output / "mt10_search.csv", rows)
    by_width = {cohort["width"]: cohort["strategies"] for cohort in mt10["widths"]}
    tex_rows = []
    for key, label in (
        ("grow_to_depth_four", "Grow from depth one to four"),
        ("fixed_depth_four", "Static depth four"),
        ("full_grid_search", "Grid search over depths 1--4"),
    ):
        cells = [label]
        for width in (400, 128):
            arm = by_width[width][key]
            cells.extend((f'{arm["success_pct"]:.1f}', f'{arm["learner_pflop"]:.3f}'))
        tex_rows.append(" & ".join(cells) + r" \\")
    (output / "mt10_search_rows.tex").write_text("\n".join(tex_rows) + "\n")

    init = read_json("mt10_initialization_matched.json")
    lo, hi = init["paired_t_interval_95_pp"]
    assert abs(init["identity_success_pct"] - init["random_success_pct"]
               - init["paired_gain_pp"]) < 1e-8 and lo <= init["paired_gain_pp"] <= hi
    write_csv(output / "mt10_initialization.csv", [
        ("identity_success_pct", "random_success_pct", "paired_gain_pp",
         "paired_t_interval_low_pp", "paired_t_interval_high_pp", "pairs",
         "identity_wins", "estimated_pflop_per_arm"),
        (init["identity_success_pct"], init["random_success_pct"], init["paired_gain_pp"],
         lo, hi, init["paired_training_runs"], init["identity_wins"],
         init["equal_estimated_pflop_per_arm"]),
    ])

    meta = read_json("aggregate_learning_curves_metadata.json")
    static = read_json("static_residual_aggregate.json")
    rows = [("strategy", "n", "heldout_success_pct", "charged_learner_pflop")]
    with (DATA / "aggregate_learning_curves.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            if row["stream"] == "heldout_final":
                rows.append((row["strategy"], meta["independent_training_runs"],
                             row["mean_success_pct"], row["charged_pf"]))
    rows.append(("Same block from start", static["n_training_comparisons"],
                 static["mean_success_pct"], static["charged_pf"]))
    write_csv(output / "mt50_search.csv", rows)


    ctrl = read_json("mt50_controls_aggregate.json")
    write_csv(output / "mt50_timing.csv", [
        ("schedule", "heldout_success_pct", "n"),
        *((row["schedule"], row["mean_pct"], ctrl["timing_cohorts"]["exploratory"]["n"])
          for row in ctrl["grid"]),
    ])
    write_csv(output / "mt50_controls.csv", [
        ("contrast", "paired_mean_gain_pp", "wins", "n"),
        *((label, row["mean_pp"], row["wins"], row["pairs"])
          for label, row in ctrl["effects"].items()),
    ])

    walker = read_json("walker_paid_aggregate.json")
    rows = [("cohort", "strategy", "mean_heldout_return", "n",
             "mean_discarded_learner_flops", "mean_selection_actor_flops")]
    for name, cohort in walker.items():
        for strategy, value in cohort["strategy_means"].items():
            rows.append((
                name, strategy, value, cohort["n_training_comparisons"],
                cohort.get("mean_discarded_learner_flops", {}).get(strategy),
                cohort.get("mean_selection_actor_flops", {}).get(strategy),
            ))
    write_csv(output / "walker2d_search.csv", rows)

    four = read_json("mt50_live_four_candidate.json")
    rows = [("strategy", "n", "heldout_success_pct", "charged_pflop", "returned_steps_m", "all_steps_m")]
    for key, label in (
        ("delayed", "Delayed growth (rank-100 at 6M)"),
        ("paid", "Live architecture search (4->2->1)"),
        ("compact", "Compact actor from initialization"),
        ("plain2", "Fixed depth 2 from initialization"),
    ):
        sm = four["strategy_means"][key]
        rows.append((label, four["n_starts"], four["mean_success_pct"][key],
                     sm["charged_pf"], sm["returned_steps_m"], sm["all_steps_m"]))
    rows.append(("Selected architecture trained directly (derived)", four["n_starts"],
                 four["mean_success_pct"]["selected_direct"], "", "", ""))
    write_csv(output / "mt50_four_candidate.csv", rows)

    sup = read_json("supplement_timing_walker.json")
    tc = sup["mt50_timing_confirmation"]
    write_csv(output / "mt50_timing_confirmation.csv", [
        ("schedule", "n", "heldout_success_pct", "learner_flops", "adam_steps"),
        ("4M and 6M", tc["paired_starts"], tc["earlier"]["success_pct"],
         tc["earlier"]["learner_flops"], tc["earlier"]["total_adam_steps"]),
        ("4M and 8M", tc["paired_starts"], tc["later"]["success_pct"],
         tc["later"]["learner_flops"], tc["later"]["total_adam_steps"]),
    ])
    wk = sup["walker_same_budget"]
    write_csv(output / "walker2d_fresh.csv", [
        ("strategy", "n", "mean_heldout_return"),
        *((k, wk["paired_starts"], v) for k, v in wk["mean_heldout_return"].items()),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "paper")
    args = parser.parse_args()
    figures, tables = (args.output / part for part in ("figures", "tables"))
    for directory in (figures, tables):
        directory.mkdir(parents=True, exist_ok=True)
    from build_paper_figures import render_all

    render_all(figures)
    build_tables(tables)


if __name__ == "__main__":
    main()
