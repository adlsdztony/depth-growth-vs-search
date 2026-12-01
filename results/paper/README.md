# Submission data

Run `python3 analysis/build_submission.py` from the repository root to
render the four vector figures and export numeric tables to `build/paper/`.
No GPU, simulator, training job, or private run archive is needed. See
[`manifest.json`](manifest.json) for the mapping from output files to data
and training recipes. Empty recipe lists indicate historical aggregate data
without a corresponding release recipe.

- **MT10:** `mt10_aggregates.json` can be regenerated from the historical
  `results/runs/` logs with
  `python3 analysis/export_mt10_aggregates.py --output results/paper/mt10_aggregates.json`.
  Its replay ties the training interaction budget, not the estimated FLOP budget.
  The historical depth-three initialization contrast is separate from
  the matched Grow 1→4 rerun in `mt10_initialization_matched.json`, which
  links to its pinned source and supplies the manuscript’s initialization results.
- **MT50:** The main comparison curve records strategy-level means on the
  shared observed online training grid; held-out endpoints are a separate
  stream. The paid-search curve begins at selection, with discarded learners
  and development forwards charged. The compact-control and timing inputs
  record independent comparison counts where available.
- **Walker2d:** Timing and search JSON files hold cohort means. The two-rung
  and one-rung comparisons in the fresh cohort reuse the same growth and
  shallow controls.
- **Paper tables:** `numeric_tables.json` records the published display
  precision for three archived tables. Other tables are exported directly
  from aggregate records. These exports do not reconstruct per-run values.

Compare strategies within each benchmark and protocol. The historical MT10
learner-cost estimate is not the same accounting convention used in MT50
and Walker2d. Rebuilding from archived aggregates reproduces the presentation,
not the original learning runs.
