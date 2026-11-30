# Matched MT10 initialization ablation

This follow-up tests whether the published width-400 Grow 1→4 schedule
benefits from identity initialization at all three insertions. The published
identity runs record a different worker checksum from the released runner.
Both arms used one frozen copy of the released runner at commit `e8c3ebd`.

Each of the five original seeds trains one identity and one random run for
3M environment steps. Both arms start at width 400 and depth 1. The insertion
steps are 0.5M, 1M and 1.5M. The script uses the original goal split and
alternates arm order by seed.

## Results

| Seed | Identity | Random | Difference (pp) |
| --- | ---: | ---: | ---: |
| 1 | 91% | 70% | +21 |
| 2 | 90% | 79% | +11 |
| 3 | 78% | 76% | +2 |
| 4 | 81% | 74% | +7 |
| 5 | 82% | 70% | +12 |
| **Mean** | **84.4%** | **73.8%** | **+10.6** |

The paired 95% Student t interval is **[1.9, 19.3] pp**. Each run used 3M
training environment steps and 0.201 estimated learner PFLOP. All ten runs
used the same held-out assessment protocol with ten goals per task.

Per-episode held-out outcomes matched in every pair at initialization and
at the 0.5M-step evaluation before the first insertion. At the 1.5M-step
evaluation before the third insertion, identity reached 63.6% and random
reached 42.4%. At the endpoint, the mean gains were 58 pp on side peg
insertion, 38 pp on push and 10 pp on pick-and-place. Both arms scored 100%
on the other seven tasks.

All 15 identity insertions preserved the action mean on the logged probes.
All 15 random insertions changed it. Both arms preserved existing Adam state
and critic parameters at insertion. This comparison isolates the choice of
initialization for the width-400 Grow 1→4 schedule. The depth-search
comparison uses the earlier grid and equal-budget search baselines.

Three process crashes interrupted initial attempts for seed 4 identity,
seed 5 identity and seed 5 random. Each completed on its second attempt with
the same configuration. The summary includes all five prespecified pairs.

[Results and evidence](results.json) contains the paired summary and the
successful attempts' held-out outcomes, insertion checks and rollout
parameter counts. In each evaluation, one binary string represents one
held-out goal index across tasks in the listed order. Entries in
`rollout_actor_parameters` correspond to consecutive 100,000-step rollouts.

## Run on one GPU

Use a Linux Python 3.12 environment with the repository's
`runner/resolved.lock` installed. The script checks package versions and
confirms CUDA access before creating an output directory. Set the output
directory outside the repository.

```bash
MT10_PY=/path/to/venv/bin/python
MT10_OUT=/path/to/mt10-matched-ablation-runs

"$MT10_PY" extras/mt10-init-ablation/ablation.py plan
"$MT10_PY" extras/mt10-init-ablation/ablation.py train --gpu 0 --out "$MT10_OUT"
```

The ten runs are sequential. Run the same command to resume. A completed
run is audited and reused. An incomplete run is retained, and its retry
uses a fresh directory.

## Read the results

The training command writes `report.json` after all ten endpoints pass
the audit. It contains held-out success, estimated learner PFLOPs and a
paired 95% interval on the five identity-minus-random differences.

```bash
python3.12 extras/mt10-init-ablation/ablation.py report --out "$MT10_OUT"
python3.12 extras/mt10-init-ablation/ablation.py export --out "$MT10_OUT" > /tmp/mt10-init-ablation-results.json
cmp /tmp/mt10-init-ablation-results.json extras/mt10-init-ablation/results.json
```

The audit verifies the runner files, configurations, goal splits, three
logged insertions and 3M-step endpoints. The output directory keeps
`campaign.json` with source checksums and the package versions, and
`attempts/` with the worker logs and checkpoints.
