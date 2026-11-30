# Matched MT10 initialization ablation

This follow-up tests whether the published width-400 Grow 1→4 schedule
benefits from identity initialization at all three insertions. The published
identity runs record a different worker checksum from the released runner.
This campaign reruns both arms from one frozen copy of the released runner.

Each of the five original seeds trains one identity and one random run for
3M environment steps. Both arms start at width 400 and depth 1. The insertion
steps are 0.5M, 1M and 1.5M. The script uses the original goal split and
alternates arm order by seed.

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
```

The audit verifies the runner files, configurations, goal splits, three
logged insertions and 3M-step endpoints. The output directory keeps
`campaign.json` with source checksums and the package versions, and
`attempts/` with the worker logs and checkpoints.
