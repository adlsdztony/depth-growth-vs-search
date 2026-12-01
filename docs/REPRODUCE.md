# Reproduction guide

## Read before running

The three protocols intentionally differ. The public interface preserves these
differences; it does not translate the MT10 estimate into the MT50 ledger.

| Recipe | What it can reproduce | Evaluation and accounting |
| --- | --- | --- |
| `mt10_search` | Historical aggregate and one-rung **log replay** | Distinct held-out goal configurations; estimated learner FLOPs or equal training interactions as labelled |
| `mt10_growth` | Native MT10 identity insertion | Same historical setup; native smoke is a small CPU run, not a reported training replicate |
| `mt50_search` | Aggregate four-candidate ($n=6$) and earlier three-candidate ($n=2$) MT50 selector comparisons | Matched reset keys within one goal bank; charged learner matrix operations plus all selection forwards |
| `mt50_paid_live` | Native one-rung selector over plain depths 2, 3 and 5 (earlier $3{\to}1$ cohort) | All pilot learning and selection forwards are charged; winner continues live |
| `mt50_timing` | Native static-vs-4M/6M compact two-block pair (4M/6M-vs-4M/8M confirmation is reproduced from shipped aggregates) | Same final actor and matched learner cap; the two schedules can collect different numbers of transitions |
| `walker2d_search` | Aggregate one- and two-rung comparisons | Same matched reset panel and total charged cap for each within-start contrast |
| `walker2d_live` | Native one-rung search and corresponding controls | Fixed shallow and staged growth on the same budget; disjoint development and assessment resets |
| `walker2d_multirung` | Native two-rung search | Second disjoint development panel; pair with `walker2d_live` using the same training start |

For exact figures or cells, use the [figure and table manifest](../results/paper/manifest.json).
`depth-growth reproduce --output /tmp/paper --paper` runs the analysis entry point and
compiles LaTeX against just those generated assets. Check `/tmp/paper` for the outputs.
The tests need only the package source for the interface and pure accounting checks:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_interface.py
```

## Native environments

Use the same Python executable for the backend and the public CLI. Install the
paper package editable into each native environment independently. Every training
invocation should write to a new output directory.

- **MT10:** Linux, Python 3.12, and the hash-locked `runner/resolved.lock`. Full
  runs use a CUDA GPU and an explicit training initialization. The original
  `runner/run_one.py` and `scripts/run_study.sh` remain reference entry points.
- **MT50:** Linux, the pinned native TOPPO snapshot and configuration, MuJoCo/
  Meta-World, a CUDA GPU UUID and an eight-CPU affinity allocation. Do not use the
  MT10 environment as a substitute for the native MT50 dependencies. See the
  [adapter notes](../src/depth_growth/backends/PROVENANCE.md) for the observed runtime and its limits. The native smoke checks simulator, update,
  insertion and assessment execution, not paper-scale success. The paid selector
  uses one reserved 48 GiB-class GPU and three non-overlapping CPU masks. Its full
  command requires the same runner's sealed native smoke receipt via
  `--qualification`; see `depth-growth smoke mt50_paid_live -- --help` for flags.
- **Walker2d:** Linux, Python 3.12, bundled Walker2d dependency lock, and the
  CPU Torch build specified by the [adapter notes](../src/depth_growth/backends/PROVENANCE.md).
  Use the [PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu) for `torch==2.10.0+cpu`.
  Run the two-rung selector separately with `walker2d_multirung` and a new output directory.

## Preserve the controls during changes

The same public fields are used to select a protocol, not to coerce all runners
into using one worker or evaluation split. If consolidating native internals,
check the actor and critic outputs at insertion, unchanged Adam state for
incumbent weights, preserved sampling state, matched assessment keys, and
actual accounting at every paid handoff against the frozen native run.
Track selection compute and rollout/evaluation diagnostics separately. Do not
substitute smoke outputs or replaying precomputed candidates for a live result.

## Release checklist

1. Build the tables and PDF from a fresh checkout with no private experiment directories.
2. Run native smoke checks in the documented environments and record which ones passed.
3. Check that every numerical figure/table links to an aggregate input and a recipe.
4. Confirm paper attribution and project license with the collaborators; keep the
   original vendored TOPPO license and notices. Do not change historical Git data.
5. Keep machine launchers, checkpoints, private run receipts and newer individual
   outcomes out of the submission artifact. Tag the exact reviewed revision only
   when it is ready for release.
