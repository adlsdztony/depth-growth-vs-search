# When to Grow a Policy at Fixed Compute

One artifact for the paper, its aggregate evidence, and the native PPO comparisons.
It distinguishes **the cost of choosing an architecture** from **the effect of training
the same final actor on a different growth schedule**.

## Rebuild the evidence

From the checkout root, with Python 3.11 or newer:

```bash
python -m pip install -e '.[paper]'
depth-growth list
depth-growth reproduce
depth-growth reproduce --paper             # additionally requires Tectonic
```

The default output is `build/paper/`: eleven vector figures, numeric tables, and, with
`--paper`, the canonical `main.pdf` compiled strictly against those freshly generated
figures. Figure and table reproduction is CPU-only, consumes shipped aggregates, and does
not launch training. Each artifact maps to a named recipe in
[the paper manifest](results/paper/manifest.json). For example:

```bash
depth-growth show mt50_search
```

The canonical manuscript is [report/main.tex](report/main.tex). If Tectonic is not
on PATH, pass `--tectonic /path/to/tectonic`; `--offline` uses an existing TeX cache.

## Train or smoke-test a named recipe

Native training is optional and uses separate pinned dependencies. It shares the
public CLI, not a substituted learner. See [REPRODUCE.md](docs/REPRODUCE.md) for
setup, runnable recipes, hardware, and audit requirements. Examples:

```bash
depth-growth smoke mt10_growth -- --out runs/mt10-smoke
depth-growth run mt50_timing -- --out runs/mt50-timing --seed 901 --uuid GPU-...
depth-growth smoke walker2d_live -- --out runs/walker-smoke
```

`mt50_search` and `walker2d_search` map to the published aggregate comparisons (including
the four-candidate MT50 live selector, fresh MT50 timing confirmation, and fresh Walker2d
study). For native retraining, `mt50_paid_live` exposes the earlier three-candidate
one-rung plain-depth selector and `mt50_timing` exposes the static-versus-4M/6M two-block
timing pair; the later four-candidate compact-inclusive selector and 4M/6M-versus-4M/8M
confirmation are reproduced from shipped aggregates in `results/paper/`.
The native Walker2d commands reproduce both one- and two-rung selectors. For their matched
comparison, use the same training start in the one- and two-rung recipes and separate
output directories.

## Find the right part of the artifact

| Location | Contents |
| --- | --- |
| `src/depth_growth/` | Shared CLI, recipe schema, strategy names and cost contract |
| `src/depth_growth/backends/` | Native Meta-World and MuJoCo adapters |
| `configs/` | Named, reviewable recipes and evaluation protocol |
| `analysis/`, `results/paper/` | Figure/table builder, aggregate inputs and provenance |
| `report/`, `tests/` | Canonical LaTeX and reproduction checks |

The original MT10 project remains intact in
[the historical snapshot](https://github.com/adlsdztony/depth-growth-vs-search/tree/9047835b4dd3a6e945d9903e042642988137791f).
Its historical logs and scripts are retained for verification. They are not part of
the aggregate submission figures. New individual training outcomes and checkpoints
are not included in this artifact.

The manuscript's matched MT10 initialization ablation uses the rerun contributed by
Cedric in [PR #2](https://github.com/adlsdztony/depth-growth-vs-search/pull/2),
pinned at `8b62ae20501d044fd4a63c285dd4224f1e12e438`. The manuscript
reports aggregate values only, separately from the original growth-versus-search cohort.
