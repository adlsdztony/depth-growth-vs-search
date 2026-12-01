# Native training source

These adapters launch the existing PPO implementations, not rewritten learners.
The release controller does not adopt the experiment cluster's GPU admission,
hostnames, system services, directory conventions, or supervised run queues.
Run training only in a locally reserved allocation. Output directories must
be new; individual outcomes from a reproduction are not the public paper data.

- **MT10:** Uses the existing `runner/run_one.py` and its locked dependencies.
  The smoke keeps the original CPU procedure (3,000 transitions, 1,000-step
  collection quantum); the launcher uses a 2,000-transition insertion by
  default in that smoke instead of the full recipe's insertion times.
- **MT50 timing:** Scientific source is the exact E54 repeat-rank-50 timing
  worker and its local module graph. The learner config SHA-256 is
  `14225c41cfe9f9a03f7e425eabd7af6759dc4e8b3e334f073c13837763d5aa76`;
  grouped-five assessment transport is the common qualified native helper
  (SHA-256 `00821bfeda3284b35ae3fed4a8019b1a9988c7fbad6520dc3b7cfabbc4a17c07`).
  The worker validates Git blobs against the manifest of the vendored TOPPO
  commit `a764969079a05f4ce414fca538f58924052478f6`. The portable launcher retains
  the campaign's arms, schedules, verification and cap. Native smoke uses the
  same real MT50 simulator path and requires Linux, a CUDA GPU and eight CPU
  cores. The native campaign environment reports Python 3.12.14, PyTorch
  2.10.0 with CUDA 12.8, Meta-World 3.0.0, MuJoCo 3.7.0, Gymnasium 1.2.3,
  Tianshou 2.0.0, NumPy 2.4.4, and cloudpickle 3.1.2. These are observed
  versions, not a complete lockfile; qualify a recreated environment with
  the native smoke before running a full comparison.
- **MT50 paid search:** The native controller uses the sealed one-rung
  equal-learner-FLOP selector over plain depths 2, 3 and 5, not the later
  residual-inclusive selector. It resumes the live winner and charges all
  three pilots plus development scoring. Shared modules are byte-identical
  to the timing snapshot; distinct allocator, search and worker modules are
  isolated under `mt50/paid/`. Supply one reserved NVIDIA GPU (initially
  >46,000 MiB free) and three disjoint CPU masks of 6 or 12 IDs each. First
  run native smoke and pass its `search_verified_smoke.json` via
  `--qualification` for each fresh training start. The allocator and handoff
  can be checked offline; the native smoke still needs CUDA. The CPU analysis
  recipe reproduces the released main figure from completed aggregates.
- **Walker2d paid search:** The sealed fresh one-rung protocol is included:
  three equal-cost static pilot candidates, live winner continuation,
  charged discarded pilots and development scoring, and shallow/staged
  controls. The worker, budget and architecture code match the fresh source
  seal; the unmodified normalization, reward lookup and PPO fixture come from
  the same transfer sources. The portable campaign preserves the original
  selection procedure and assertions, replacing host-local path, affinity,
  and admission settings with arguments. It accepts an independent training
  seed per invocation and exactly replays the live winner in smoke mode.
- **Walker2d successive halving:** The sealed two-rung selector runs 3→2→1,
  with an additional disjoint development panel and two live continuation
  checks. It shares the same learner family, candidate menu and deployment
  cap as the one-rung campaign. It reproduces the selector arm, not its
  separately run shallow or staged controls. To repeat their comparison,
  use the same training seed in both the one-rung and two-rung recipes with
  different output directories.

`source.sha256` hashes the unchanged scientific source shipped alongside the
new launchers. From this directory, verify it with `sha256sum -c source.sha256`.
