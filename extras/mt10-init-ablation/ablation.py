"""Run and audit the matched width-400 MT10 initialization ablation."""

import argparse
import fcntl
import hashlib
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
from importlib import metadata
from itertools import count
from pathlib import Path


SEEDS = (1, 2, 3, 4, 5)
ARMS = ("identity", "random")
GROW_AT = (500_000, 1_000_000, 1_500_000)
STEPS = 3_000_000
ROLLOUT = 100_000
EVAL_EVERY = 500_000
T95 = 2.7764451051977987  # Paired t interval with four degrees of freedom.


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes(runner):
    return {
        path.relative_to(runner).as_posix(): file_hash(path)
        for path in sorted(runner.rglob("*"))
        if path.is_file()
    }


def config_for(repo, seed, arm):
    run_id = f"grow_w400_d1_g500k-1000k-1500k_s{seed}"
    source = repo / "results" / "runs" / run_id / "config.json"
    config = read_json(source)
    if arm == "random":
        config.update(insert=arm, run_id=f"grow_w400_d1_g500k-1000k-1500k_rand_s{seed}")
    return config


def plan():
    for seed in SEEDS:
        arms = ARMS if seed % 2 else ARMS[::-1]
        for arm in arms:
            yield seed, arm


def check_dependencies(lock):
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Run training with the study's Python 3.12 environment")
    pins = dict(re.findall(r"^([\w.-]+)==([^\s;]+)", lock.read_text(), re.MULTILINE))
    mismatches = []
    for name, version in pins.items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = "missing"
        if installed != version:
            mismatches.append(f"{name}=={version} (installed: {installed})")
    if mismatches:
        raise ValueError("Runner lock mismatch: " + ", ".join(mismatches))
    return pins


def gpu_uuid(device):
    result = subprocess.run(
        ["nvidia-smi", "-i", device, "--query-gpu=uuid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )
    uuid = result.stdout.strip()
    if not re.fullmatch(r"GPU-[a-f0-9-]+", uuid):
        raise ValueError(f"Expected one physical GPU UUID, got {uuid!r}")
    subprocess.run(
        [sys.executable, "-c", "import torch; torch.empty(1, device='cuda:0')"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": uuid}, check=True,
    )
    return uuid


def frozen_runner(repo, out, uuid, pins):
    path = out / "campaign.json"
    runner = out / "runner"
    config = {
        "runner_tree": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD:runner"], text=True
        ).strip(),
        "python_version": sys.version,
        "locked_dependencies": pins,
        "gpu_uuid": uuid,
        "order": [list(case) for case in plan()],
    }
    if path.exists():
        saved = read_json(path)
        if any(saved[key] != value for key, value in config.items()):
            raise ValueError("Resume with the original runner, GPU and Python environment")
        if source_hashes(runner) != saved["runner_sha256"]:
            raise ValueError("Frozen runner files differ from the campaign manifest")
        return runner, saved

    archive = subprocess.check_output(["git", "-C", str(repo), "archive", "HEAD", "runner"])
    with tempfile.TemporaryDirectory(dir=out) as temp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(temp, filter="data")
        staged = Path(temp) / "runner"
        config["runner_sha256"] = source_hashes(staged)
        if runner.exists():
            if source_hashes(runner) != config["runner_sha256"]:
                raise ValueError("Existing runner snapshot conflicts with the requested campaign")
        else:
            staged.replace(runner)
    write_json(path, config)
    return runner, config


def finished_cases(out):
    cases = {}
    for path in sorted((out / "attempts").glob("*/runs/*/state.json")):
        state = read_json(path)
        if state["status"] != "completed":
            continue
        campaign = path.parents[2]
        arm = read_json(campaign / "configs" / "effective.json")["insert"]
        key = (state["seed"], arm)
        if key in cases:
            raise ValueError(f"Duplicate completed run for seed {key[0]}, {key[1]}")
        cases[key] = path
    return cases


def audit(repo, manifest, case, state_path):
    seed, arm = case
    state = read_json(state_path)
    campaign = state_path.parents[2]
    config = config_for(repo, seed, arm)
    if read_json(campaign / "configs" / "effective.json") != config:
        raise ValueError(f"{campaign}: configuration differs from the published protocol")
    if any(file_hash(campaign / path) != sha for path, sha in manifest["runner_sha256"].items()):
        raise ValueError(f"{campaign}: runner differs from the campaign snapshot")
    if (
        state["run_id"] != config["run_id"]
        or state["phase"] != "development"
        or state["uuid"] != manifest["gpu_uuid"]
        or state["worker_sha256"] != manifest["runner_sha256"]["sweep_worker.py"]
        or state["training_steps"] != STEPS
        or state["depth"] != 4
    ):
        raise ValueError(f"{campaign}: unexpected endpoint or source metadata")
    logs = state_path.parent
    events = read_jsonl(logs / "growth_events.jsonl")
    if [(e["training_steps"], e["kind"], e["hidden_depth"]) for e in events] != [
        (step, arm, depth) for step, depth in zip(GROW_AT, (2, 3, 4))
    ]:
        raise ValueError(f"{campaign}: expected the three scheduled insertions")
    metrics = read_jsonl(logs / "metrics.jsonl")
    if [row["training_steps"] for row in metrics] != list(range(ROLLOUT, STEPS + 1, ROLLOUT)):
        raise ValueError(f"{campaign}: missing or duplicate rollout metrics")
    success = state["final_success"]
    if not math.isfinite(success) or not 0 <= success <= 1:
        raise ValueError(f"{campaign}: invalid held-out success")
    pflop = sum(
        ROLLOUT * (2 + 16 * 6) * (row["actor_parameters"] + state["critic_parameters"])
        for row in metrics
    ) / 1e15
    return {
        "run_id": state["run_id"],
        "success_pct": 100 * success,
        "learner_pflop": pflop,
        "goal_split": read_json(logs / "reset_split.json"),
    }


def report(repo, out):
    manifest = read_json(out / "campaign.json")
    complete = finished_cases(out)
    missing = set(plan()) - complete.keys()
    if missing:
        raise ValueError(f"Campaign is incomplete. Missing seed/arm pairs: {sorted(missing)}")
    rows = []
    for seed in SEEDS:
        results = {arm: audit(repo, manifest, (seed, arm), complete[seed, arm]) for arm in ARMS}
        identity, random = results["identity"], results["random"]
        if identity.pop("goal_split") != random.pop("goal_split"):
            raise ValueError(f"Seed {seed}: goal splits differ between arms")
        rows.append({
            "seed": seed,
            **results,
            "identity_minus_random_pp": identity["success_pct"] - random["success_pct"],
        })
    differences = [row["identity_minus_random_pp"] for row in rows]
    mean = statistics.mean(differences)
    half_interval = T95 * statistics.stdev(differences) / math.sqrt(len(rows))
    return {
        "width": 400,
        "training_steps_per_run": STEPS,
        "insertion_steps": GROW_AT,
        "runner_tree": manifest["runner_tree"],
        "worker_sha256": manifest["runner_sha256"]["sweep_worker.py"],
        "pairs": rows,
        "mean_success_pct": {
            arm: statistics.mean(row[arm]["success_pct"] for row in rows) for arm in ARMS
        },
        "mean_identity_minus_random_pp": mean,
        "paired_95_ci_pp": [mean - half_interval, mean + half_interval],
    }


def export_results(repo, out):
    summary = report(repo, out)
    task_names = None
    test_goals = 10
    runs = []
    for (seed, arm), path in sorted(finished_cases(out).items()):
        state = read_json(path)
        if task_names is None:
            task_names = state["task_names"]
        if state["task_names"] != task_names or state["test_goal_count_per_task"] != test_goals:
            raise ValueError(f"{path.parent}: unexpected task order or held-out goal count")
        evaluations = read_jsonl(path.with_name("evaluations.jsonl"))
        if [row["training_steps"] for row in evaluations] != list(range(0, STEPS + 1, EVAL_EVERY)):
            raise ValueError(f"{path.parent}: unexpected evaluation schedule")
        panels = []
        for row in evaluations:
            episodes = row["episode_success"]
            if len(episodes) != 3 * test_goals:
                raise ValueError(f"{path.parent}: unexpected evaluation episode count")
            held_out = episodes[-test_goals:]
            if any(len(goal) != len(task_names) or set(goal) - {0, 1} for goal in held_out):
                raise ValueError(f"{path.parent}: invalid held-out outcomes")
            if not math.isclose(sum(map(sum, held_out)) / (test_goals * len(task_names)), row["success_test"]):
                raise ValueError(f"{path.parent}: logged held-out score differs from episode outcomes")
            panels.append({
                "training_steps": row["training_steps"],
                "held_out_outcomes": ["".join(str(int(value)) for value in goal) for goal in held_out],
            })
        if evaluations[-1]["success_test"] != state["final_success"]:
            raise ValueError(f"{path.parent}: held-out endpoint differs from state.json")
        runs.append({
            "seed": seed,
            "initialization": arm,
            "run_id": state["run_id"],
            "successful_attempt": int(path.parents[2].name.rsplit("-", 1)[-1]),
            "critic_parameters": state["critic_parameters"],
            "rollout_actor_parameters": [
                row["actor_parameters"] for row in read_jsonl(path.with_name("metrics.jsonl"))
            ],
            "evaluations": panels,
            "insertions": [
                {key: event[key] for key in (
                    "training_steps", "kind", "hidden_depth", "mean_max_error", "std_max_error",
                    "critic_max_error", "survivor_adam_preserved", "critic_tensors_preserved",
                )}
                for event in read_jsonl(path.with_name("growth_events.jsonl"))
            ],
        })
    return {
        "summary": summary,
        "held_out_goals_per_task": test_goals,
        "task_names": task_names,
        "runs": runs,
    }


def train(repo, out, device):
    pins = check_dependencies(repo / "runner" / "resolved.lock")
    uuid = gpu_uuid(device)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner, manifest = frozen_runner(repo, out, uuid, pins)
        complete = finished_cases(out)
        attempts = out / "attempts"
        attempts.mkdir(exist_ok=True)
        for case in plan():
            seed, arm = case
            if case in complete:
                audit(repo, manifest, case, complete[case])
                print(f"Reusing completed seed {seed}, {arm}", flush=True)
                continue
            for attempt in count(1):
                campaign = attempts / f"seed-{seed}-{arm}-attempt-{attempt}"
                if not campaign.exists():
                    break
            print(f"Starting seed {seed}, {arm} (attempt {attempt})", flush=True)
            subprocess.run([
                sys.executable, str(runner / "run_one.py"), "--out", str(campaign),
                "--method", "grow", "--width", "400", "--depth", "1",
                "--grow-at", *map(str, GROW_AT), "--insert", arm, "--seed", str(seed),
                "--steps", str(STEPS), "--eval-every", str(EVAL_EVERY), "--uuid", uuid,
            ], check=True)
            path = campaign / "runs" / config_for(repo, seed, arm)["run_id"] / "state.json"
            if read_json(path)["status"] != "completed":
                raise ValueError(f"{campaign}: worker did not complete the endpoint")
            audit(repo, manifest, case, path)
        write_json(out / "report.json", report(repo, out))
        print(out / "report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    train_args = sub.add_parser("train")
    train_args.add_argument("--out", type=Path, required=True)
    train_args.add_argument("--gpu", default="0", help="NVIDIA device index or UUID, default 0")
    report_args = sub.add_parser("report")
    report_args.add_argument("--out", type=Path, required=True)
    export_args = sub.add_parser("export")
    export_args.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    try:
        if args.command == "plan":
            for seed, arm in plan():
                config = config_for(repo, seed, arm)
                print(seed, arm, config["run_id"], config["grow_at"])
            return
        out = args.out.resolve()
        if out.is_relative_to(repo) or repo.is_relative_to(out):
            raise ValueError("--out must be a separate directory outside the repo")
        if args.command == "train":
            train(repo, out, args.gpu)
        else:
            data = report(repo, out) if args.command == "report" else export_results(repo, out)
            print(json.dumps(data, indent=2, allow_nan=False))
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or exc.stdout or "").strip()
        parser.exit(1, f"{exc}\n{details}\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
