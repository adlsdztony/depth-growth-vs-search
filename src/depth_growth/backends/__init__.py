"""Launch exact training protocols without importing their ML environments."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

_HERE = Path(__file__).resolve().parent
_FIELDS = {
    "mt10": ("method", "depth", "seed", "uuid", "out", "width", "grow_at", "insert",
             "steps", "eval_every", "wall_hours"),
    "mt50": ("out", "seed", "uuid", "mask", "wall_hours", "author", "qualification"),
    "walker2d": ("out", "seed", "mask"),
}
_PROTOCOLS = {"mt10": "metaworld", "mt50": "metaworld", "walker2d": "mujoco"}
_VARIANTS = {"mt50": ("timing_pair", "paid_search"), "walker2d": ("paid_search", "paid_multirung")}


def _arguments(options: dict, protocol: str, variant: str | None) -> list[str]:
    args = []
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if name == "grow_at":
            if not isinstance(value, (list, tuple)):
                raise ValueError("grow_at must be a list of transition counts")
            args.extend([flag, *map(str, value)])
        elif name == "mask" and (protocol == "walker2d" or variant == "paid_search"):
            count = 2 if protocol == "walker2d" else 3
            if not isinstance(value, (list, tuple)) or len(value) != count:
                raise ValueError(f"{protocol} needs a list of {count} taskset masks")
            for mask in value:
                args.extend([flag, str(mask)])
        elif isinstance(value, (str, int, float, Path)) and not isinstance(value, bool):
            args.extend([flag, str(value)])
        else:
            raise ValueError(f"{name} must be a scalar")
    return args


def _has_flag(extra: list[str], name: str) -> bool:
    flag = "--" + name.replace("_", "-")
    return any(arg == flag or arg.startswith(flag + "=") for arg in extra)


def _last_value(extra: list[str], name: str):
    flag = "--" + name.replace("_", "-")
    value = None
    for index, arg in enumerate(extra):
        if arg.startswith(flag + "="):
            value = arg.split("=", 1)[1]
        elif arg == flag and index + 1 < len(extra):
            value = extra[index + 1]
    return value


def launch(recipe: dict, *, root: Path, smoke: bool, extra: list[str]) -> int:
    """Run the selected protocol from this checkout; return its process code."""
    protocol = recipe.get("protocol")
    identifier = recipe.get("recipe_id", protocol or "recipe")
    if recipe.get("kind") != "training" or _PROTOCOLS.get(protocol) != recipe.get("backend") or protocol not in _FIELDS:
        print(f"{identifier}: no native training backend for this recipe", file=sys.stderr)
        return 2
    root = root.resolve()
    extra = list(extra)
    if extra[:1] == ["--"]:
        extra = extra[1:]
    options = dict(recipe.get("options", {}))
    variant = None
    if protocol in _VARIANTS:
        expected = _VARIANTS[protocol]
        variant = options.pop("variant", expected[0])
        if variant not in expected:
            print(f"{identifier}: native {protocol} reproduction supports {', '.join(expected)}, not {variant!r}", file=sys.stderr)
            return 2
    unknown = set(options).difference(_FIELDS[protocol])
    if unknown:
        print(f"{identifier}: unknown backend options {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    defaults = {"out": root / "runs" / (f"{identifier}-smoke" if smoke else identifier)}
    if smoke:
        defaults["seed"] = 1
    if protocol == "mt10":
        script = root / "runner/run_one.py"
        if smoke:
            defaults.update(method="grow", depth=1, grow_at=[2000])
            if (_last_value(extra, "uuid") or options.get("uuid", "cpu")) != "cpu":
                print(f"{identifier}: MT10 smoke forces CPU; use uuid=cpu", file=sys.stderr)
                return 2
            defaults["uuid"] = "cpu"
            # Supplying a fixed method should not carry a default growth event.
            if (_last_value(extra, "method") or options.get("method")) == "fixed":
                defaults.pop("grow_at", None)
    elif protocol == "mt50":
        script = _HERE / ("mt50/paid/campaign.py" if variant == "paid_search" else "mt50/campaign.py")
        defaults["author"] = root / "runner/reference/TOPPO_author"
    else:
        script = _HERE / ("walker/multirung/campaign.py" if variant == "paid_multirung" else "walker/campaign.py")
    if not script.is_file():
        print(f"{identifier}: native runner is missing from this checkout: {script}", file=sys.stderr)
        return 2
    if protocol == "mt10" and smoke:
        options.pop("grow_at", None)
        if _has_flag(extra, "grow_at"):
            values = []
            for n, arg in enumerate(extra):
                if arg.startswith("--grow-at="):
                    values.extend([arg.split("=", 1)[1]])
                elif arg == "--grow-at":
                    for value in extra[n + 1:]:
                        if value.startswith("--"):
                            break
                        values.append(value)
            if not values or any(value not in {"1000", "2000"} for value in values):
                print(f"{identifier}: MT10 smoke grow_at must be 1000 or 2000", file=sys.stderr)
                return 2
    merged = {**defaults, **options}
    merged = {key: value for key, value in merged.items() if not _has_flag(extra, key)}
    try:
        args = _arguments(merged, protocol, variant)
    except ValueError as exc:
        print(f"{identifier}: {exc}", file=sys.stderr)
        return 2
    if smoke:
        args.append("--smoke")
    env = {**os.environ, "PYTHONNOUSERSITE": "1"}
    return subprocess.call([sys.executable, "-B", str(script), *args, *extra], env=env)
