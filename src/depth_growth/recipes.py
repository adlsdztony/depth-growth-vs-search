"""Schema for immutable, versionable experiment recipes."""
import re
import tomllib
from .accounting import COST_MODELS
from .strategies import STRATEGIES

ID = re.compile(r"^[a-z][a-z0-9_]*$")
BACKENDS = {"mt10": "metaworld", "mt50": "metaworld", "walker2d": "mujoco"}
REQUIRED = {"recipe_id", "kind", "protocol", "backend", "description", "cost_model",
            "strategies", "evaluation", "options"}

def load_recipe(root, name):
    if not ID.fullmatch(name):
        raise ValueError("Use a named recipe from `depth-growth list`.")
    path = root / "configs" / f"{name}.toml"
    with path.open("rb") as f:
        r = tomllib.load(f)
    if set(r) != REQUIRED or r["recipe_id"] != name:
        raise ValueError(f"{name}: keys or ID do not match the recipe schema")
    if r["kind"] not in {"training", "analysis"}:
        raise ValueError(f"{name}: unsupported recipe kind")
    if r["protocol"] not in BACKENDS or BACKENDS[r["protocol"]] != r["backend"]:
        raise ValueError(f"{name}: backend and protocol disagree")
    if r["cost_model"] != COST_MODELS[r["protocol"]]:
        raise ValueError(f"{name}: unknown cost model for protocol")
    if not r["strategies"] or not set(r["strategies"]) <= STRATEGIES:
        raise ValueError(f"{name}: unknown strategy")
    if not all(isinstance(r[k], dict) for k in ("evaluation", "options")):
        raise ValueError(f"{name}: evaluation and options must be tables")
    if r["kind"] == "training" and "live_search" in r["strategies"] and "search_replay" in r["strategies"]:
        raise ValueError(f"{name}: live search cannot be labelled a replay")
    return r
