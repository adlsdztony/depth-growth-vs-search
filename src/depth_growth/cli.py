"""One public entry point for native runs and CPU-only paper reproduction."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .recipes import load_recipe

def repository_root(explicit=None):
    if explicit is not None:
        candidates = (Path(explicit).expanduser().resolve(),)
    else:
        cwd = Path.cwd().resolve()
        candidates = (cwd, *cwd.parents, Path(__file__).resolve().parents[2])
    for root in candidates:
        if (root / "configs").is_dir() and (root / "report").is_dir() and (root / "analysis").is_dir():
            return root
    raise ValueError("Run from the paper checkout, or pass --root PATH before the command.")

def main(argv=None):
    parser = argparse.ArgumentParser(prog="depth-growth", description=__doc__)
    parser.add_argument("--root", type=Path)
    actions = parser.add_subparsers(dest="command", required=True)
    actions.add_parser("list", help="list the released experiment recipes")
    info = actions.add_parser("show", help="explain a recipe's protocol and cost model")
    info.add_argument("recipe")
    for name, desc in [("run", "launch the native recipe"), ("smoke", "run the recipe's brief qualification")]:
        action = actions.add_parser(name, help=desc)
        action.add_argument("recipe")
        action.add_argument("extras", nargs=argparse.REMAINDER, help="pass native arguments after --")
    reproduce = actions.add_parser("reproduce", help="regenerate figures and tables from released aggregates without a GPU")
    reproduce.add_argument("--output", type=Path, default=Path("build/paper"))
    reproduce.add_argument("--paper", action="store_true", help="also compile the canonical PDF with Tectonic")
    reproduce.add_argument("--tectonic", default="tectonic", help="path to the Tectonic executable")
    reproduce.add_argument("--offline", action="store_true", help="use only cached TeX resources with --paper")
    ns = parser.parse_args(argv)
    try:
        root = repository_root(ns.root)
        if ns.command == "list":
            for p in sorted((root / "configs").glob("*.toml")):
                r = load_recipe(root, p.stem)
                print(f"{r['recipe_id']:22} {r['kind']:9} {r['description']}")
            return 0
        if ns.command == "reproduce":
            out = ns.output if ns.output.is_absolute() else root / ns.output
            out = out.resolve()
            if ns.offline and not ns.paper:
                raise ValueError("--offline is only used when compiling --paper")
            status = subprocess.run([sys.executable, str(root / "analysis/build_submission.py"),
                                     "--output", str(out)], cwd=root,
                                    env=dict(os.environ, MPLBACKEND="Agg"), check=False).returncode
            if status or not ns.paper:
                return status
            tool = shutil.which(ns.tectonic)
            if tool is None:
                raise ValueError("Tectonic is required for --paper; pass --tectonic PATH if installed outside PATH.")
            with tempfile.TemporaryDirectory(prefix="depth-growth-tex-") as temp:
                scratch = Path(temp)
                report = scratch / "report"
                report.mkdir()
                for p in (root / "report").iterdir():
                    if p.is_file() and p.suffix in (".tex", ".sty", ".bib", ".cls"):
                        shutil.copyfile(p, report / p.name)
                # Keep source figures available in the isolated TeX build.
                report_figures = root / "report" / "figures"
                if report_figures.is_dir():
                    shutil.copytree(report_figures, report / "figures")
                (scratch / "figures").symlink_to(root / "figures", target_is_directory=True)
                (scratch / "build/paper").mkdir(parents=True)
                for directory in ("figures", "tables"):
                    (scratch / "build/paper" / directory).symlink_to(out / directory, target_is_directory=True)
                flags = ["--only-cached"] if ns.offline else []
                code = subprocess.run([tool, *flags, "--outdir", str(out), "main.tex"], cwd=report).returncode
                if code == 0:
                    print(f"Paper: {out / 'main.pdf'}")
                return code
        recipe = load_recipe(root, ns.recipe)
        if ns.command == "show":
            import json
            print(json.dumps(recipe, indent=2, sort_keys=True))
            return 0
        if recipe["kind"] != "training":
            raise ValueError("This recipe is an analysis or log replay. Use `depth-growth reproduce`.")
        extra = ns.extras[1:] if ns.extras and ns.extras[0] == "--" else ns.extras
        from .backends import launch
        return launch(recipe, root=root, smoke=ns.command == "smoke", extra=extra)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"depth-growth: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
