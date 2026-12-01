import json
from pathlib import Path
import subprocess
import sys
import unittest

from depth_growth.accounting import PaidSearch
from depth_growth.recipes import load_recipe

ROOT = Path(__file__).resolve().parents[1]

class Interface(unittest.TestCase):
    def test_every_recipe_loads(self):
        files = list((ROOT / "configs").glob("*.toml"))
        self.assertGreaterEqual(len(files), 5)
        for file in files:
            self.assertEqual(load_recipe(ROOT, file.stem)["recipe_id"], file.stem)

    def test_manifest_points_to_named_recipes_and_existing_inputs(self):
        root = ROOT / "results/paper"
        manifest = json.loads((root / "manifest.json").read_text())
        self.assertGreater(len(manifest["artifacts"]), 0)
        for artifact in manifest["artifacts"]:
            for recipe in artifact["recipes"]:
                load_recipe(ROOT, recipe)
            for source in artifact["inputs"]:
                self.assertTrue((root / source).is_file(), source)

    def test_paid_search_does_not_charge_prefix_twice(self):
        self.assertEqual(PaidSearch(40, (8, 3), (1, 1)).total, 53)
        with self.assertRaises(ValueError):
            PaidSearch(40, (-1,), ())

    def test_rejects_path_in_recipe_id(self):
        with self.assertRaises(ValueError):
            load_recipe(ROOT, "../runner")

    def test_analysis_does_not_launch_training(self):
        p = subprocess.run([sys.executable, "-m", "depth_growth", "--root", str(ROOT),
                            "run", "mt10_search"], text=True, capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("log replay", p.stderr)
