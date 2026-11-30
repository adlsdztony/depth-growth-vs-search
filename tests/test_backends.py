from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr
from io import StringIO

from depth_growth import backends


ROOT = Path(__file__).resolve().parents[1]


def _invoke(protocol, backend, *, options=None, smoke=False, extra=()):
    calls = []
    with patch.object(backends.subprocess, "call", side_effect=lambda argv, **kw: calls.append(argv) or 17):
        code = backends.launch({
            "protocol": protocol, "backend": backend, "recipe_id": "test-recipe",
            "kind": "training", "options": options or {},
        }, root=ROOT, smoke=smoke, extra=list(extra))
    return code, calls


class BackendsTests(unittest.TestCase):
    def test_mt10_smoke_uses_an_actual_smoke_insertion(self):
        code, (argv,) = _invoke("mt10", "metaworld", smoke=True,
                                options={"method": "grow", "depth": 1, "grow_at": [500000, 1000000]})
        assert code == 17
        assert argv[:3] == [sys.executable, "-B", str(ROOT / "runner/run_one.py")]
        assert argv[argv.index("--grow-at") + 1] == "2000"
        assert argv[argv.index("--uuid") + 1] == "cpu"
        assert "--smoke" in argv and "500000" not in argv


    def test_mt10_smoke_override_must_hit_a_smoke_boundary(self):
        with redirect_stderr(StringIO()) as err:
            code, calls = _invoke("mt10", "metaworld", smoke=True, extra=("--grow-at", "500000"))
        assert code == 2 and not calls
        assert "1000 or 2000" in err.getvalue()
        code, (argv,) = _invoke("mt10", "metaworld", smoke=True, extra=("--grow-at", "1000"))
        assert code == 17 and argv[-2:] == ["--grow-at", "1000"] and "2000" not in argv


    def test_mt10_full_preserves_growth_schedule(self):
        code, (argv,) = _invoke("mt10", "metaworld", options={"grow_at": [500000, 1000000]},
                                extra=("--", "--uuid=GPU-test", "--seed", "123"))
        assert code == 17 and "--smoke" not in argv
        assert argv[argv.index("--grow-at") + 1:argv.index("--grow-at") + 3] == ["500000", "1000000"]
        assert argv[-3:] == ["--uuid=GPU-test", "--seed", "123"]


    def test_walker_routes_native_paired_campaign(self):
        code, (argv,) = _invoke("walker2d", "mujoco", smoke=True,
                                options={"variant": "paid_search", "mask": ["0,1", "2,3"]})
        assert code == 17 and argv[2].endswith("walker/campaign.py")
        assert argv.count("--mask") == 2 and "--smoke" in argv


    def test_mt50_passes_reference_and_only_named_variant(self):
        code, (argv,) = _invoke("mt50", "metaworld", options={"variant": "timing_pair"},
                                extra=("--uuid", "GPU-example", "--seed", "1234"))
        assert code == 17 and argv[2].endswith("mt50/campaign.py")
        assert argv[argv.index("--author") + 1] == str(ROOT / "runner/reference/TOPPO_author")
        with redirect_stderr(StringIO()) as err:
            code, calls = _invoke("mt50", "metaworld", options={"variant": "residual_inclusive"})
        assert code == 2 and calls == []
        assert "timing_pair" in err.getvalue()

    def test_walker_routes_native_multirung_selector(self):
        code, (argv,) = _invoke("walker2d", "mujoco", smoke=True,
                                options={"variant": "paid_multirung"})
        self.assertEqual(code, 17)
        self.assertTrue(argv[2].endswith("walker/multirung/campaign.py"))

    def test_mt50_timing_plan_matches_sealed_cost_and_schedule(self):
        import json
        import subprocess
        script = ROOT / "src/depth_growth/backends/mt50"
        result = subprocess.run(
            [sys.executable, "-B", "-c",
             "import campaign,json; print(json.dumps([campaign.plan('screen', arm) for arm in campaign.ARMS]))"],
            cwd=script, capture_output=True, check=True, text=True,
        )
        static, staged = json.loads(result.stdout)
        self.assertEqual(static, [[0, 0], 11_500_000, 11284, 1_035_817_650_000_000])
        self.assertEqual(staged, [[4_000_000, 6_000_000], 12_000_000, 11687, 1_034_860_637_500_000])

    def test_mt50_paid_selector_keeps_three_way_protocol(self):
        code, (argv,) = _invoke("mt50", "metaworld", smoke=True,
            options={"variant": "paid_search",
                     "mask": ["0,1,2,3,4,5", "6,7,8,9,10,11", "12,13,14,15,16,17"]})
        assert code == 17 and argv[2].endswith("mt50/paid/campaign.py")
        assert argv.count("--mask") == 3
        assert "--smoke" in argv

    def test_paid_mt50_exact_allocator_and_handoff(self):
        import subprocess
        script = ROOT / "src/depth_growth/backends/mt50/paid"
        code = """
import campaign
import tempfile
from pathlib import Path
from equal_pilot_plan import DEPTHS, PILOT_CAP, CAP, allocate, select
from pilot_handoff import publish_pilot, decide_equal_menu, await_decision
from time import monotonic_ns
p = {d: allocate(d, PILOT_CAP) for d in DEPTHS}
receipts = {}
for d,q in p.items():
    receipts[d] = dict(training_steps=q.steps, adam_steps=q.adam, learner_flops=q.flops,
        episodes=[dict(task_name=str(t), goal_index=g, reset_rng_hash=f"{t}:{g}", length=500,
                       success=int(t*5+g < (101 if d==2 else 100)))
                  for t in range(50) for g in range(5)])
selected = select(receipts)
assert selected["winner"] == 2
assert selected["scores"] == {2: 101, 3: 100, 5: 100}
assert sum(p[d].flops for d in (3, 5)) == 234_458_712_500_000
assert selected["selection_actor_flops"] == 307_900_000_000
assert selected["deployed_transitions"] == p[2].steps + selected["continuation"].steps
assert selected["combined_flops"] == sum(q.flops for q in p.values()) + selected["selection_actor_flops"] + selected["continuation"].flops
assert selected["combined_flops"] + selected["unused_flops"] == CAP
with tempfile.TemporaryDirectory() as tmp:
    dirs = []
    for d in DEPTHS:
        path = Path(tmp)/f"pilot-{d}"
        path.mkdir()
        dirs.append(path)
        receipts[d].update(depth=d, seed=123, run_id=path.name)
        publish_pilot(path, receipts[d])
    result = decide_equal_menu(dirs, 123, depths=DEPTHS, pilot_cap=PILOT_CAP,
                               goals_per_task=5, cap=CAP, coverage=.997)
    assert result["expected_combined_flops"] == selected["combined_flops"]
    for d, path in zip(DEPTHS, dirs, strict=True):
        row = await_decision(path, receipts[d], monotonic_ns()+1_000_000_000, [False])
        assert row["decision"] == ("continue" if d==2 else "discard")
        if d==2:
            assert row["expected_adam_steps"] == p[d].adam + selected["continuation"].adam
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=script,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


    def test_paid_mt50_gpu_admission_uses_only_the_reserved_card(self):
        import subprocess
        script = ROOT / "src/depth_growth/backends/mt50/paid"
        code = r"""
import campaign
from unittest.mock import patch, Mock
campaign.GPU = ('GPU-target',)
def fixture(path):
    return Mock(read_text=lambda: {
        '/proc/meminfo': 'MemAvailable: 200000000 kB\nSwapTotal: 0 kB\n',
        '/proc/pressure/memory': 'some avg10=0.00 avg60=0.00\n',
    }[path])
def check(contexts):
    with patch.object(campaign, 'Path', side_effect=fixture), \
         patch.object(campaign.time, 'sleep'), \
         patch.object(campaign.subprocess, 'check_output', side_effect=[
             '0,GPU-target,48000,0\n1,GPU-other,20000,90\n', contexts,
             '0,180,0\n1,28000,90\n',
         ]):
        return campaign.devices()
assert check('') == {'GPU-target': 'GPU-target'}
assert check('GPU-other,4512,12000\n') == {'GPU-target': 'GPU-target'}
try:
    check('GPU-target,4512,512\n')
except AssertionError as exc:
    assert 'GPU not free' in str(exc)
else:
    raise AssertionError('Target GPU occupied by a real context was admitted')
"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=script,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
