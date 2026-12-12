"""Tests for SPEC.md-adjacent benchmark/CLI slice (Slice B).

Scenario generation is pure and tested unconditionally.  Anything
that needs the core ``attention`` package skips cleanly until Slice A
is merged.  No benchmark numbers are asserted; only determinism,
structure, ranges, and the qualitative orderings the design promises
(focused flows finish sooner, trust cuts the fraud share, the floor
keeps active flows above zero).
"""

import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench import benchmark  # noqa: E402


class TestPureScenarioGeneration(unittest.TestCase):
    def test_mixed_scenario_deterministic(self):
        a = benchmark.mixed_scenario(seed=123)
        b = benchmark.mixed_scenario(seed=123)
        self.assertEqual(a, b)
        c = benchmark.mixed_scenario(seed=456)
        self.assertNotEqual(
            [f.size_bytes for f in a.flows], [f.size_bytes for f in c.flows]
        )

    def test_mixed_scenario_shape(self):
        scenario = benchmark.mixed_scenario()
        kinds = [f.kind for f in scenario.flows]
        self.assertEqual(kinds.count("focused"), 6)
        self.assertEqual(kinds.count("visible"), 6)
        self.assertEqual(kinds.count("background"), 12)
        self.assertEqual(len(scenario.signals), scenario.max_ticks)
        for tick_signals in scenario.signals[:5]:
            self.assertEqual(len(tick_signals), len(scenario.flows))
        self.assertTrue(all(f.size_bytes > 0 for f in scenario.flows))
        # Distinct owners: the mixed scenario is about attention, not caps.
        self.assertEqual(
            len({f.owner for f in scenario.flows}), len(scenario.flows)
        )

    def test_honest_signals_do_not_trip_fraud_rules(self):
        # Per-interval semantics (SPEC.md section 3): with one signal
        # per tick, honest dwell <= 2 and interactions <= 30, and
        # invisible flows neither focus nor interact.
        for scenario in (
            benchmark.mixed_scenario(),
            benchmark.focus_shift_scenario(),
        ):
            for tick_signals in scenario.signals:
                for sig in tick_signals:
                    self.assertLessEqual(sig.dwell_s, 2.0)
                    self.assertLessEqual(sig.interactions, 30)
                    if not sig.visible:
                        self.assertFalse(sig.focused)
                        self.assertEqual(sig.interactions, 0)

    def test_fraud_signal_is_maximal_and_implausible(self):
        scenario = benchmark.fraud_scenario()
        fraud_index = [f.kind for f in scenario.flows].index("fraud")
        sig = scenario.signals[1][fraud_index]
        # Maximal raw score, but dwell/interactions far beyond one
        # elapsed tick, so the tracker must flag it.
        self.assertEqual(
            benchmark.raw_attention(
                sig.visible, sig.focused, sig.dwell_s, sig.interactions
            ),
            2.0,
        )
        self.assertGreater(sig.dwell_s, 1 + 1.0)
        self.assertGreater(sig.interactions, 30)

    def test_focus_shift_signal_changes_at_shift_tick(self):
        scenario = benchmark.focus_shift_scenario()
        before = scenario.signals[scenario.shift_tick - 1]
        after = scenario.signals[scenario.shift_tick]
        self.assertTrue(before[0].focused)
        self.assertFalse(before[1].focused)
        self.assertFalse(after[0].focused)
        self.assertTrue(after[1].focused)

    def test_raw_attention_formula(self):
        raw = benchmark.raw_attention
        self.assertEqual(raw(False, True, 30.0, 50), 0.0)  # invisible gates
        self.assertEqual(raw(True, True, 30.0, 20), 2.0)  # maximum
        self.assertAlmostEqual(raw(True, False, 0.0, 0), 0.35)
        self.assertAlmostEqual(raw(True, True, 1.0, 3), 1.0 + 0.5 / 30 + 0.075)

    def test_percentile_nearest_rank(self):
        self.assertEqual(benchmark.percentile([10], 95), 10)
        self.assertEqual(benchmark.percentile([1, 2, 3, 4], 50), 2)
        self.assertEqual(benchmark.percentile([1, 2, 3, 4], 95), 4)
        with self.assertRaises(ValueError):
            benchmark.percentile([], 95)


@unittest.skipUnless(
    benchmark.CORE_AVAILABLE, "core attention package not merged yet"
)
class TestBenchmarkWithCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = benchmark.run_all()

    def test_results_structure_and_labelling(self):
        self.assertTrue(self.results["synthetic"])
        self.assertEqual(self.results["seed"], benchmark.SEED)
        self.assertEqual(
            set(self.results["scenarios"]),
            {"mixed_attention", "fraud", "focus_shift"},
        )

    def test_mixed_attention_helps_focused_without_starving(self):
        mixed = self.results["scenarios"]["mixed_attention"]
        attention, equal = mixed["attention"], mixed["equal_share"]
        self.assertLess(
            attention["focused_mean_completion_ticks"],
            equal["focused_mean_completion_ticks"],
        )
        self.assertGreater(attention["min_allocation_active_bytes"], 0)
        self.assertGreater(equal["min_allocation_active_bytes"], 0)
        for entry in (attention, equal):
            self.assertGreaterEqual(entry["jain_total_bytes_snapshot"], 0.0)
            self.assertLessEqual(entry["jain_total_bytes_snapshot"], 1.0)
            self.assertTrue(
                all(
                    isinstance(v, int) and v > 0
                    for v in entry["focused_completion_ticks"]
                )
            )

    def test_trust_cuts_fraud_share(self):
        fraud = self.results["scenarios"]["fraud"]
        self.assertLess(
            fraud["trust"]["fraud_share_of_allocated"],
            fraud["naive_raw"]["fraud_share_of_allocated"],
        )
        self.assertLessEqual(
            fraud["trust"]["honest_focused_mean_completion_ticks"],
            fraud["naive_raw"]["honest_focused_mean_completion_ticks"],
        )
        self.assertLess(fraud["trust"]["fraud_trust"], 1.0)
        self.assertTrue(fraud["trust"]["fraud_flags"])

    def test_focus_shift_is_followed_quickly(self):
        shift = self.results["scenarios"]["focus_shift"]
        self.assertIsNotNone(shift["ticks_until_new_focus_largest"])
        self.assertGreaterEqual(shift["ticks_until_new_focus_largest"], 0)
        # EMA lag is a few ticks, not tens (SPEC.md sections 4.2, 10).
        self.assertLessEqual(shift["ticks_until_new_focus_largest"], 10)


class TestMissingCoreBehaviour(unittest.TestCase):
    def test_benchmark_main_exit_2_and_writes_nothing_without_core(self):
        if benchmark.CORE_AVAILABLE:
            self.skipTest("core present; missing-core path not exercised")
        before = (
            benchmark.RESULTS_PATH.read_bytes()
            if benchmark.RESULTS_PATH.exists()
            else None
        )
        with redirect_stderr(io.StringIO()):
            code = benchmark.main([])
        self.assertEqual(code, 2)
        after = (
            benchmark.RESULTS_PATH.read_bytes()
            if benchmark.RESULTS_PATH.exists()
            else None
        )
        self.assertEqual(before, after)


class TestCli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(REPO_ROOT / "bin" / "attention"), *args],
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_cli_is_executable(self):
        self.assertTrue(os.access(REPO_ROOT / "bin" / "attention", os.X_OK))

    def test_usage_errors_exit_1(self):
        self.assertEqual(self.run_cli().returncode, 1)
        self.assertEqual(self.run_cli("nope").returncode, 1)
        self.assertEqual(self.run_cli("demo", "extra").returncode, 1)

    def test_demo_exit_code_matches_core_availability(self):
        result = self.run_cli("demo")
        if benchmark.CORE_AVAILABLE:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("synthetic", result.stdout)
            self.assertIn("fraud-tab", result.stdout)
        else:
            self.assertEqual(result.returncode, 2)
            self.assertIn("missing", result.stderr)


if __name__ == "__main__":
    unittest.main()
