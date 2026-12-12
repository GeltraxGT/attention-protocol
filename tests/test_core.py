"""Core tests: scoring, fraud trust, allocation fairness invariants."""

import math
import unittest

from attention import (
    Allocator,
    AttentionTracker,
    Flow,
    FraudAssessment,
    Signal,
    equal_share,
    jain_index,
)


def flow(fid, owner=None, demand=10_000):
    return Flow(flow_id=fid, owner=owner or fid, demand=demand)


def signal(fid="a", tick=0, visible=True, focused=True, dwell_s=0.0, interactions=0):
    return Signal(
        flow_id=fid,
        tick=tick,
        visible=visible,
        focused=focused,
        dwell_s=dwell_s,
        interactions=interactions,
    )


class ValidationTests(unittest.TestCase):
    def test_signal_validation(self):
        with self.assertRaises(ValueError):
            signal(tick=-1)
        with self.assertRaises(ValueError):
            signal(dwell_s=-0.5)
        with self.assertRaises(ValueError):
            signal(interactions=-1)

    def test_flow_validation(self):
        with self.assertRaises(ValueError):
            flow("a", demand=-1)

    def test_fraud_assessment_validation_and_flag_sorting(self):
        with self.assertRaises(ValueError):
            FraudAssessment("a", 0.01, ())
        with self.assertRaises(ValueError):
            FraudAssessment("a", 1.5, ())
        assessment = FraudAssessment("a", 0.5, ("b_flag", "a_flag", "b_flag"))
        self.assertEqual(assessment.flags, ("a_flag", "b_flag"))

    def test_allocator_validation(self):
        with self.assertRaises(ValueError):
            Allocator(0)
        with self.assertRaises(ValueError):
            Allocator(-10)
        with self.assertRaises(ValueError):
            Allocator(100, floor_fraction=-0.1)
        with self.assertRaises(ValueError):
            Allocator(100, floor_fraction=1.1)
        with self.assertRaises(ValueError):
            Allocator(100, max_share=0)
        with self.assertRaises(ValueError):
            Allocator(100, max_share=1.1)
        with self.assertRaises(ValueError):
            Allocator(100, max_owner_share=0)
        with self.assertRaises(ValueError):
            Allocator(100, max_owner_share=2)

    def test_dataclasses_are_frozen(self):
        with self.assertRaises(Exception):
            signal().tick = 5
        with self.assertRaises(Exception):
            flow("a").demand = 5


class TrackerScoringTests(unittest.TestCase):
    def test_first_signal_sets_ema_focused_max(self):
        tracker = AttentionTracker()
        score = tracker.update(signal(dwell_s=30, interactions=20))
        self.assertAlmostEqual(score, 2.0)  # 1.0 + 0.5 + 0.5, trust 1.0

    def test_dwell_and_interactions_are_capped(self):
        tracker = AttentionTracker()
        # dwell/interactions far beyond caps, but within fraud limits:
        # elapsed large so no fraud flags.
        tracker.update(signal(tick=0))
        score = tracker.update(signal(tick=1000, dwell_s=900, interactions=900))
        raw = 2.0
        expected_ema = 0.35 * raw + 0.65 * 1.0
        self.assertAlmostEqual(score, expected_ema)

    def test_unfocused_visible_base(self):
        tracker = AttentionTracker()
        self.assertAlmostEqual(tracker.update(signal(focused=False)), 0.35)

    def test_invisible_scores_zero_raw(self):
        tracker = AttentionTracker()
        self.assertAlmostEqual(
            tracker.update(signal(visible=False, focused=False)), 0.0
        )

    def test_ema_blends_toward_new_raw(self):
        tracker = AttentionTracker(alpha=0.5)
        tracker.update(signal(tick=0, dwell_s=0))  # raw 1.0
        score = tracker.update(
            signal(tick=1, visible=False, focused=False)
        )  # raw 0
        self.assertAlmostEqual(score, 0.5)

    def test_unknown_flow_defaults(self):
        tracker = AttentionTracker()
        self.assertEqual(tracker.score("nope"), 0.0)
        self.assertEqual(tracker.trust("nope"), 1.0)
        assessment = tracker.assessment("nope")
        self.assertEqual(assessment.trust, 1.0)
        self.assertEqual(assessment.flags, ())

    def test_score_matches_update_return(self):
        tracker = AttentionTracker()
        returned = tracker.update(signal(dwell_s=15, interactions=10))
        self.assertAlmostEqual(returned, tracker.score("a"))


class FraudTests(unittest.TestCase):
    def test_invisible_interaction(self):
        tracker = AttentionTracker()
        tracker.update(signal(visible=False, focused=False, interactions=3))
        self.assertEqual(tracker.assessment("a").flags, ("invisible_interaction",))
        self.assertAlmostEqual(tracker.trust("a"), 0.6)

    def test_focused_invisible(self):
        tracker = AttentionTracker()
        tracker.update(signal(visible=False, focused=True))
        self.assertEqual(tracker.assessment("a").flags, ("focused_invisible",))
        self.assertAlmostEqual(tracker.trust("a"), 0.6)

    def test_dwell_exceeds_elapsed(self):
        tracker = AttentionTracker()
        tracker.update(signal(tick=0, dwell_s=0))
        tracker.update(signal(tick=1, dwell_s=5))  # 5 > 1 + 1
        self.assertIn("dwell_exceeds_elapsed", tracker.assessment("a").flags)
        self.assertAlmostEqual(tracker.trust("a"), 0.6)

    def test_dwell_within_elapsed_is_clean(self):
        tracker = AttentionTracker()
        tracker.update(signal(tick=0, dwell_s=0))
        tracker.update(signal(tick=10, dwell_s=11))  # 11 <= 10 + 1
        self.assertEqual(tracker.assessment("a").flags, ())
        self.assertEqual(tracker.trust("a"), 1.0)

    def test_superhuman_interaction_rate(self):
        tracker = AttentionTracker()
        tracker.update(signal(interactions=31))  # > 30 * 1
        self.assertEqual(
            tracker.assessment("a").flags, ("superhuman_interaction_rate",)
        )

    def test_interaction_rate_scales_with_elapsed(self):
        tracker = AttentionTracker()
        tracker.update(signal(tick=0))
        tracker.update(signal(tick=10, interactions=300))  # 300 <= 30*10
        self.assertEqual(tracker.assessment("a").flags, ())

    def test_multiple_rules_one_signal_decay_once_and_flags_sorted(self):
        tracker = AttentionTracker()
        tracker.update(
            signal(visible=False, focused=True, interactions=100)
        )
        assessment = tracker.assessment("a")
        self.assertEqual(
            assessment.flags,
            (
                "focused_invisible",
                "invisible_interaction",
                "superhuman_interaction_rate",
            ),
        )
        self.assertAlmostEqual(tracker.trust("a"), 0.6)  # one decay, not three

    def test_trust_decays_to_floor(self):
        tracker = AttentionTracker()
        for tick in range(30):
            tracker.update(
                signal(tick=tick, visible=False, focused=True, interactions=1)
            )
        self.assertEqual(tracker.trust("a"), 0.05)

    def test_trust_recovers_on_clean_signals_capped_at_one(self):
        tracker = AttentionTracker()
        tracker.update(signal(tick=0, visible=False, focused=True))
        self.assertAlmostEqual(tracker.trust("a"), 0.6)
        tracker.update(signal(tick=1))
        self.assertAlmostEqual(tracker.trust("a"), 0.62)
        for tick in range(2, 60):
            tracker.update(signal(tick=tick))
        self.assertEqual(tracker.trust("a"), 1.0)

    def test_flags_accumulate_across_signals(self):
        tracker = AttentionTracker()
        tracker.update(signal(tick=0, visible=False, focused=True))
        tracker.update(signal(tick=1, interactions=100))
        self.assertEqual(
            tracker.assessment("a").flags,
            ("focused_invisible", "superhuman_interaction_rate"),
        )

    def test_fraud_reduces_effective_score(self):
        honest = AttentionTracker()
        honest.update(signal(dwell_s=30, interactions=20))
        fraud = AttentionTracker()
        # Same raw attention, but dwell claimed impossibly fast.
        fraud.update(signal(tick=0))
        fraud.update(signal(tick=1, dwell_s=30, interactions=20))
        self.assertLess(fraud.score("a"), honest.score("a"))


class AllocationInvariantTests(unittest.TestCase):
    def test_all_ids_present_inactive_get_zero(self):
        alloc = Allocator(1000).allocate(
            [flow("a"), flow("b", demand=0), flow("c")],
            {"a": 1.0, "b": 5.0, "c": 0.0},
        )
        self.assertEqual(set(alloc), {"a", "b", "c"})
        self.assertEqual(alloc["b"], 0)

    def test_sum_bounds_and_work_conserving(self):
        flows = [flow("a"), flow("b"), flow("c")]
        alloc = Allocator(1000).allocate(flows, {"a": 2.0, "b": 0.35, "c": 0.0})
        self.assertEqual(sum(alloc.values()), 1000)

    def test_sum_capped_by_total_demand(self):
        flows = [flow("a", demand=100), flow("b", demand=50)]
        alloc = Allocator(1000).allocate(flows, {"a": 1.0, "b": 1.0})
        self.assertEqual(alloc, {"a": 100, "b": 50})

    def test_no_active_flows(self):
        alloc = Allocator(100).allocate([flow("a", demand=0)], {"a": 1.0})
        self.assertEqual(alloc, {"a": 0})
        self.assertEqual(Allocator(100).allocate([], {}), {})

    def test_starvation_bound_floor_pool_covers_active_count(self):
        # Floor pool = 0.25 * 100 = 25 >= 10 active flows: nobody gets 0,
        # even with a zero score against a maximally focused rival.
        flows = [flow("focused")] + [flow(f"bg{i}") for i in range(9)]
        scores = {"focused": 2.0}
        alloc = Allocator(100).allocate(flows, scores)
        for fid, amount in alloc.items():
            self.assertGreaterEqual(amount, 1, fid)
        self.assertLessEqual(sum(alloc.values()), 100)

    def test_background_yields_but_not_zero(self):
        flows = [flow("focused"), flow("background")]
        alloc = Allocator(1000, max_share=1.0, max_owner_share=1.0).allocate(
            flows, {"focused": 2.0, "background": 0.0}
        )
        self.assertGreater(alloc["background"], 0)
        # Background keeps its floor share (125) and yields the rest.
        self.assertEqual(alloc["background"], 125)
        self.assertGreater(alloc["focused"], alloc["background"])

    def test_focused_gets_more_than_unfocused_gets_more_than_background(self):
        flows = [flow("focused"), flow("visible"), flow("background")]
        alloc = Allocator(3000).allocate(
            flows, {"focused": 2.0, "visible": 0.85, "background": 0.0}
        )
        self.assertGreater(alloc["focused"], alloc["visible"])
        self.assertGreater(alloc["visible"], alloc["background"])
        self.assertGreater(alloc["background"], 0)
        self.assertEqual(sum(alloc.values()), 3000)

    def test_all_zero_scores_split_remainder_equally(self):
        flows = [flow("a"), flow("b"), flow("c"), flow("d")]
        alloc = Allocator(1000).allocate(flows, {})
        self.assertEqual(sum(alloc.values()), 1000)
        self.assertLessEqual(max(alloc.values()) - min(alloc.values()), 1)

    def test_negative_scores_treated_as_zero(self):
        flows = [flow("a"), flow("b")]
        alloc = Allocator(1000, max_share=1.0, max_owner_share=1.0).allocate(flows, {"a": -5.0, "b": 1.0})
        self.assertEqual(alloc["a"], 125)  # floor only
        self.assertGreater(alloc["b"], alloc["a"])

    def test_missing_scores_default_zero(self):
        flows = [flow("a"), flow("b")]
        alloc = Allocator(1000, max_share=1.0, max_owner_share=1.0).allocate(flows, {"a": 1.0})
        self.assertEqual(alloc["b"], 125)


class CapTests(unittest.TestCase):
    def test_per_flow_cap_and_redistribution(self):
        # a wants everything; cap is ceil(0.6*1000)=600, excess goes to b
        # even though b has zero score (work-conserving).
        flows = [flow("a"), flow("b")]
        alloc = Allocator(1000).allocate(flows, {"a": 100.0, "b": 0.0})
        self.assertEqual(alloc["a"], 600)
        self.assertEqual(alloc["b"], 400)
        self.assertEqual(sum(alloc.values()), 1000)

    def test_caps_can_prevent_full_utilisation(self):
        # Three flows each capped at 100 of 1000: sum stops at 300.
        flows = [flow("a"), flow("b"), flow("c")]
        alloc = Allocator(1000, max_share=0.1, max_owner_share=1.0).allocate(
            flows, {"a": 1.0, "b": 1.0, "c": 1.0}
        )
        self.assertEqual(sum(alloc.values()), 300)
        self.assertTrue(all(v <= 100 for v in alloc.values()))

    def test_lone_flow_gets_full_capacity(self):
        alloc = Allocator(1000).allocate([flow("only")], {"only": 0.0})
        self.assertEqual(alloc["only"], 1000)

    def test_lone_owner_many_flows_can_use_full_link(self):
        flows = [flow("a", owner="solo"), flow("b", owner="solo")]
        alloc = Allocator(1000, max_share=1.0).allocate(
            flows, {"a": 1.0, "b": 0.0}
        )
        self.assertEqual(sum(alloc.values()), 1000)

    def test_owner_sybil_cap(self):
        # One owner splitting into 9 flows does not multiply its share:
        # owner cap ceil(0.8*1000)=800, the honest flow keeps >= 200.
        flows = [flow(f"sybil{i}", owner="attacker") for i in range(9)]
        flows.append(flow("honest", owner="honest"))
        scores = {f"sybil{i}": 2.0 for i in range(9)}
        scores["honest"] = 2.0
        alloc = Allocator(1000, max_share=1.0).allocate(flows, scores)
        attacker_total = sum(alloc[f"sybil{i}"] for i in range(9))
        self.assertLessEqual(attacker_total, 800)
        self.assertGreaterEqual(alloc["honest"], 200)
        self.assertEqual(sum(alloc.values()), 1000)

    def test_owner_cap_redistributes_to_other_owners(self):
        flows = [
            flow("a1", owner="a"),
            flow("a2", owner="a"),
            flow("b1", owner="b"),
        ]
        alloc = Allocator(1000, max_share=1.0, max_owner_share=0.5).allocate(
            flows, {"a1": 10.0, "a2": 10.0, "b1": 0.0}
        )
        self.assertLessEqual(alloc["a1"] + alloc["a2"], 500)
        self.assertEqual(alloc["b1"], 500)
        self.assertEqual(sum(alloc.values()), 1000)

    def test_cap_never_below_floor_share(self):
        # Floor pool is the whole link: each flow's floor is 500, above the
        # 0.4*1000=400 per-flow cap; the floor wins.
        flows = [flow("a"), flow("b")]
        alloc = Allocator(1000, floor_fraction=1.0, max_share=0.4).allocate(
            flows, {"a": 10.0, "b": 0.0}
        )
        self.assertEqual(alloc, {"a": 500, "b": 500})

    def test_demand_cap_redistributes(self):
        flows = [flow("small", demand=10), flow("big")]
        alloc = Allocator(1000, max_share=1.0, max_owner_share=1.0).allocate(flows, {"small": 100.0, "big": 1.0})
        self.assertEqual(alloc["small"], 10)
        self.assertEqual(alloc["big"], 990)

    def test_unused_floor_returns_to_pool(self):
        # b needs only 10 of its 125 floor; the rest is not stranded.
        flows = [flow("a"), flow("b", demand=10)]
        alloc = Allocator(1000, max_share=1.0, max_owner_share=1.0).allocate(
            flows, {"a": 1.0, "b": 0.0}
        )
        self.assertEqual(alloc["b"], 10)
        self.assertEqual(sum(alloc.values()), 1000)


class DeterminismTests(unittest.TestCase):
    def test_allocate_is_deterministic(self):
        flows = [flow("c"), flow("a"), flow("b")]
        scores = {"a": 1.0, "b": 1.0, "c": 1.0}
        first = Allocator(100).allocate(flows, scores)
        for _ in range(5):
            self.assertEqual(Allocator(100).allocate(flows, scores), first)

    def test_rounding_ties_broken_by_flow_id(self):
        # 100 bytes, 3 equal flows: the spare byte goes to "a".
        flows = [flow("c"), flow("b"), flow("a")]
        alloc = Allocator(100, floor_fraction=0.0, max_share=1.0,
                          max_owner_share=1.0).allocate(
            flows, {"a": 1.0, "b": 1.0, "c": 1.0}
        )
        self.assertEqual(alloc, {"a": 34, "b": 33, "c": 33})

    def test_input_order_does_not_change_result(self):
        scores = {"a": 2.0, "b": 0.5, "c": 0.0, "d": 1.0}
        forward = Allocator(999).allocate(
            [flow("a"), flow("b"), flow("c"), flow("d")], scores
        )
        reverse = Allocator(999).allocate(
            [flow("d"), flow("c"), flow("b"), flow("a")], scores
        )
        self.assertEqual(forward, reverse)


class EqualShareTests(unittest.TestCase):
    def test_equal_split(self):
        flows = [flow("a"), flow("b"), flow("c"), flow("d")]
        self.assertEqual(
            equal_share(1000, flows),
            {"a": 250, "b": 250, "c": 250, "d": 250},
        )

    def test_demand_capped_and_work_conserving(self):
        flows = [flow("a", demand=10), flow("b"), flow("c")]
        alloc = equal_share(1000, flows)
        self.assertEqual(alloc["a"], 10)
        self.assertEqual(sum(alloc.values()), 1000)
        self.assertLessEqual(abs(alloc["b"] - alloc["c"]), 1)

    def test_inactive_gets_zero_and_total_demand_bound(self):
        flows = [flow("a", demand=0), flow("b", demand=30), flow("c", demand=30)]
        self.assertEqual(equal_share(1000, flows), {"a": 0, "b": 30, "c": 30})

    def test_deterministic_ties_by_flow_id(self):
        flows = [flow("c"), flow("b"), flow("a")]
        self.assertEqual(equal_share(100, flows), {"a": 34, "b": 33, "c": 33})

    def test_empty_and_zero_capacity(self):
        self.assertEqual(equal_share(100, []), {})
        self.assertEqual(equal_share(0, [flow("a")]), {"a": 0})


class JainTests(unittest.TestCase):
    def test_empty_and_all_zero_are_one(self):
        self.assertEqual(jain_index([]), 1.0)
        self.assertEqual(jain_index([0, 0, 0]), 1.0)

    def test_perfectly_equal_is_one(self):
        self.assertAlmostEqual(jain_index([5, 5, 5]), 1.0)

    def test_known_value(self):
        # (1+3)^2 / (2*(1+9)) = 16/20 = 0.8
        self.assertAlmostEqual(jain_index([1, 3]), 0.8)

    def test_single_value_is_one(self):
        self.assertAlmostEqual(jain_index([42]), 1.0)

    def test_more_unequal_is_lower(self):
        self.assertLess(jain_index([100, 1, 1]), jain_index([40, 30, 32]))


class SweepInvariantTests(unittest.TestCase):
    """Deterministic sweep over shapes checking the contract invariants."""

    def test_sweep(self):
        for capacity in (1, 7, 100, 999, 10_000):
            for n in (1, 2, 3, 5, 9):
                for floor_fraction in (0.0, 0.25, 0.5, 1.0):
                    flows = [
                        flow(f"f{i}", owner=f"o{i % 3}", demand=capacity)
                        for i in range(n)
                    ]
                    scores = {f"f{i}": (i % 4) * 0.5 for i in range(n)}
                    alloc = Allocator(
                        capacity, floor_fraction=floor_fraction
                    ).allocate(flows, scores)
                    total_demand = sum(f.demand for f in flows)
                    self.assertEqual(set(alloc), {f.flow_id for f in flows})
                    self.assertLessEqual(
                        sum(alloc.values()), min(capacity, total_demand)
                    )
                    for f in flows:
                        self.assertGreaterEqual(alloc[f.flow_id], 0)
                        self.assertLessEqual(alloc[f.flow_id], f.demand)
                    if floor_fraction * capacity >= n:
                        for f in flows:
                            self.assertGreaterEqual(alloc[f.flow_id], 1)
                    if n > 1:
                        floor_share = floor_fraction * capacity / n
                        cap = max(
                            math.ceil(0.6 * capacity), math.ceil(floor_share)
                        )
                        for f in flows:
                            self.assertLessEqual(alloc[f.flow_id], cap)


if __name__ == "__main__":
    unittest.main()
