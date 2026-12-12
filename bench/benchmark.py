#!/usr/bin/env python3
"""Deterministic synthetic benchmark for the Attention Protocol.

Compares attention allocation against the ``equal_share`` baseline in
three seeded scenarios (mixed attention, fraud, focus shift).  All
attention here is simulated; nothing is measured from real users.
See SPEC.md section 11 for the methodology and metric definitions.

Scenario generation is pure data and importable without the core
``attention`` package.  Running the benchmark requires the core: if it
cannot be imported, this module exits with status 2 and writes
nothing.  Results are never fabricated.

Usage:
    python3 bench/benchmark.py     # or: python3 -m bench.benchmark
    bin/attention bench
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

# Allow running as a plain script from any working directory: the core
# package lives at the repository root, one level above bench/.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from attention import (
        Allocator,
        AttentionTracker,
        Flow,
        Signal,
        equal_share,
        jain_index,
    )

    CORE_AVAILABLE = True
    CORE_IMPORT_ERROR = None
except Exception as exc:  # missing or incompatible core: drift, exit 2
    CORE_AVAILABLE = False
    CORE_IMPORT_ERROR = exc

SEED = 20261212
CAPACITY = 100_000  # bytes per tick; one tick models one second
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


# ---------------------------------------------------------------------------
# Pure scenario generation (no core package required)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FlowSpec:
    flow_id: str
    owner: str
    kind: str  # focused / visible / background / fraud / honest_focused ...
    size_bytes: int


@dataclass(frozen=True)
class SignalSpec:
    visible: bool
    focused: bool
    dwell_s: float
    interactions: int


@dataclass(frozen=True)
class Scenario:
    name: str
    capacity: int
    flows: tuple  # tuple[FlowSpec, ...]
    # signals[tick][flow_index]; one signal per flow per tick, whether or
    # not the flow is still active (the simulator only sends signals for
    # flows with remaining demand).
    signals: tuple  # tuple[tuple[SignalSpec, ...], ...]
    max_ticks: int
    snapshot_tick: int = 0
    shift_tick: int = -1


def raw_attention(visible, focused, dwell_s, interactions):
    """Raw attention per SPEC.md section 4.1, without EMA or trust.

    This is the naive score a system with no fraud handling would use.
    """
    if not visible:
        return 0.0
    return (
        (1.0 if focused else 0.35)
        + min(dwell_s, 30) / 30 * 0.5
        + min(interactions, 20) / 20 * 0.5
    )


def percentile(values, q):
    """Nearest-rank percentile; q in [0, 100]. Pure helper for metrics."""
    if not values:
        raise ValueError("percentile of empty sequence")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def _honest_signal(kind, rng):
    """One honest per-interval signal for a flow kind.

    dwell_s is dwell since the previous signal (SPEC.md section 3), so
    one second per tick; interactions stay well under the fraud rules.
    """
    if kind in ("focused", "honest_focused"):
        return SignalSpec(True, True, 1.0, rng.randint(2, 5))
    if kind == "visible":
        return SignalSpec(True, False, 1.0, rng.randint(0, 2))
    if kind in ("background", "honest_background"):
        return SignalSpec(False, False, 0.0, 0)
    raise ValueError("unknown honest kind: %r" % (kind,))


def _fraud_signal():
    """Maximal faked signal: claims visible+focused with dwell and
    interaction counts far beyond one elapsed tick, tripping the
    dwell_exceeds_elapsed and superhuman_interaction_rate rules."""
    return SignalSpec(True, True, 30.0, 50)


def _build_signals(flows, max_ticks, rng, signal_for):
    return tuple(
        tuple(signal_for(flow, tick, rng) for flow in flows)
        for tick in range(max_ticks)
    )


def mixed_scenario(seed=SEED):
    """Focused / visible-unfocused / background flows, seeded sizes."""
    rng = random.Random(seed)
    flows = []
    for kind, count in (("focused", 6), ("visible", 6), ("background", 12)):
        for i in range(count):
            flows.append(
                FlowSpec(
                    flow_id="%s-%d" % (kind, i),
                    owner="owner-%s-%d" % (kind, i),
                    kind=kind,
                    size_bytes=rng.randint(800_000, 1_200_000),
                )
            )
    max_ticks = 600
    signals = _build_signals(
        flows, max_ticks, rng, lambda flow, tick, r: _honest_signal(flow.kind, r)
    )
    return Scenario(
        name="mixed_attention",
        capacity=CAPACITY,
        flows=tuple(flows),
        signals=signals,
        max_ticks=max_ticks,
        snapshot_tick=60,
    )


def fraud_scenario(seed=SEED):
    """One flow faking maximal signals vs honest focused/background."""
    rng = random.Random(seed + 1)
    flows = [
        FlowSpec("fraud-0", "owner-fraud", "fraud", 3_000_000),
    ]
    for i in range(4):
        flows.append(
            FlowSpec(
                "honest-focused-%d" % i,
                "owner-honest-focused-%d" % i,
                "honest_focused",
                rng.randint(900_000, 1_100_000),
            )
        )
    for i in range(4):
        flows.append(
            FlowSpec(
                "honest-background-%d" % i,
                "owner-honest-background-%d" % i,
                "honest_background",
                rng.randint(900_000, 1_100_000),
            )
        )
    max_ticks = 600

    def signal_for(flow, tick, r):
        if flow.kind == "fraud":
            return _fraud_signal()
        return _honest_signal(flow.kind, r)

    signals = _build_signals(flows, max_ticks, rng, signal_for)
    return Scenario(
        name="fraud",
        capacity=CAPACITY,
        flows=tuple(flows),
        signals=signals,
        max_ticks=max_ticks,
    )


def focus_shift_scenario(seed=SEED):
    """Focus moves from flow-0 to flow-1 at the shift tick.

    Transfers are large enough that nothing completes during the run,
    so allocation movement reflects scoring, not flows finishing.
    """
    rng = random.Random(seed + 2)
    flows = tuple(
        FlowSpec("flow-%d" % i, "owner-%d" % i, "visible", 5_000_000)
        for i in range(6)
    )
    max_ticks = 60
    shift_tick = 30

    def signal_for(flow, tick, r):
        focused_id = "flow-0" if tick < shift_tick else "flow-1"
        if flow.flow_id == focused_id:
            return _honest_signal("focused", r)
        return _honest_signal("visible", r)

    signals = _build_signals(flows, max_ticks, rng, signal_for)
    return Scenario(
        name="focus_shift",
        capacity=CAPACITY,
        flows=flows,
        signals=signals,
        max_ticks=max_ticks,
        shift_tick=shift_tick,
    )


# ---------------------------------------------------------------------------
# Simulation (requires the core package)
# ---------------------------------------------------------------------------


def _require_core():
    if not CORE_AVAILABLE:
        raise RuntimeError(
            "core 'attention' package unavailable: %r" % (CORE_IMPORT_ERROR,)
        )


def simulate(scenario, scoring, stop_flow_ids=None):
    """Run one scenario under one scoring mode.

    scoring: "tracker" (EMA * trust), "raw" (naive raw attention, no
    EMA, no trust), or "equal" (equal_share baseline, signals ignored).
    stop_flow_ids: stop after the tick where all these flows complete;
    default is to run until every flow completes or max_ticks.

    Returns a dict with per-flow completion ticks (elapsed ticks until
    fully allocated, None if incomplete), total bytes, the minimum
    allocation to an active flow with at least `capacity` bytes
    remaining (so demand-capped final ticks do not count as
    starvation), snapshot totals, and per-tick allocations.
    """
    _require_core()
    if scoring not in ("tracker", "raw", "equal"):
        raise ValueError("unknown scoring mode: %r" % (scoring,))

    tracker = AttentionTracker() if scoring == "tracker" else None
    allocator = Allocator(scenario.capacity) if scoring != "equal" else None
    remaining = {f.flow_id: f.size_bytes for f in scenario.flows}
    totals = {f.flow_id: 0 for f in scenario.flows}
    completion = {f.flow_id: None for f in scenario.flows}
    allocations_per_tick = []
    snapshot_totals = None
    min_allocation = None
    ticks_run = 0

    for tick in range(scenario.max_ticks):
        if all(v <= 0 for v in remaining.values()):
            break
        flows = [
            Flow(f.flow_id, f.owner, max(remaining[f.flow_id], 0))
            for f in scenario.flows
        ]
        if scoring == "equal":
            allocation = equal_share(scenario.capacity, flows)
        else:
            scores = {}
            for index, spec in enumerate(scenario.flows):
                if remaining[spec.flow_id] <= 0:
                    scores[spec.flow_id] = 0.0
                    continue
                sig = scenario.signals[tick][index]
                if scoring == "tracker":
                    scores[spec.flow_id] = tracker.update(
                        Signal(
                            spec.flow_id,
                            tick,
                            sig.visible,
                            sig.focused,
                            sig.dwell_s,
                            sig.interactions,
                        )
                    )
                else:  # naive raw scores, no trust
                    scores[spec.flow_id] = raw_attention(
                        sig.visible, sig.focused, sig.dwell_s, sig.interactions
                    )
            allocation = allocator.allocate(flows, scores)

        ticks_run = tick + 1
        allocations_per_tick.append(dict(allocation))
        for spec in scenario.flows:
            got = allocation[spec.flow_id]
            if remaining[spec.flow_id] >= scenario.capacity:
                if min_allocation is None or got < min_allocation:
                    min_allocation = got
            if remaining[spec.flow_id] > 0:
                totals[spec.flow_id] += got
                remaining[spec.flow_id] -= got
                if remaining[spec.flow_id] <= 0 and completion[spec.flow_id] is None:
                    completion[spec.flow_id] = tick + 1  # elapsed ticks
        if tick + 1 == scenario.snapshot_tick:
            snapshot_totals = dict(totals)
        if stop_flow_ids is not None and all(
            completion[fid] is not None for fid in stop_flow_ids
        ):
            break

    if snapshot_totals is None:
        snapshot_totals = dict(totals)
    return {
        "completion_ticks": completion,
        "total_bytes": totals,
        "snapshot_totals": snapshot_totals,
        "min_allocation_active": min_allocation,
        "allocations_per_tick": allocations_per_tick,
        "ticks_run": ticks_run,
        "tracker": tracker,
    }


def _completion_stats(scenario, result, kind):
    values = [
        result["completion_ticks"][f.flow_id]
        for f in scenario.flows
        if f.kind == kind
    ]
    return values


def run_mixed(seed=SEED):
    scenario = mixed_scenario(seed)
    out = {}
    for label, scoring in (("attention", "tracker"), ("equal_share", "equal")):
        result = simulate(scenario, scoring)
        focused = _completion_stats(scenario, result, "focused")
        background = _completion_stats(scenario, result, "background")
        out[label] = {
            "focused_completion_ticks": focused,
            "focused_mean_completion_ticks": round(
                sum(focused) / len(focused), 2
            ),
            "focused_p95_completion_ticks": percentile(focused, 95),
            "background_max_completion_ticks": max(background),
            "min_allocation_active_bytes": result["min_allocation_active"],
            "jain_total_bytes_snapshot": round(
                jain_index(list(result["snapshot_totals"].values())), 4
            ),
            "snapshot_tick": scenario.snapshot_tick,
            "ticks_run": result["ticks_run"],
        }
    return out


def run_fraud(seed=SEED):
    scenario = fraud_scenario(seed)
    honest_ids = [f.flow_id for f in scenario.flows if f.kind == "honest_focused"]
    out = {}
    for label, scoring in (("trust", "tracker"), ("naive_raw", "raw")):
        result = simulate(scenario, scoring, stop_flow_ids=set(honest_ids))
        total_allocated = sum(result["total_bytes"].values())
        honest = _completion_stats(scenario, result, "honest_focused")
        entry = {
            "fraud_share_of_allocated": round(
                result["total_bytes"]["fraud-0"] / total_allocated, 4
            )
            if total_allocated
            else 0.0,
            "honest_focused_completion_ticks": honest,
            "honest_focused_mean_completion_ticks": round(
                sum(honest) / len(honest), 2
            ),
            "ticks_run": result["ticks_run"],
        }
        if scoring == "tracker":
            assessment = result["tracker"].assessment("fraud-0")
            entry["fraud_trust"] = round(assessment.trust, 4)
            entry["fraud_flags"] = list(assessment.flags)
        out[label] = entry
    return out


def run_focus_shift(seed=SEED):
    scenario = focus_shift_scenario(seed)
    result = simulate(scenario, "tracker")
    ticks_until = None
    for tick in range(scenario.shift_tick, len(result["allocations_per_tick"])):
        allocation = result["allocations_per_tick"][tick]
        new_focus = allocation["flow-1"]
        if all(
            new_focus > amount
            for flow_id, amount in allocation.items()
            if flow_id != "flow-1"
        ):
            ticks_until = tick - scenario.shift_tick
            break
    window = {}
    for tick in range(
        max(0, scenario.shift_tick - 2),
        min(len(result["allocations_per_tick"]), scenario.shift_tick + 11),
    ):
        allocation = result["allocations_per_tick"][tick]
        window[str(tick)] = {
            "old_focus_flow-0": allocation["flow-0"],
            "new_focus_flow-1": allocation["flow-1"],
        }
    return {
        "shift_tick": scenario.shift_tick,
        "ticks_until_new_focus_largest": ticks_until,
        "allocations_around_shift": window,
        "ticks_run": result["ticks_run"],
    }


def run_all(seed=SEED):
    """Run every scenario; requires the core package."""
    _require_core()
    return {
        "schema_version": 1,
        "synthetic": True,
        "seed": seed,
        "capacity_bytes_per_tick": CAPACITY,
        "tick_seconds": 1,
        "note": (
            "Deterministic synthetic simulation with simulated attention; "
            "not measured user behaviour or network performance. "
            "Metric definitions: SPEC.md section 11."
        ),
        "scenarios": {
            "mixed_attention": run_mixed(seed),
            "fraud": run_fraud(seed),
            "focus_shift": run_focus_shift(seed),
        },
    }


def print_table(results):
    mixed = results["scenarios"]["mixed_attention"]
    fraud = results["scenarios"]["fraud"]
    shift = results["scenarios"]["focus_shift"]
    print("Attention Protocol benchmark (synthetic, seed %d)" % results["seed"])
    print("capacity %d bytes/tick, 1 tick = 1s simulated" % CAPACITY)
    print()
    print("Mixed attention (focused / visible / background):")
    print(
        "  %-12s %10s %10s %12s %12s %10s"
        % ("allocator", "foc mean", "foc p95", "bg max", "min alloc", "jain@%d" % mixed["attention"]["snapshot_tick"])
    )
    for label in ("attention", "equal_share"):
        m = mixed[label]
        print(
            "  %-12s %10.2f %10d %12d %12d %10.4f"
            % (
                label,
                m["focused_mean_completion_ticks"],
                m["focused_p95_completion_ticks"],
                m["background_max_completion_ticks"],
                m["min_allocation_active_bytes"],
                m["jain_total_bytes_snapshot"],
            )
        )
    print()
    print("Fraud (one flow faking maximal signals):")
    print("  %-12s %12s %14s" % ("scoring", "fraud share", "honest foc mean"))
    for label in ("trust", "naive_raw"):
        f = fraud[label]
        print(
            "  %-12s %12.4f %14.2f"
            % (
                label,
                f["fraud_share_of_allocated"],
                f["honest_focused_mean_completion_ticks"],
            )
        )
    if "fraud_trust" in fraud["trust"]:
        print(
            "  fraud trust after run: %.4f, flags: %s"
            % (fraud["trust"]["fraud_trust"], ", ".join(fraud["trust"]["fraud_flags"]))
        )
    print()
    print(
        "Focus shift at tick %d: new focus largest after %s tick(s)"
        % (shift["shift_tick"], shift["ticks_until_new_focus_largest"])
    )


def main(argv=None):
    if argv:
        print("usage: benchmark.py (no arguments)", file=sys.stderr)
        return 1
    if not CORE_AVAILABLE:
        print(
            "error: core 'attention' package is missing or incompatible "
            "(%r); benchmark not run, nothing written." % (CORE_IMPORT_ERROR,),
            file=sys.stderr,
        )
        return 2
    results = run_all()
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print_table(results)
    print()
    print("wrote %s" % RESULTS_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
