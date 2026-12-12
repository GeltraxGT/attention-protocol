"""Attention Protocol core: attention scoring, fraud trust, allocation.

Bandwidth is allocated by attention: focus signals earn priority,
background flows yield, and a fairness floor guarantees nobody starves.
Deterministic, standard library only. Research example with simulated
attention -- not a production scheduler.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

__all__ = [
    "Signal",
    "Flow",
    "FraudAssessment",
    "AttentionTracker",
    "Allocator",
    "equal_share",
    "jain_index",
]

_EPS = 1e-9
_TRUST_FLOOR = 0.05
_TRUST_DECAY = 0.6
_TRUST_RECOVERY = 0.02


@dataclass(frozen=True)
class Signal:
    """One attention observation for a flow. One tick models one second."""

    flow_id: str
    tick: int
    visible: bool
    focused: bool
    dwell_s: float
    interactions: int

    def __post_init__(self) -> None:
        if self.tick < 0:
            raise ValueError("tick must be >= 0")
        if self.dwell_s < 0:
            raise ValueError("dwell_s must be >= 0")
        if self.interactions < 0:
            raise ValueError("interactions must be >= 0")


@dataclass(frozen=True)
class Flow:
    """A flow wanting ``demand`` bytes this tick."""

    flow_id: str
    owner: str
    demand: int

    def __post_init__(self) -> None:
        if self.demand < 0:
            raise ValueError("demand must be >= 0")


@dataclass(frozen=True)
class FraudAssessment:
    flow_id: str
    trust: float
    flags: tuple = ()

    def __post_init__(self) -> None:
        if not (_TRUST_FLOOR <= self.trust <= 1.0):
            raise ValueError("trust must be in [0.05, 1.0]")
        # Normalise to a sorted tuple of unique flag names.
        object.__setattr__(self, "flags", tuple(sorted(set(self.flags))))


def _raw_attention(signal: Signal) -> float:
    if not signal.visible:
        return 0.0
    base = 1.0 if signal.focused else 0.35
    dwell = min(signal.dwell_s, 30) / 30 * 0.5
    interactions = min(signal.interactions, 20) / 20 * 0.5
    return base + dwell + interactions


class AttentionTracker:
    """EMA attention scoring with fraud-driven trust decay/recovery."""

    def __init__(self, alpha: float = 0.35) -> None:
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = alpha
        self._ema: Dict[str, float] = {}
        self._trust: Dict[str, float] = {}
        self._flags: Dict[str, set] = {}
        self._prev: Dict[str, Signal] = {}

    def update(self, signal: Signal) -> float:
        """Fold one signal in; return the effective score ``ema * trust``."""
        flow_id = signal.flow_id
        raw = _raw_attention(signal)
        if flow_id in self._ema:
            self._ema[flow_id] = (
                self.alpha * raw + (1.0 - self.alpha) * self._ema[flow_id]
            )
        else:
            self._ema[flow_id] = raw

        flags = self._fraud_flags(signal)
        trust = self._trust.get(flow_id, 1.0)
        if flags:
            trust = max(_TRUST_FLOOR, trust * _TRUST_DECAY)
            self._flags.setdefault(flow_id, set()).update(flags)
        else:
            trust = min(1.0, trust + _TRUST_RECOVERY)
        self._trust[flow_id] = trust
        self._prev[flow_id] = signal
        return self._ema[flow_id] * trust

    def _fraud_flags(self, signal: Signal) -> List[str]:
        flags: List[str] = []
        prev = self._prev.get(signal.flow_id)
        elapsed = (signal.tick - prev.tick) if prev is not None else 1
        if signal.interactions > 0 and not signal.visible:
            flags.append("invisible_interaction")
        if signal.focused and not signal.visible:
            flags.append("focused_invisible")
        if prev is not None and signal.dwell_s > elapsed + 1.0:
            flags.append("dwell_exceeds_elapsed")
        if signal.interactions > 30 * max(1, elapsed):
            flags.append("superhuman_interaction_rate")
        return flags

    def score(self, flow_id: str) -> float:
        """Effective score (EMA x trust); 0.0 if unknown."""
        if flow_id not in self._ema:
            return 0.0
        return self._ema[flow_id] * self._trust.get(flow_id, 1.0)

    def trust(self, flow_id: str) -> float:
        return self._trust.get(flow_id, 1.0)

    def assessment(self, flow_id: str) -> FraudAssessment:
        return FraudAssessment(
            flow_id=flow_id,
            trust=self.trust(flow_id),
            flags=tuple(sorted(self._flags.get(flow_id, ()))),
        )


def jain_index(values: Sequence[float]) -> float:
    """Jain fairness index; 1.0 for empty or all-zero input."""
    vals = list(values)
    if not vals:
        return 1.0
    total = sum(vals)
    squares = sum(v * v for v in vals)
    if squares == 0:
        return 1.0
    return (total * total) / (len(vals) * squares)


def _integer_round(
    continuous: Mapping[str, float],
    flows: Sequence[Flow],
    flow_caps: Mapping[str, float],
    owner_caps: Mapping[str, float],
) -> Dict[str, int]:
    """Round continuous allocations to ints, deterministically.

    Largest fractional part first, ties broken by flow_id. Never exceeds
    demand, a per-flow cap, or a per-owner cap; if those caps block every
    remaining candidate the leftover bytes stay unallocated (the caps are
    what prevent full utilisation).
    """
    result: Dict[str, int] = {}
    owner_totals: Dict[str, int] = {}
    for flow in flows:
        base = int(math.floor(continuous.get(flow.flow_id, 0.0) + _EPS))
        base = max(0, min(base, flow.demand))
        result[flow.flow_id] = base
        owner_totals[flow.owner] = owner_totals.get(flow.owner, 0) + base

    total_continuous = sum(continuous.get(f.flow_id, 0.0) for f in flows)
    target = int(math.ceil(total_continuous - _EPS))
    units = target - sum(result.values())
    if units <= 0:
        return result

    order = sorted(
        flows,
        key=lambda f: (
            -(continuous.get(f.flow_id, 0.0) - math.floor(continuous.get(f.flow_id, 0.0) + _EPS)),
            f.flow_id,
        ),
    )
    while units > 0:
        progressed = False
        for flow in order:
            if units <= 0:
                break
            fid = flow.flow_id
            if result[fid] + 1 > flow.demand:
                continue
            if result[fid] + 1 > flow_caps.get(fid, math.inf):
                continue
            if owner_totals.get(flow.owner, 0) + 1 > owner_caps.get(flow.owner, math.inf):
                continue
            result[fid] += 1
            owner_totals[flow.owner] = owner_totals.get(flow.owner, 0) + 1
            units -= 1
            progressed = True
        if not progressed:
            break
    return result


class Allocator:
    """Floor-first, attention-proportional bandwidth allocator.

    ``floor_fraction * capacity`` is split equally among active flows
    (capped by demand; unused floor returns to the pool), the remainder
    is split proportionally to attention score, and per-flow / per-owner
    caps (with water-filling redistribution) stop one flow -- or one
    owner splitting into many flows -- from taking the whole link.
    """

    def __init__(
        self,
        capacity: int,
        floor_fraction: float = 0.25,
        max_share: float = 0.6,
        max_owner_share: float = 0.8,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        if not (0.0 <= floor_fraction <= 1.0):
            raise ValueError("floor_fraction must be in [0, 1]")
        if not (0.0 < max_share <= 1.0):
            raise ValueError("max_share must be in (0, 1]")
        if not (0.0 < max_owner_share <= 1.0):
            raise ValueError("max_owner_share must be in (0, 1]")
        self.capacity = capacity
        self.floor_fraction = floor_fraction
        self.max_share = max_share
        self.max_owner_share = max_owner_share

    def allocate(
        self, flows: Iterable[Flow], scores: Mapping[str, float]
    ) -> Dict[str, int]:
        flow_list = list(flows)
        active = [f for f in flow_list if f.demand > 0]
        continuous: Dict[str, float] = {f.flow_id: 0.0 for f in flow_list}
        if not active:
            return {f.flow_id: 0 for f in flow_list}

        capacity = float(self.capacity)
        n = len(active)
        owners = {f.owner for f in active}

        # --- floor first: equal split of the floor pool, capped by demand.
        floor_share = self.floor_fraction * capacity / n
        floor_alloc: Dict[str, float] = {}
        for flow in active:
            floor_alloc[flow.flow_id] = min(float(flow.demand), floor_share)
            continuous[flow.flow_id] = floor_alloc[flow.flow_id]

        # --- caps (never below the floor share). A lone flow / lone owner
        # may use the whole link, so its cap does not apply.
        flow_caps: Dict[str, float] = {}
        for flow in active:
            if n > 1:
                cap = math.ceil(self.max_share * capacity)
                flow_caps[flow.flow_id] = max(cap, math.ceil(floor_share - _EPS))
            else:
                flow_caps[flow.flow_id] = math.inf

        owner_caps: Dict[str, float] = {}
        if len(owners) > 1:
            owner_floor: Dict[str, float] = {}
            for flow in active:
                owner_floor[flow.owner] = (
                    owner_floor.get(flow.owner, 0.0) + floor_alloc[flow.flow_id]
                )
            for owner in owners:
                cap = math.ceil(self.max_owner_share * capacity)
                owner_caps[owner] = max(cap, math.ceil(owner_floor[owner] - _EPS))

        # --- remainder proportional to score, water-filling under caps.
        weights: Dict[str, float] = {
            f.flow_id: max(float(scores.get(f.flow_id, 0.0)), 0.0) for f in active
        }
        if all(w == 0.0 for w in weights.values()):
            weights = {f.flow_id: 1.0 for f in active}

        remaining = capacity - sum(continuous[f.flow_id] for f in active)
        remaining = min(
            remaining,
            sum(f.demand - continuous[f.flow_id] for f in active),
        )
        self._water_fill(active, continuous, weights, remaining, flow_caps, owner_caps)

        return _integer_round(continuous, flow_list, flow_caps, owner_caps)

    @staticmethod
    def _water_fill(
        active: List[Flow],
        continuous: Dict[str, float],
        weights: Mapping[str, float],
        remaining: float,
        flow_caps: Mapping[str, float],
        owner_caps: Mapping[str, float],
    ) -> None:
        """Distribute ``remaining`` proportionally, respecting caps.

        Each round proposes a proportional split among unfrozen flows and
        scales it down to the first constraint that binds (a flow's
        demand/cap headroom or an owner's cap headroom); constrained
        flows freeze and the rest redistributes. If the unfrozen flows
        all have zero weight (e.g. capped focused flows left only
        background flows), the excess splits equally so the link stays
        work-conserving.
        """
        by_id = {f.flow_id: f for f in active}
        unfrozen = {f.flow_id for f in active}

        def owner_total(owner: str) -> float:
            return sum(
                continuous[f.flow_id] for f in active if f.owner == owner
            )

        while remaining > _EPS and unfrozen:
            # Freeze anything already at a constraint.
            frozen_now = set()
            for fid in unfrozen:
                flow = by_id[fid]
                headroom = min(flow.demand, flow_caps.get(fid, math.inf)) - continuous[fid]
                if headroom <= _EPS:
                    frozen_now.add(fid)
                    continue
                cap = owner_caps.get(flow.owner, math.inf)
                if cap - owner_total(flow.owner) <= _EPS:
                    frozen_now.add(fid)
            unfrozen -= frozen_now
            if not unfrozen:
                break

            total_weight = sum(weights[fid] for fid in unfrozen)
            if total_weight <= 0:
                eff_weights = {fid: 1.0 for fid in unfrozen}
                total_weight = float(len(unfrozen))
            else:
                eff_weights = {fid: weights[fid] for fid in unfrozen}
            proposed = {
                fid: remaining * eff_weights[fid] / total_weight for fid in unfrozen
            }

            # Largest fraction of the proposal that fits every constraint.
            scale = 1.0
            for fid in unfrozen:
                if proposed[fid] <= _EPS:
                    continue
                flow = by_id[fid]
                headroom = min(flow.demand, flow_caps.get(fid, math.inf)) - continuous[fid]
                scale = min(scale, headroom / proposed[fid])
            owner_proposed: Dict[str, float] = {}
            for fid in unfrozen:
                owner = by_id[fid].owner
                owner_proposed[owner] = owner_proposed.get(owner, 0.0) + proposed[fid]
            for owner, amount in owner_proposed.items():
                if amount <= _EPS:
                    continue
                cap = owner_caps.get(owner, math.inf)
                if math.isinf(cap):
                    continue
                scale = min(scale, (cap - owner_total(owner)) / amount)
            scale = max(0.0, min(1.0, scale))

            granted = 0.0
            for fid in unfrozen:
                add = proposed[fid] * scale
                continuous[fid] += add
                granted += add
            remaining -= granted
            if scale >= 1.0 - _EPS:
                break
            if granted <= _EPS:
                # No progress possible; the freeze pass above should have
                # caught this, but never spin.
                break


def equal_share(capacity: int, flows: Iterable[Flow]) -> Dict[str, int]:
    """Baseline: capacity split equally among active flows.

    Capped by demand, work-conserving (unused share redistributes),
    deterministic integer rounding with ties broken by flow_id.
    """
    if capacity < 0:
        raise ValueError("capacity must be >= 0")
    flow_list = list(flows)
    active = [f for f in flow_list if f.demand > 0]
    continuous: Dict[str, float] = {f.flow_id: 0.0 for f in flow_list}
    if not active or capacity == 0:
        return {f.flow_id: 0 for f in flow_list}

    # Water-fill an equal level: sum(min(demand, level)) = target.
    target = min(float(capacity), float(sum(f.demand for f in active)))
    demands = sorted(float(f.demand) for f in active)
    level = target / len(active)
    remaining = target
    count = len(active)
    for demand in demands:
        share = remaining / count
        if demand <= share:
            remaining -= demand
            count -= 1
            level = remaining / count if count else demand
        else:
            level = share
            break
    for flow in active:
        continuous[flow.flow_id] = min(float(flow.demand), level)

    return _integer_round(continuous, flow_list, {}, {})
