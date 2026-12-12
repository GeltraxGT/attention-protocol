# Attention Protocol

Bandwidth allocated by attention: focus signals (visibility, dwell,
interaction) earn priority, background flows yield — but a fairness
floor guarantees nobody starves, per-flow and per-owner caps stop
capture and Sybil splitting, and attention fraud is detected and
discounted by a collapsing trust score.

**Live demo:** https://geltraxgt.github.io/attention-protocol/ —
the attention spotlight, with a fraud toggle.
**Spec:** [SPEC.md](SPEC.md) (RFC-style, explicitly not an IETF document).

![Attention spotlight demo](docs/screenshots/demo.png)
![Spotlight, then fraud trust collapse](docs/screenshots/spotlight.gif)

> Research example with **simulated attention**. Nothing here measures
> a real user, and the privacy section of the spec argues that real
> attention telemetry should be minimised and aggregated, never shipped
> as raw dwell/interaction traces. Not a production scheduler.

## How it works

- **Signals.** Each flow reports per tick (1 tick = 1 simulated second):
  visible, focused, dwell since last signal, interactions since last
  signal.
- **Scoring.** Raw attention is 0 when invisible, else
  `focused 1.0 / visible 0.35 + dwell (capped 30s) up to 0.5
  + interactions (capped 20) up to 0.5`, smoothed with an EMA
  (α = 0.35) so allocation follows focus with a short lag instead of
  thrashing.
- **Fraud.** Implausible signals — interacting while invisible, focused
  while invisible, dwell exceeding elapsed time, superhuman interaction
  rate — multiply the flow's trust by 0.6 per flagged signal (floor
  0.05); clean signals recover +0.02. Effective score is EMA × trust,
  so a faker's share collapses to the floor within a few ticks.
- **Allocation.** A fairness floor (25% of capacity by default) is split
  equally among active flows first: background flows yield the rest of
  the link, never everything. The remainder is shared in proportion to
  score, water-filled under a 60% per-flow cap and an 80% per-owner cap
  (splitting into many flows does not multiply an owner's share).
  Deterministic integer rounding; work-conserving unless caps prevent it.

## Quickstart

```python
from attention import AttentionTracker, Allocator, Flow, Signal

tracker = AttentionTracker()
for tick in range(5):
    tracker.update(Signal("video", tick, visible=True, focused=True,
                          dwell_s=1.0, interactions=2))
    tracker.update(Signal("backup", tick, visible=False, focused=False,
                          dwell_s=0.0, interactions=0))

flows = [Flow("video", "you", 100_000), Flow("backup", "system", 100_000)]
scores = {f.flow_id: tracker.score(f.flow_id) for f in flows}
print(scores)   # {'video': 1.0666..., 'backup': 0.0}
print(Allocator(capacity=100_000).allocate(flows, scores))
# {'video': 60000, 'backup': 40000} — video hits the 60% per-flow cap;
# the excess water-fills to backup rather than idling the link.
```

CLI:

```sh
./bin/attention demo    # 8-tick simulation incl. fraud trust collapse
./bin/attention bench   # full benchmark, writes bench/results.json
python3 -m unittest discover -s tests -v
```

## Benchmark

Deterministic synthetic simulation (seed 20261212, capacity
100,000 bytes/tick), real run against the merged core;
[`bench/results.json`](bench/results.json) is committed from that run.
Metric definitions: SPEC.md §11.

Mixed attention — 6 focused / 6 visible / 12 background flows:

| allocator | focused mean completion | focused p95 | background max | min allocation while active | Jain (bytes @ tick 60) |
|---|---:|---:|---:|---:|---:|
| **attention** | **90.5 ticks** | **100** | 244 | 1,041 B | 0.5503 |
| equal share | 221.5 ticks | 244 | 244 | 4,166 B | 1.0000 |

Focused transfers finish ~2.4× sooner. Background max completion is
unchanged in this scenario (the floor plus late-run spare capacity
covers them), but their per-tick minimum is lower — that is the trade,
stated plainly: unequal on purpose (Jain 0.55 at the snapshot), bounded
below by the floor, never zero.

Fraud — one flow faking maximal signals against honest flows:

| scoring | fraud share of capacity | honest focused mean completion |
|---|---:|---:|
| **trust (this protocol)** | **5.91%** | **47.5 ticks** |
| naive raw scores | 27.35% | 63.75 ticks |

The faker ends at trust 0.05 with flags `dwell_exceeds_elapsed` and
`superhuman_interaction_rate`. Focus shift: when focus moves at tick 30,
the new focus holds the largest share 1 tick later — EMA lag is short
at α = 0.35, at the price of some noise sensitivity.

## Honest limits

- Simulated attention and synthetic workloads throughout; numbers
  measure the mechanism, not real users or networks.
- Dwell is not value: a stuck tab dwells longest. Attention signals can
  be gamed in ways the four fraud rules do not catch (plausible-rate
  bots, real-but-manufactured engagement); trust is a discount, not
  proof.
- Privacy is the hard problem, not the allocator: attention telemetry
  is sensitive, and a real deployment would need on-device aggregation
  and strict minimisation (SPEC.md discusses; nothing here implements
  it).
- Per-interval signal semantics: cumulative-dwell reporters would
  false-positive against `dwell_exceeds_elapsed`.
- Single-link, single-allocator reference in pure Python stdlib; no
  transport, auth, or multi-link coordination.

## Future work

Learned/plausibility-model fraud detection, attention budgets with
user override ("this download matters even in background"), multi-link
allocation, second implementation against SPEC.md.

MIT licensed. Crazy slate 4 — GeltraxGT.
