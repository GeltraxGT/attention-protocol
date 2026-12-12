# Attention Protocol

## Status of this document

This document is written in the style of an RFC for readability. It is
**not** an IETF document, is not on any standards track, has not been
reviewed by any standards body, and must not be cited as one. It
specifies a small research example with **simulated** attention: a
single-link bandwidth allocator that gives more capacity to flows a
user appears to be looking at, less to background flows, and never
zero to anyone while the fairness floor can cover them.

The key words "MUST", "MUST NOT", "SHOULD", and "MAY" in this document
describe conformance to this example implementation only.

Nothing here is a claim that attention should be measured in real
browsers or operating systems. Section 9 explains why doing so would
be sensitive, and Section 10 lists what this design does not solve.

## Abstract

Flows compete for a fixed capacity per tick (one tick models one
second). Each flow may report an attention signal: whether it is
visible, whether it is focused, how long it was dwelled on, and how
many interactions it received since the previous signal. Signals are
turned into a smoothed score, discounted by a trust value that falls
when signals are physically implausible. The allocator first splits a
fairness floor equally among active flows, then distributes the
remainder in proportion to score, subject to per-flow and per-owner
caps. Background flows therefore yield most of the link but keep a
guaranteed minimum. An equal-share allocator is defined as the
baseline for comparison.

## 1. Terminology

- **Flow**: one transfer competing for capacity in a tick, identified
  by a `flow_id`, belonging to an `owner`, with a `demand` in bytes
  for that tick.
- **Active flow**: a flow with `demand > 0` in the current tick.
- **Owner**: the principal a flow belongs to (for example an
  application or account). Owner identity is assumed to be
  established outside this protocol; see Section 8.
- **Signal**: one attention report for one flow at one tick.
- **Score**: the effective attention score used for allocation.
- **Trust**: a per-flow multiplier in [0.05, 1.0] reduced by
  implausible signals.
- **Tick**: one allocation interval, modelling one second.

## 2. Model and assumptions

1. There is one bottleneck link with a known `capacity` in bytes per
   tick. There is no queueing, round-trip time, congestion control,
   or packet-level behaviour in the model; allocation is recomputed
   from scratch each tick.
2. Demand for the tick is known to the allocator. A flow that wants
   nothing this tick (`demand = 0`) is inactive and receives 0.
3. At most one signal per flow per tick is expected. A flow with no
   signal yet has score 0. A flow that stops signalling keeps its
   last score in this implementation; deployments that cared would
   need score expiry, which is out of scope here (Section 10).
4. Signals are self-reported and therefore adversarial. Sections 7
   and 8 bound, but do not eliminate, the gain from lying.
5. Attention is simulated in the benchmark and demo. No real user
   telemetry is collected by this project.

## 3. Attention signal format

A signal is the tuple:

| Field          | Type  | Range / meaning                                             |
| -------------- | ----- | ----------------------------------------------------------- |
| `flow_id`      | str   | Flow the signal describes.                                  |
| `tick`         | int   | Tick index, `>= 0`, non-decreasing per flow in honest use.  |
| `visible`      | bool  | The flow's surface was visible during the interval.         |
| `focused`      | bool  | The flow's surface held input focus during the interval.    |
| `dwell_s`      | float | Seconds of visible dwell **since the previous signal**, `>= 0`. |
| `interactions` | int   | Interactions received **since the previous signal**, `>= 0`. |

The "since the previous signal" semantics of `dwell_s` and
`interactions` are load-bearing. The fraud rules in Section 7 compare
both fields against the elapsed ticks since the previous signal, so a
reporter that sends cumulative dwell since page load will eventually
be flagged even though it is honest. Reporters MUST send per-interval
values. With one signal per tick, honest `dwell_s` is at most about
one second; the scoring formula's 30-second dwell cap only matters
for reporters that signal less often.

Invalid values (`tick < 0`, `dwell_s < 0`, `interactions < 0`) are
rejected with `ValueError` rather than clamped, so that broken
reporters fail loudly instead of silently earning score.

A flow is described to the allocator per tick as
`(flow_id, owner, demand)` with `demand >= 0` bytes wanted this tick.

## 4. Scoring

### 4.1 Raw attention

For one signal, raw attention is:

```
raw = 0                                                        if not visible
raw = (1.0 if focused else 0.35)
      + min(dwell_s, 30) / 30 * 0.5
      + min(interactions, 20) / 20 * 0.5                       otherwise
```

The range is 0..2. Visibility gates everything: an invisible flow
earns no raw attention no matter what else it claims. Focus is the
largest single term; dwell and interactions each contribute at most
0.5 and saturate, so reporting absurd dwell or interaction counts
cannot buy unbounded score even before fraud checks apply.

### 4.2 Smoothing

Raw attention is smoothed per flow with an exponential moving average
(EMA), `alpha = 0.35` by default:

```
ema = raw                                for the first signal
ema = alpha * raw + (1 - alpha) * ema    afterwards
```

Smoothing stops a single tick of focus from seizing the link and a
single tick of inattention from losing it. The cost is lag: after a
genuine focus change, the new focus needs a few ticks to overtake the
old one. The benchmark measures this lag rather than hiding it
(Section 11).

### 4.3 Effective score

```
score = ema * trust
```

with `trust` from Section 7. Unknown flows have score 0.0 and trust
1.0. Scores are unitless weights; only their ratios matter to the
allocator, and negative scores are treated as 0 by the allocator.

## 5. Allocation algorithm

The allocator is configured with:

| Parameter        | Default | Meaning                                             |
| ---------------- | ------- | --------------------------------------------------- |
| `capacity`       | —       | Bytes available per tick, `> 0`.                    |
| `floor_fraction` | 0.25    | Fraction of capacity split equally as a floor.      |
| `max_share`      | 0.6     | Per-flow cap as a fraction of capacity.             |
| `max_owner_share`| 0.8     | Per-owner cap as a fraction of capacity.            |

`floor_fraction` MUST be in [0, 1]; both caps MUST be in (0, 1].

Given the flows for a tick and a score per flow, allocation proceeds
conceptually as:

1. **Floor first.** `floor_fraction * capacity` bytes (the floor
   pool) are split equally among active flows, each capped by its
   demand. Floor bytes a flow cannot use (demand below its floor
   share) return to the pool for step 2.
2. **Remainder by score.** The remaining capacity is distributed in
   proportion to `max(score, 0)`. If every active score is 0, the
   remainder is split equally — with no attention information, the
   allocator degrades to equal share rather than picking a winner.
3. **Caps with water-filling.** No flow receives more than
   `ceil(max_share * capacity)` and no owner more than
   `ceil(max_owner_share * capacity)` in total, except that:
   - the per-flow cap applies only when more than one flow is active,
     and the per-owner cap only when more than one owner is active,
     so a lone flow or owner may use the whole link; and
   - caps never reduce a flow below its floor share from step 1.
   Bytes freed by capping are redistributed to uncapped flows,
   repeating until no redistribution is possible (water-filling).
4. **Integer rounding.** Allocations are whole bytes. Rounding is
   deterministic, with ties broken by `flow_id`, so the same inputs
   always produce the same outputs on every platform.

Invariants an implementation MUST preserve:

- Every input flow id appears in the result; inactive flows get 0.
- The sum of allocations is at most `min(capacity, total demand)`,
  and equals that bound unless the caps in step 3 make it
  impossible (work conservation).
- No flow receives more than its demand.

The baseline allocator, `equal_share(capacity, flows)`, splits
capacity equally among active flows capped by demand, work-conserving
and deterministic. It exists so the benchmark compares attention
allocation against the obvious alternative, not against a straw man.

Fairness of a set of byte totals is reported with Jain's fairness
index, in [0, 1] for non-negative inputs, defined as 1.0 for empty or
all-zero input. Attention allocation deliberately trades Jain
fairness for focused-flow latency; the benchmark reports both so the
trade is visible.

## 6. Starvation bound

Claim: if `floor_fraction > 0` and the floor pool
`floor_fraction * capacity` is at least the number of active flows,
then every active flow with `demand >= 1` receives at least 1 byte in
that tick, regardless of its score or trust.

Argument: step 1 of Section 5 splits the floor pool equally among
active flows before scores are consulted, and step 3 forbids caps
from reducing any flow below its floor share. With a pool at least
the active count, an equal split gives each active flow a share of at
least 1 byte (capped only by its own demand, which is at least 1).
Later steps only add bytes. Therefore no score, however low, and no
trust value, however collapsed, can reduce an active flow to zero in
that regime. ∎

Consequences and limits of the bound:

- A background flow with a finite transfer completes eventually: at
  the weakest, 1 byte per tick bounds completion by its size in
  ticks, and in practice it receives roughly
  `floor_fraction * capacity / active_flows` bytes per tick while
  others are active, more once they finish.
- The bound needs the pool to cover the active count. If capacity is
  tiny relative to the flow count (for example capacity 10,
  `floor_fraction` 0.25, 100 active flows), some flows necessarily
  receive 0 in a given tick, and deterministic tie-breaking by
  `flow_id` could favour the same flows every tick. Rotating the
  floor in that regime is a plausible extension; it is **not**
  implemented here, and the bound above does not cover that regime.
- With `floor_fraction = 0` there is no floor and no bound; that
  configuration is permitted for experimentation and voids the
  guarantee.
- The bound is about bytes, not usefulness. One byte per tick is
  progress in the model and would be useless for most real
  transfers; the floor fraction is the real policy knob.

## 7. Fraud detection and trust

### 7.1 Rules

Each signal is checked against the same flow's previous signal. Let
`elapsed` be ticks since the previous signal (1 if there is none).
The rules are:

| Flag                          | Condition                                            |
| ----------------------------- | ---------------------------------------------------- |
| `invisible_interaction`       | `interactions > 0` while not visible.                |
| `focused_invisible`           | `focused` while not visible.                         |
| `dwell_exceeds_elapsed`       | Previous signal exists and `dwell_s > elapsed + 1.0`. |
| `superhuman_interaction_rate` | `interactions > 30 * max(1, elapsed)`.               |

These encode physical plausibility, not intent: you cannot interact
with or focus what is not visible, you cannot dwell longer than the
time that passed (plus one second of slack for clock granularity),
and sustained interaction above 30 per second is not a human.

### 7.2 Trust update

- A signal triggering at least one rule multiplies the flow's trust
  by 0.6, with a floor of 0.05. Multiple rules in one signal still
  multiply once; the punishment is per implausible report, not per
  rule.
- A clean signal recovers trust by +0.02, capped at 1.0. Recovery is
  deliberately much slower than collapse: a flow faking maximal
  signals reaches near-minimum trust within a few ticks and needs
  dozens of clean ticks to earn it back.
- Flags accumulate per flow (unique, sorted) in its fraud assessment
  `(flow_id, trust, flags)`, so an operator can see *why* trust fell.
  Trust never reaches 0, and the floor of Section 6 applies
  regardless, so even a flagged flow is slowed, not starved.

### 7.3 Limits of the fraud rules

- **Plausible lying is undetectable.** A flow that claims to be
  visible and focused, reports `dwell_s = 1` per tick and a handful
  of interactions, is indistinguishable from an honest focused flow
  by these rules. The rules catch greedy or lazy faking (maximal
  claims, invisible interactions), not careful faking. Any real
  deployment would need the signals to come from a trusted observer
  (the browser or OS), not from the flow itself — at which point the
  privacy problem of Section 9 becomes the binding constraint.
- **False positives exist.** Cumulative-dwell reporters (Section 3),
  bursty legitimate automation, accessibility tools that generate
  synthetic input, and shared or remote displays can all trip rules
  without fraudulent intent. A flag is evidence of implausibility,
  not proof of cheating, and MUST NOT be presented as the latter.
- **Recovery can be farmed.** Alternating clean and faking signals
  trades a slower trust decline for continued inflated score. The
  asymmetry (×0.6 down, +0.02 up) makes sustained farming unprofitable
  in steady state, but short bursts still gain something.
- **Ticks are trusted.** A reporter that lies about tick indices can
  inflate `elapsed` and legitimise large dwell and interaction
  counts. The allocator's own clock, not the reporter's, should
  stamp signals in any real system; this example takes ticks as
  given.
- **Collusion is out of scope.** Several flows coordinating signals,
  or an owner rotating flow identities to reset trust, are bounded
  only by the owner cap of Section 8, and only if owner identity is
  real.

## 8. Sybil resistance and owner caps

Without caps, splitting one transfer into many flows would multiply
its share under both the floor (equal per flow) and the score
remainder (each clone reporting full attention). The mitigations are
the caps of Section 5:

- `max_share` (default 0.6) stops any single flow taking the whole
  link while others are active, however high its score.
- `max_owner_share` (default 0.8) stops an owner taking more than
  that fraction in total across all its flows, however many it
  spawns, while another owner is active. This is the Sybil
  mitigation: clones divide the owner's capped share; they do not
  multiply it.
- The floor is the remaining Sybil surface: each clone claims an
  equal floor share, and caps never reduce a flow below its floor
  share. The aggregate gain is bounded by the floor pool itself —
  all clones together cannot extract more than
  `floor_fraction * capacity` through the floor, and claiming most
  of the pool requires outnumbering honest flows, which dilutes each
  clone's share. With the default floor fraction, floor farming is
  bounded by 25% of capacity in the worst case.

All of this depends on `owner` meaning something. If an attacker can
mint unlimited owner identities, the owner cap is decorative. Owner
authentication, rate-limiting identity creation, and deciding what an
"owner" is (application? account? device? person?) are deployment
problems this protocol assumes away and does not solve.

## 9. Privacy considerations

Attention telemetry is sensitive. Visibility, dwell, and interaction
traces reveal what a person reads, watches, ignores, and returns to;
when they work, sleep, and take breaks; and, in aggregate, health,
political, religious, and financial interests. A system that
allocates bandwidth by attention creates an incentive to collect
exactly this data, at fine granularity, continuously. That incentive
is the main reason this project is a simulation.

Any real system in this space SHOULD, at minimum:

- **Minimise.** Compute scores on the device, from the coarsest
  signals that work (for example focused/not-focused per interval),
  and never collect content-level detail such as what was dwelled on.
- **Aggregate before sharing.** If anything leaves the device, it
  should be a coarse, short-lived score bucket needed for the
  allocation decision, not a trace. Raw dwell and interaction traces
  MUST NOT be shipped, logged, or retained for debugging convenience.
- **Limit purpose and retention.** Signals exist to schedule one
  link for a few seconds. They MUST NOT be repurposed for analytics,
  advertising, engagement optimisation, or user profiling, and should
  be discarded as soon as the allocation is made.
- **Consent and control.** People should know attention is being
  measured, be able to turn it off, and lose nothing but the
  prioritisation when they do. The floor of Section 6 is also a
  privacy property: opting out of measurement must not mean
  starvation.
- **Beware inference.** Even aggregate scores leak routines over
  time, and per-flow scores can fingerprint applications and habits.
  Coarsening, noise, and short retention mitigate; they do not
  eliminate.
- **Attention is not consent or value.** Dwell can mean confusion,
  distress, or a forgotten tab. Treating measured attention as
  revealed preference, and optimising for more of it, is a policy
  choice with well-known failure modes, not a neutral engineering
  default.

This implementation collects nothing: signals are generated by the
benchmark and demo, in process, and discarded.

## 10. Honest limits

- **Simulated attention.** Every number the benchmark produces comes
  from synthetic flows and scripted signals with a fixed seed. They
  show the mechanism behaves as designed; they say nothing about
  real users, real browsers, or real networks.
- **Dwell is not value.** A focused flow may be a video the user is
  half-watching; a background flow may be a security update, a
  backup, or an accessibility tool. Prioritising the visible is a
  heuristic that is sometimes exactly wrong, which is why the floor
  and caps matter more than the score.
- **Gaming (Goodhart).** Once attention earns bandwidth, applications
  will manufacture attention: autoplaying visible surfaces, focus
  theft, interaction bait. Section 7 catches implausible signals,
  not manufactured-but-real attention, and an arms race here would
  degrade the signal for everyone.
- **EMA lag.** Smoothing means allocation follows genuine focus
  changes a few ticks late (measured in Section 11) and also means a
  flow keeps priority briefly after the user looks away.
- **Fairness is traded away on purpose.** Jain's index of bytes
  received falls under attention allocation; that is the cost side
  of the latency gain, and whether the trade is worth it depends on
  the workload, not on this document.
- **One link, known demand, no transport.** Real scheduling contends
  with congestion control, RTT unfairness, queueing, multiple
  bottlenecks, and unknown future demand. None of that is modelled.
- **No score expiry, no identity, no clock security.** Stale scores
  persist, owner identity is assumed, and reporter-supplied ticks
  are trusted (Sections 2, 7, 8).
- **Small-sample metrics.** The benchmark's p95 over a handful of
  focused flows is a coarse summary, not a tail-latency estimate.

## 11. Benchmark methodology

`bench/benchmark.py` runs deterministic, seeded, synthetic scenarios
and writes `bench/results.json`. If the core `attention` package is
absent it exits with status 2 and writes nothing; results are never
fabricated. All scenarios use capacity 100,000 bytes per tick, one
signal per active flow per tick, demand equal to remaining bytes, and
identical flow sizes and signals across the modes being compared.
Completion time for a flow is the number of ticks elapsed until its
bytes are fully allocated.

1. **Mixed attention.** Focused, visible-unfocused, and background
   flows with seeded transfer sizes run to completion under
   attention allocation and under `equal_share`. Reported: focused
   mean and p95 completion ticks (perceived latency), background
   maximum completion ticks, the minimum per-tick allocation to an
   active flow whose remaining demand was at least the full capacity
   (so demand-capped final ticks do not masquerade as starvation),
   and Jain's index of total bytes received at a fixed snapshot tick
   early in the run. The snapshot matters: at completion, total bytes
   equal transfer sizes under both allocators and Jain's index would
   be identical and meaningless.
2. **Fraud.** One flow claims maximal attention every tick (visible,
   focused, dwell and interaction counts far beyond the elapsed
   interval, tripping the Section 7 rules) alongside honest focused
   and background flows. The run stops when the honest focused flows
   complete, so the fraud flow cannot inflate its share by inheriting
   an empty link afterwards. Reported for trust-enabled scoring and
   for naive raw scores (Section 4.1 with no EMA and no trust): the
   fraud flow's share of all bytes allocated in the window, and the
   honest focused completion ticks.
3. **Focus shift.** The focused flow changes mid-run. Reported: how
   many ticks after the shift the new focus first receives the
   strictly largest allocation — the EMA lag of Section 10, measured.

`bin/attention demo` prints a small tick-by-tick simulation including
a faking flow whose trust collapses; `bin/attention bench` runs the
benchmark. Exit status is 0 on success, 2 if the core package is
missing or incompatible, and 1 for usage errors.

## 12. Security considerations

The threat model is a flow or owner lying about attention to gain
bandwidth. Sections 7 and 8 bound the gain from implausible signals
and from identity splitting; Section 7.3 is explicit that plausible
lying and manufactured attention are not solved. The allocator itself
must treat scores as untrusted weights (negative or absurd scores
must not break the invariants of Section 5), and signal validation
must reject malformed values rather than clamp them into score.
Attention data, if it existed, would itself be an asset worth
stealing; Section 9 applies.

## 13. IANA considerations

None. This document requests no assignments and defines no registries,
code points, or media types.
