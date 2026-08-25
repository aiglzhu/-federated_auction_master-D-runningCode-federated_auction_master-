# Lossless Experiment Performance Optimization Design

**Status:** approved by the user on 2026-08-25

## Decision summary

Choose **Option 1: bounded, exact reuse scoped to the current request/frame**.
The optimization may use either a bounded exact pair-distance cache or one
shared request-scoped exact cache passed through the planner and checker. Both
forms cache only exact values and have the same invalidation and memory rules.
The planner and `FeasibilityChecker` share immutable planning evidence, base
route projections have an explicit frame/route-version lifetime, safe
necessary-condition checks run before expensive projection, and per-Batch
lookups use maps with O(1) expected access.

This is a computation-only change. It must produce the same seeded actions and
assignments, parcel lifecycle, economic profit (`OP`), and assignment rate
(`AR`) as the uncached implementation. The exact private feasibility kernel and
all batch barriers remain authoritative.

## Goals

- Reduce repeated exact shortest-distance and route-projection work in the
  experiment path without changing the result of any exact decision.
- Make the ownership and lifetime of frame/base evidence explicit, bounded, and
  safe under the configured two-worker experiment.
- Preserve the existing seed assignments, action/assignment ordering,
  lifecycle transitions, settlement ledger, `OP`, `AR`, and batch semantics.
- Establish profile-backed counters and an apples-to-apples benchmark so that
  a speed claim is based on measured work rather than an assumed hotspot
  percentage.
- Keep cache behavior observable: hits, misses, evictions, stale-entry
  invalidations, exact-distance calls, projection calls, and checker fallbacks
  are reportable in the benchmark artifact.

## Non-goals and hard guardrails

- Do not change the random seed derivation or consume randomness in a cache
  path. A cache hit must not change candidate iteration, tie-breaking,
  insertion ordering, action selection, or retry behavior.
- Do not change parcel/vehicle state transitions, Batch barriers, deadlines,
  route-version semantics, settlement timing, `OP`, `AR`, or any privacy
  contract.
- Do not introduce Top-K candidate selection, approximate distances, a region
  approximation, or a candidate limit that removes an exact feasible option.
- Do not add a cross-platform privacy prefilter based on exact location,
  distance, route, capacity, vehicle status, or cost. Public descriptors and
  private exact feasibility retain their existing boundary.
- Do not make the optimization depend on wall-clock time, cache timing,
  thread scheduling, or memory pressure. `max_workers=2` is the experiment
  setting; increasing workers is not part of this design.
- Do not implement incremental/cross-frame route projection in this stage. It
  is a possible follow-up only if the exact reuse design misses the measured
  targets (see the fallback section).
- Do not add a wall-clock assertion to a unit test. Runtime improvement is a
  benchmark/report acceptance criterion, not a flaky CI timing test.

## Current evidence

The following observations motivate the design. They identify repeated work;
they do **not** establish an unprofiled percentage of total runtime.

1. `RoadNetwork` uses a bounded source-tree LRU, with the formal path
   configured at 512 source trees. This avoids recomputing a complete source
   shortest-path tree in some cases, but a repeated exact pair query still
   performs the caller-side lookup and does not provide a bounded exact
   `(source, target)` result cache for all repeated consumers.
2. `InsertionPlanner` computes base-route projection, service distance, and a
   proposed projection while enumerating insertion positions. The same
   planner then calls `FeasibilityChecker`; when evidence is not explicitly
   shared, the checker can recompute service distance and base/proposed
   projection. The repeated checks are exact, but the duplicate computation is
   unnecessary when the route version and frame facts are unchanged.
3. The decision frame already holds per-parcel insertion options and the
   planner already has a base-projection cache keyed by vehicle, route version,
   and current time. These caches demonstrate the useful scope, but their
   lifecycle and invalidation must be explicit: a frame snapshot must not
   survive a route mutation or be treated as an unbounded process-wide cache.
4. Sequential batch refreshes update the affected vehicle's options after a
   local action. Rebuilding or scanning those relationships repeatedly is an
   avoidable lookup cost; stable per-Batch maps can preserve the current order
   while making ID lookup O(1).

## Alternatives considered

### Option 1 — bounded exact request/frame reuse (selected)

Keep all routing and feasibility exact, but share exact evidence within one
logical request and decision frame. Use a bounded pair-distance cache or a
shared request-scoped exact cache, pass the same evidence to planner and
checker, and retain only evidence whose graph, frame/time, vehicle route
version, and parcel identity match. Add safe necessary-condition checks and
Batch maps without changing candidate ordering.

This has the smallest semantic surface: cache hits replace identical exact
work, while the existing canonical truth/commit check remains the final
authority. The bounded scope also gives a clear memory and invalidation
contract.

### Option 2 — persistent or incremental projection across frames (deferred)

Reuse route projections or update them incrementally as a vehicle route changes
across multiple frames. This could remove more projection work, but it has a
larger invalidation surface around moving vehicles, active legs, current time,
route versions, and sequential shadow state. It is not implemented or assumed
in this stage. It may be evaluated only after Option 1 is profiled against the
targets and shown insufficient.

### Option 3 — approximate candidate reduction (rejected)

Use Top-K EVs/insertion positions, approximate distance or region screening,
or an exact-location/capacity/status prefilter for cross-platform candidates.
These approaches could reduce work by changing which candidates reach exact
feasibility, but they change assignment semantics or the privacy boundary.
They are explicitly out of scope for a lossless experiment and must not be
used to meet the benchmark target.

## Chosen design

### 1. Exact pair-distance reuse

The implementation chooses one of the following equivalent ownership forms,
based on the narrowest existing API seam:

- a bounded exact map keyed by the immutable graph identity/fingerprint and
  normalized `(source_node_id, target_node_id)` pair; or
- a shared request-scoped exact-distance cache passed to every
  `RouteProjector`/`FeasibilityChecker` participating in the request.

The cache stores the exact finite distance and the exact unreachable result.
It must not round, bucket, use a geometric approximation, or cache a dynamic
active-leg residual under a static node-pair key. Dynamic residual distance is
derived from the current vehicle snapshot and may only reuse the static route
segment distance that is actually invariant.

`RoadNetwork` remains the authoritative shortest-distance implementation and
its 512-entry source-tree LRU remains exact. The pair/request cache is an
additional bounded layer, not a replacement for graph correctness. If it is
shared by the two workers, metadata mutation is protected and a concurrent
miss may either share one in-flight result or compute the same immutable exact
value once per worker; it must never publish a partial value.

Cache capacity is explicit and bounded by the experiment configuration. There
must be no unbounded dictionary keyed by every historical frame or route. The
benchmark records capacity, current size, hit/miss counts, evictions, and RSS.

### 2. Shared planner/checker evidence

For one exact insertion candidate, the planner creates immutable evidence that
contains the facts already computed for that candidate: graph/frame identity,
current time, vehicle ID and route version, parcel ID, service distance,
base projection, proposed projection, and the derived exact insertion facts.
The checker receives that evidence and validates its fields and invariants
instead of recomputing the same service distance or projections.

Evidence is accepted only when all identity and version checks match. A missing,
malformed, or stale record is a failed reuse and follows the existing
authoritative path (reject/no-trade or an explicitly authorized normal replan);
it is never silently accepted and never replaced by an approximate result.
The canonical settlement/truth boundary still independently validates the
latest world state before committing. Reusing planner evidence does not remove
that correctness barrier.

The evidence is private planning state. Its exact route, node, distance,
vehicle, cost, or feasibility fields must not enter a `Public Lot Descriptor`,
bid, payment, auction ordering, federated input, or cross-platform message.

### 3. Base projection lifetime and invalidation

Base projections are scoped by at least:

- vehicle identity;
- route version and route-stop/active-leg facts;
- current simulation time;
- immutable graph/config fingerprint; and
- the owning request/decision frame.

Keep a base projection while its frame's sequential planning and commit work is
active. Drop it at frame completion/reset. A route mutation increments the
route version and invalidates that vehicle's old base evidence before affected
parcel options are refreshed. A new frame/time, graph change, vehicle
replacement, active-leg change, or planner reset also invalidates the relevant
entries. The key is a safety check, not a reason to retain snapshots forever.

Only affected per-vehicle/per-parcel options are refreshed, using the existing
canonical ordering. This saves duplicate work without changing the shadow
route update or the order in which actions are presented to the policy.

### 4. Necessary-condition filtering

Before projection, use only cheap conditions that are proven necessary for
exact feasibility, such as an invalid lifecycle/arrival or deadline state,
vehicle status that cannot serve, duplicate parcel membership, invalid graph
node membership, or an already-invalid route-version fact. A filter is allowed
to reject a candidate only when a proof says no exact feasible insertion could
exist; it may not be a heuristic ranking shortcut.

The exact service-radius and route feasibility checks remain authoritative.
Safe checks may reduce calls into the exact kernel, but they may not remove an
otherwise feasible option, alter candidate order, or change the private
cross-platform verification sequence. No new public/private cross-platform
prefilter is introduced.

### 5. Batch O(1) maps

At the beginning of each decision frame, build private maps such as:

- `parcel_id -> immutable parcel snapshot`;
- `vehicle_id -> immutable vehicle snapshot`; and
- `parcel_id -> vehicle_id -> immutable insertion evidence/option`.

Use the maps for lookups and targeted invalidation instead of repeated scans.
Keep the canonical sorted/declared tuples alongside the maps for deterministic
iteration. Map construction, updates, and eviction must not consume random
numbers or reorder the existing sequential batch. A local route mutation
updates the one vehicle entry and only its affected parcel edges; frame reset
drops all frame-owned maps.

## Concurrency, memory, and failure handling

- Run the experiment benchmark with `max_workers=2`. Submit and merge work in
  canonical platform order; do not let completion order decide action,
  assignment, settlement, or random behavior.
- Any cache shared by workers must be lock-safe. Immutable projections/evidence
  may be read concurrently. Lock only metadata/cache publication, not the
  expensive exact Dijkstra or projection calculation.
- Validate capacities as positive finite configuration values. Evict bounded
  entries before exceeding the configured entry/byte budget; do not grow a
  cache indefinitely to chase a benchmark number. Memory/RSS is reported with
  the same workload and worker count as the baseline.
- On a graph/config/frame/key mismatch, treat the entry as stale and compute or
  reject through the existing exact path. Never silently use an entry from a
  different graph or frame.
- On an exact computation error, do not publish a partial cache entry. Clear
  the in-flight marker, wake any waiters, preserve the original exception, and
  propagate it in canonical worker order. Pending work is cancelled/cleaned up
  by the existing executor boundary.
- A stale commit remains the existing no-trade/revalidation outcome. The cache
  must not add a hidden retry, re-clear, fallback vehicle, or lifecycle event.

## Semantic invariants

For fixed input, configuration, and seed, the optimized and uncached paths
must have identical:

1. action sequence, candidate/insertion choice, and platform assignment;
2. parcel lifecycle events, Batch boundaries, retry/expiry behavior, and
   route-version transitions;
3. settlement receipts and economic ledger components, including `OP`; and
4. unique committed pickup count and resulting `AR`.

The optimization must not make any decision from wall-clock duration, cache
hit rate, eviction order, worker completion order, or memory pressure. A
semantic fingerprint should cover these protected outputs and be compared
before any performance result is accepted.

## Benchmark and acceptance criteria

Run uncached and optimized exact paths on the same machine, data/config,
`max_workers=2`, and master-seed set. Warm-up policy, process lifetime, and
workload must be recorded. The report must include the semantic fingerprint,
shortest-distance calls, route projection calls, planner/checker evidence
reuse, cache statistics, median/p90, and peak RSS.

The approved performance targets are:

- at least a **30% reduction** in `shortest_distance` calls on the representative
  workload; and
- at least a **20% improvement** in the small-workload median runtime, relative
  to the same exact uncached baseline.

The runtime target belongs to the benchmark report only; no unit test may assert
an elapsed-time threshold. Any target failure must first be diagnosed from the
recorded counters and memory data, not hidden by changing workload, seeds,
deadline, workers, or exactness.

## Tests

Add focused semantic and cache-contract tests rather than timing tests:

- exact pair-cache hits, misses, bounded eviction, unreachable values, graph
  identity, and stale-key invalidation;
- planner/checker reuse of immutable evidence, including a counter proving the
  duplicate service-distance/projection work is not repeated for valid evidence;
- malformed/stale evidence rejection and independent canonical truth/commit
  revalidation;
- base-projection invalidation on route-version, frame/time, active-leg, and
  planner-reset changes;
- Batch map consistency, targeted invalidation, and preservation of canonical
  iteration order;
- fixed-seed regression comparing action/assignment sequences, parcel
  lifecycle, settlement/ledger totals, `OP`, and `AR` between uncached and
  optimized paths; and
- privacy tests proving exact route/location/distance/cost data never enters
  public cross-platform descriptors or a new prefilter, and tests that no
  Top-K/region approximation is active.

The benchmark harness may validate counters and produce the report, but its
wall-clock output is not a CI unit-test assertion.

## Rollout and deferred follow-up

1. Instrument the exact baseline and capture the protected semantic
   fingerprint.
2. Implement the bounded pair/request cache and shared planner/checker
   evidence with explicit invalidation.
3. Add frame-owned base projection lifetime and O(1) Batch maps.
4. Run the fixed-seed semantic suite, then the two-worker benchmark and memory
   report.

If the exact design does not meet both performance targets, stop this stage
without introducing approximation. Use the profile to decide whether an
incremental projection design deserves a separate proposal and semantic
review. Incremental projection is not implemented, enabled, or implied by
this document.
