# Lossless Experiment Performance Optimization Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Reduce repeated exact shortest-distance and route-projection work in the small experiment path while preserving the fixed-seed action/assignment sequence, parcel lifecycle, settlement ledger, `OP`, `AR`, privacy boundary, and Batch barriers.

**Architecture:** Profile the current uncached behavior first using deterministic work counters and a fixed-seed semantic fingerprint; do not infer a hotspot from wall-clock time. Then add one bounded exact pair-distance reuse layer at the existing `RoadNetwork`/`RouteProjector` seam, reuse the `RouteProjection` and service-distance facts already produced by `InsertionPlanner` when calling `FeasibilityChecker`, and make the planner's base cache automatically frame/current-time scoped. Finally add only proof-backed necessary checks and an O(1) private vehicle map in `baseline/Methods.py`; the authoritative settlement revalidation remains unchanged.

**Tech Stack:** Python 3.11+, dataclasses/immutable snapshots, NetworkX/SciPy routing, existing `PerformanceProfiler`, pytest, standalone benchmark script, JSON/JSONL benchmark artifacts, `resource` RSS sampling where available.

---

## Scope and guardrails

This is a computation-only change on the current `exp/v5-mixed-attribution` branch. Keep `max_workers=2`, canonical platform/action ordering, seeded tie-breaking, private exact feasibility, route-version checks, and the existing settlement truth barrier. Do not add a new core CLI flag or configuration field. A benchmark script may have its own narrow `--rounds`/`--output` arguments because a reproducible command was explicitly requested.

The working tree already contains unrelated user edits. These five files are dirty-document no-go zones and must not be edited, reformatted, staged, or reset:

- `docs/adr/0001-private-platform-state-with-synchronized-cross-batches.md`
- `docs/adr/0003-core-auction-without-cryptographic-execution.md`
- `docs/adr/0004-privacy-safe-cooperation-fee-auction.md`
- `docs/adr/0007-item-owned-wait-credit-and-non-action-profit.md`
- `docs/update_0815_implementation.md`

The implementation must not add Top-K/region approximation, approximate distances, candidate removal, incremental/cross-frame projection, randomness consumption in caches, or a general evidence framework. Use the existing immutable `RouteProjection` and `RouteInsertionOption` as the narrow planner/checker facts; add no generalized evidence registry. Production counters must be opt-in through `FLTA_PROFILE`/an enabled `PerformanceProfiler`, or use the existing `RoadNetwork` cache statistics that do not measure wall time; the default hot path must not acquire a new measurement lock. Unit tests must not assert elapsed time or sleep/wait for timing. The benchmark, not pytest, owns performance acceptance.

### Task 1: Establish exact-work baseline, semantic fingerprint, and small benchmark

**Files:**

- Create: `tests/test_lossless_experiment_performance.py`
- Create: `benchmarks/__init__.py`
- Create: `benchmarks/lossless_experiment_performance.py`
- Modify: `performance.py`
- Modify: `env/utils/RoadNetwork.py`
- Modify: `env/utils/RouteUtils.py`

**Step 1: Write the failing focused tests**

In `tests/test_lossless_experiment_performance.py`, build one small deterministic synthetic workload (a fixed directed graph, fixed parcels/vehicles, fixed seed, and fixed simulation options; no Chengdu input or large matrix) and add only these contracts:

1. The baseline run reports separate exact work counters for API requests (`shortest_distance_api_calls`, projection/checker calls), underlying source-tree misses, and pair-cache hits/misses, plus a stable fingerprint containing ordered actions, assignments, lifecycle status/events, ledger components, `OP`, and `AR`.
2. Repeating the uncached run with the same seed/options returns the same fingerprint and the same integer work counters.
3. Counter snapshots are JSON-safe and contain no wall-clock field used for semantic comparison.
4. The benchmark's report schema names the seed/options/workload, baseline/optimized labels, counters, median/p90 fields, and peak RSS without asserting a runtime threshold.

Use the existing synthetic environment/result types where practical: collect each ordered `PlatformActionBatch`, committed assignment/lifecycle IDs from each `JointStepResult`, and final `Environment.metrics`/`pickup_progress_snapshot`; hash a canonical JSON encoding rather than object IDs or unordered sets. Keep the fixture small enough for a focused test; do not add a parameter matrix.

**Step 2: Run the tests to verify RED**

Run:

```bash
python -m pytest tests/test_lossless_experiment_performance.py -q --capture=no
```

Expected: FAIL because the work-counter snapshot, semantic fingerprint helper, and benchmark report helper do not yet exist.

**Step 3: Add the minimum measurement surface**

Add `benchmarks/__init__.py` as the package marker and keep all benchmark/fingerprint assembly in `benchmarks/lossless_experiment_performance.py`. Extend `PerformanceProfiler` with deterministic integer counters only (reuse its existing `count`/`snapshot` shape), and increment them only when an enabled profiler is supplied/`FLTA_PROFILE` is active; an ordinary run must not acquire a new measurement lock. Preserve return values and exceptions. Keep the existing no-wall-clock `RoadNetwork.cache_info()` source-tree hit/miss statistics, and expose separate optional counters for API requests, underlying source-tree misses, pair-cache hits/misses, route projections, and checker calls—an API request must not be conflated with a source-tree miss or pair-cache hit. Do not alter `run_experiment.py`, `experiments/run_suite.py`, or any production config.

The benchmark command must run the same small synthetic workload/options twice (uncached baseline and optimized mode), use `max_workers=2`, discard one warm-up, run five measured rounds, report median and p90 runtime plus the separated exact work counters and peak RSS, and write one JSON artifact. The baseline mode may disable only the new pair-reuse layer; it must still use the authoritative exact `RoadNetwork` algorithm and source-tree cache. Keep wall-clock values out of unit-test assertions.

**Step 4: Run focused tests and the baseline benchmark**

Run:

```bash
python -m pytest tests/test_lossless_experiment_performance.py tests/item_credit/test_performance_profile.py -q --capture=no
python -m benchmarks.lossless_experiment_performance --rounds 5 --output output/lossless-performance/baseline.json
```

Expected: focused tests PASS; the benchmark artifact records the uncached work counters and fingerprint, and its command output states workload/seed/options and `max_workers=2`.

**Step 5: Commit the profiling surface**

```bash
git add performance.py env/utils/RoadNetwork.py env/utils/RouteUtils.py tests/test_lossless_experiment_performance.py benchmarks/__init__.py benchmarks/lossless_experiment_performance.py
git commit -m "perf: add deterministic lossless experiment profile"
```

### Task 2: Add bounded exact reuse and repair planner/checker/base-cache lifetime

**Files:**

- Modify: `env/utils/RoadNetwork.py`
- Modify: `env/utils/RouteUtils.py`
- Test: `tests/test_lossless_experiment_performance.py`
- Modify: `benchmarks/lossless_experiment_performance.py`

**Step 1: Add failing cache/lifetime and call-count tests**

Extend the focused test file with small, direct contracts:

- exact `(source, target)` hits, misses, unreachable values, bounded eviction, and graph identity/stale-key invalidation;
- a repeated planner/checker candidate where the second exact path reuses the service distance and the already-built base/proposed `RouteProjection`, with a counter proving duplicate shortest/projection work falls;
- base projection entries automatically cleared when `InsertionPlanner` observes a new frame/current time, and existing vehicle equality/route-version checks reject active-leg/route mutations within a time slice; constructing/resetting the planner starts empty; and
- optimized and uncached runs produce exactly equal options, ordered assignments/actions, lifecycle/ledger fingerprint, `OP`, and `AR`.

Do not add a large route/deadline/capacity matrix. Do not use `time.perf_counter` in pytest.

**Step 2: Run the focused tests to verify RED**

```bash
python -m pytest tests/test_lossless_experiment_performance.py -q --capture=no
```

Expected: FAIL on bounded pair reuse, stale/lifetime invalidation, and the duplicate-call assertion; the uncached semantic fingerprint remains the reference.

**Step 3: Implement the smallest exact reuse seam**

In `env/utils/RoadNetwork.py`, add a bounded exact pair-result map owned by the network. Derive its default capacity internally from the existing positive `source_cache_size`; allow an internal constructor/test switch (for example, zero capacity) to disable only this new layer for the baseline comparison, without adding core config or CLI. Key it with graph identity/fingerprint and normalized `(source_node_id, target_node_id)`; cache finite distances and the exact unreachable value, with explicit capacity/hit/miss/eviction/stale counters and lock-protected publication only when the layer is enabled. Compute Dijkstra/source-tree work outside the lock and never publish partial/error values. Keep the existing bounded source-tree LRU authoritative and keep its no-wall-clock stats distinct from pair-cache stats.

In `env/utils/RouteUtils.py`, let `RouteProjector` use that exact layer for static node-pair work, while deriving active-leg residuals only from the current immutable vehicle snapshot. In `InsertionPlanner`, use only the existing `service_distance_km`, `base_projection`, and `proposed_projection` parameters to share the facts already computed for the candidate; add at most a minimal private reuse/fallback path, not an evidence class or registry. The checker validates identity/route/version/invariants and falls back to the existing exact computation when a supplied fact is absent or mismatched; never accept an approximation.

Make base projection ownership explicit without retaining historical frames: inside `InsertionPlanner.enumerate_feasible`, clear the private base map when the existing `current_time_s`/frame marker changes, and retain entries only while that time slice is active. Within a time slice, the existing `cached[0] == vehicle` equality plus route-version/route-stop/active-leg facts is the invalidation guard; a new planner naturally starts empty. Do not add `begin_frame` wiring, touch environment/policy/settlement callers, or create a process-wide cache.

**Step 4: Run focused contracts and verify semantic equality**

```bash
python -m pytest tests/test_lossless_experiment_performance.py tests/baseline/test_methods.py tests/item_credit/test_state_contract.py tests/item_credit/test_settlement_attribution.py -q --capture=no
```

Expected: PASS with bounded cache size and explicit invalidations; optimized and uncached fingerprints/options/assignments/ledger are byte-for-byte equal. Any stale evidence still follows the canonical no-trade/revalidation outcome.

**Step 5: Commit the exact reuse implementation**

```bash
git add env/utils/RoadNetwork.py env/utils/RouteUtils.py tests/test_lossless_experiment_performance.py benchmarks/lossless_experiment_performance.py
git commit -m "perf: reuse exact route work within a frame"
```

### Task 3: Add only proof-backed necessary checks and O(1) vehicle lookup

**Files:**

- Modify: `baseline/Methods.py`
- Modify: `env/utils/RouteUtils.py`
- Test: `tests/test_lossless_experiment_performance.py`
- Test: `tests/baseline/test_methods.py`

**Step 1: Write the failing focused tests**

Add a counter/behavior test covering only strict necessary conditions: the existing `RETURNING`, arrival/deadline, and duplicate-parcel checks; `parcel.capacity_units > vehicle.max_capacity`; and an exact current-to-pickup earliest arrival that exceeds the parcel deadline. A valid candidate must still reach exact feasibility. Unknown graph nodes must retain the existing exception behavior, not be converted to an empty result. Add a test that the `_LocalAlgorithm` vehicle lookup uses a private `vehicle_id -> VehicleSnapshot` map and preserves the existing request/vehicle/insertion ordering. Compare the same fixed-seed options/assignments/ledger fingerprint after the map/filter change. Do not test timing or enumerate a large combination matrix.

**Step 2: Run focused tests to verify RED**

```bash
python -m pytest tests/test_lossless_experiment_performance.py tests/baseline/test_methods.py -q --capture=no
```

Expected: FAIL because the current `_all_edges` performs a linear `next(...)` scan and the safe pre-projection checks are not centralized/counted.

**Step 3: Implement the minimal private optimization**

In `baseline/Methods.py`, make the surgical replacement in `_all_edges`: build one private `vehicle_id -> VehicleSnapshot` map for that state and replace the current `next(...)` linear scan with `.get()`. Leave all other consumers, shadow ordering, sorted tuples, and tie keys unchanged; do not modify FLTA, whose frame maps already provide the required O(1) seam.

In `RouteUtils.py`, add only the listed private necessary checks: preserve the existing `RETURNING`, arrival/deadline, and duplicate-parcel guards; reject a parcel whose capacity exceeds the vehicle maximum; and use the exact current-to-pickup travel distance plus vehicle speed/active-leg facts to reject only when the earliest pickup arrival is already past the deadline. Do not turn unknown graph nodes into empty results, and do not add region/status/capacity/cost/location/distance checks to any cross-platform public filter or descriptor. Exact service-radius and route feasibility remain private authoritative checks. Preserve canonical sorting, seeded iteration, and privacy payloads byte-for-byte.

**Step 4: Run focused and semantic regression checks**

```bash
python -m pytest tests/test_lossless_experiment_performance.py tests/baseline/test_methods.py tests/item_credit/test_state_contract.py tests/item_credit/test_settlement_attribution.py -q --capture=no
```

Expected: PASS; invalid candidates avoid projection, valid options and all protected outputs remain unchanged, and no public descriptor/federated message gains private route facts.

**Step 5: Commit the filter/map change**

```bash
git add baseline/Methods.py env/utils/RouteUtils.py tests/test_lossless_experiment_performance.py tests/baseline/test_methods.py
git commit -m "perf: short-circuit impossible route candidates"
```

### Task 4: Document the runbook, benchmark the target, and verify the whole tree

**Files:**

- Modify: `README.md`
- Modify: `benchmarks/lossless_experiment_performance.py`
- Modify: `tests/test_lossless_experiment_performance.py` (only if report-schema coverage needs a narrow adjustment)

**Step 1: Add the failing report-schema check**

Add one non-timing test that the benchmark report contains workload identity, fixed seed/options, `max_workers=2`, separate API-request/source-tree-miss/pair-cache/projection/checker counters, semantic fingerprint, median/p90, and peak RSS. The test must not assert a runtime value and must not test README text.

**Step 2: Run the focused report/docs checks to verify RED**

```bash
python -m pytest tests/test_lossless_experiment_performance.py -q --capture=no
```

Expected: FAIL until the report fields are present.

**Step 3: Add the concise operator guide and acceptance behavior**

Add a short README subsection covering:

```bash
python -m benchmarks.lossless_experiment_performance --rounds 5 --output output/lossless-performance/report.json
```

State that baseline and optimized runs use identical synthetic workload/config/seed set and `max_workers=2`; five measured rounds use median/p90 and report the separated counters/RSS. State the acceptance gates as at least 30% fewer exact `shortest_distance` API calls (with source-tree misses and pair-cache hits reported separately) and at least 20% better small-workload median runtime. The runtime target is benchmark-only, never a pytest assertion. If either target misses, first inspect the recorded counters/memory/profile; same-semantic micro-adjustments are allowed only when supported by that profile, and then the benchmark must be rerun. Stop this stage rather than introducing approximation, Top-K, region filtering, or incremental projection; propose a separate design only after review.

Keep the benchmark output deterministic in all semantic fields; wall-clock and RSS are measurement fields only. Do not edit any of the five dirty-document no-go files listed above.

**Step 4: Run the benchmark and full verification**

Run the focused suite first:

```bash
python -m pytest tests/test_lossless_experiment_performance.py tests/item_credit/test_performance_profile.py tests/baseline/test_methods.py tests/item_credit/test_state_contract.py tests/item_credit/test_settlement_attribution.py -q --capture=no
```

Then run five benchmark rounds:

```bash
python -m benchmarks.lossless_experiment_performance --rounds 5 --output output/lossless-performance/report.json
```

Accept only if the report has identical semantic fingerprints/options/assignments/lifecycle/ledger/`OP`/`AR`, at least 30% fewer exact shortest-distance API calls, and at least 20% lower small-workload median runtime with the same `max_workers=2`. If a target misses, retain the profile and stop after any same-semantic, profile-supported micro-adjustment; do not tune by changing seeds, deadlines, worker count, exactness, or workload, and do not jump to incremental/approximate work. Finally run the repository test tree and changed-file static checks:

```bash
python -m pytest tests -q -s
ruff check performance.py env/utils/RoadNetwork.py env/utils/RouteUtils.py baseline/Methods.py benchmarks/__init__.py benchmarks/lossless_experiment_performance.py tests/test_lossless_experiment_performance.py tests/baseline/test_methods.py
```

Expected: `python -m pytest tests -q -s` passes for this tree and no wall-clock pytest assertion exists. A separate root-level pytest collection may report pre-existing legacy imports for missing `flta.matching`/`flta.federated`; record that fact as unrelated and do not count it as this change's failure. Ruff is intentionally limited to changed Python files (or use `python -m compileall -q` on the same list); do not require a full-repository Ruff pass.

After every implementation task, pause for one fresh Luna reviewer combining spec and quality review before starting the next task. At the end, obtain one independent fresh Luna review of the complete implementation. These are review checkpoints only; they must not mutate the five dirty docs or broaden scope.

**Step 5: Commit the plan/runbook verification update**

```bash
git add README.md benchmarks/lossless_experiment_performance.py tests/test_lossless_experiment_performance.py
git commit -m "docs: document lossless experiment performance benchmark"
```

The plan itself is committed on the current branch with:

```bash
git add docs/plans/2026-08-25-lossless-experiment-performance-implementation.md
git commit -m "docs: plan lossless experiment performance optimizations"
```
