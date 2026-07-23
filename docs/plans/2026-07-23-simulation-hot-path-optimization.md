# Simulation Hot-Path Optimization Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Reduce multi-episode FA2C training time by removing strictly redundant routing, insertion, state construction, and episode-reset work without changing assignment or reward semantics.

**Architecture:** Preserve the current candidate pool, top-k policy, auction ordering, and schedule feasibility rules. Reuse values already computed at the same decision epoch, share one cached single-source Dijkstra result between distance and path queries, and clone only mutable episode state while continuing to share frozen `Parcel` values.

**Tech Stack:** Python 3.10+, NumPy, SciPy, NetworkX, PyTorch, pytest.

---

### Task 1: Restore the Existing Test Baseline

**Files:**
- Modify: `tests/test_flta.py`

**Step 1: Update the test router interface**

Add `shortest_distance()` and `lower_bound_distance()` to `LinearRouter`, both returning the same deterministic linear distance already used by `shortest_path()`.

**Step 2: Run the existing tests**

Run:

```bash
/home/sxh/miniconda3/envs/bench/bin/python -m pytest tests/test_flta.py -q
```

Expected: the two pre-existing dynamic-capacity tests pass.

### Task 2: Lock Redundant Matching Work Into Failing Tests

**Files:**
- Create: `tests/test_performance_regressions.py`

**Step 1: Add deterministic counting fixtures**

Implement a counting router and fixed-action policy that do not require the omitted Didi order files.

**Step 2: Add failing behavior tests**

Cover these requirements:

```python
def test_local_assignment_reuses_sorted_lower_bound():
    # Each eligible vehicle should request its ALT lower bound once.

def test_best_insertion_reuses_existing_route_edge_distances():
    # Existing schedule edges should not be looked up again as replaced edges.

def test_public_winner_reuses_vehicle_and_insertion_result():
    # The winning vehicle/parcel/route key should be evaluated once.

def test_public_deadline_lower_bound_skips_exact_insertion():
    # An impossible ALT lower bound must prevent exact insertion evaluation.

def test_train_episode_reuses_current_state_as_unchanged_next_state():
    # Current implementation semantics make the second state identical.
```

**Step 3: Verify RED**

Run:

```bash
/home/sxh/miniconda3/envs/bench/bin/python -m pytest tests/test_performance_regressions.py -q
```

Expected: each new regression test fails on the original implementation for its stated redundant-call reason.

### Task 3: Remove Matching-Path Redundancy

**Files:**
- Modify: `flta/matching.py`
- Modify: `flta/federated.py`
- Test: `tests/test_performance_regressions.py`

**Step 1: Carry lower bounds with local candidates**

Sort `(lower_bound, vehicle)` pairs and reuse the stored lower bound for radius/deadline pruning.

**Step 2: Reuse route-edge distances**

While building the existing schedule profile in `best_insertion()`, retain each original route edge distance and use it for the corresponding replaced edge.

**Step 3: Add a safe public deadline shortcut**

Before exact public insertion evaluation, reject only when:

```python
now + lower_bound / speed_km_per_s > parcel.deadline
```

Do not add a cross-platform service-radius constraint because the current training path does not enforce one.

**Step 4: Carry the winning vehicle**

Keep `(bid, distance, insertion_index, platform, vehicle)` in the auction candidate tuple and directly commit that result. Preserve stable platform and vehicle tie ordering.

**Step 5: Reuse the unchanged state**

Pass the existing `states[platform_id]` as `next_states` because `state_batch()` does not read schedules and no other referenced state field changes during public schedule insertion.

**Step 6: Verify GREEN**

Run:

```bash
/home/sxh/miniconda3/envs/bench/bin/python -m pytest tests/test_performance_regressions.py tests/test_flta.py -q
```

Expected: all targeted tests pass.

### Task 4: Share Single-Source Distance and Path Computation

**Files:**
- Modify: `flta/router.py`
- Test: `tests/test_performance_regressions.py`

**Step 1: Add a failing Dijkstra-count test**

Build a tiny sparse graph-backed `RoadRouter`, patch the SciPy Dijkstra call, request `shortest_distance(start, end)` followed by `shortest_path(start, end)`, and require one underlying Dijkstra execution.

**Step 2: Verify RED**

Run:

```bash
/home/sxh/miniconda3/envs/bench/bin/python -m pytest tests/test_performance_regressions.py -k single_source -q
```

Expected: two Dijkstra calls on the original split caches.

**Step 3: Implement one source cache**

Make `_distance_from_source()` return the distance component of cached `_from_source()`. Keep the method as a compatibility wrapper but remove its independent LRU.

**Step 4: Verify GREEN**

Run the focused test again and require one Dijkstra call plus identical path distance.

### Task 5: Add a Lightweight Episode Clone

**Files:**
- Modify: `flta/federated.py`
- Modify: `TrainBidPolicy.py`
- Test: `tests/test_performance_regressions.py`

**Step 1: Add failing clone isolation tests**

Require:

```python
clone is not base
clone.vehicles[0] is not base.vehicles[0]
clone.vehicles[0].schedule is not base.vehicles[0].schedule
clone.local_parcels[0] is base.local_parcels[0]
clone.vehicles[0].schedule[0] is base.vehicles[0].schedule[0]
```

Mutating cloned vehicle state or lists must not mutate the base platform.

**Step 2: Implement the minimal clone helper**

Use `dataclasses.replace()` for `ElectricVehicle` and explicitly copy its mutable lists. Construct new `Platform` objects with copied vehicle/local-parcel lists while sharing frozen parcel values.

**Step 3: Replace episode `deepcopy`**

Call the helper from `TrainBidPolicy.main()` and remove the unused `copy` import.

**Step 4: Verify GREEN**

Run the focused tests and compare canonical platform snapshots against `copy.deepcopy()` before any mutations.

### Task 6: Benchmark and Differential Verification

**Files:**
- Create: `benchmarks/benchmark_simulation_hotpaths.py`
- Test: `tests/test_performance_regressions.py`

**Step 1: Add a deterministic benchmark**

Report:

- public-auction lower-bound calls
- `best_insertion` calls and duplicate keys
- logical shortest-distance calls
- source Dijkstra cache misses
- episode clone median/p95
- synthetic episode median/p95

Use at least two warmups and seven timed repetitions. Do not assert absolute milliseconds in CI.

**Step 2: Run full verification**

Run:

```bash
/home/sxh/miniconda3/envs/bench/bin/python -m pytest -q
/home/sxh/miniconda3/envs/bench/bin/python benchmarks/benchmark_simulation_hotpaths.py
```

Expected:

- all tests pass
- optimized and reference canonical snapshots/rewards are identical
- winner duplicate insertion count is zero
- lower-bound and logical distance request counts decrease
- distance then path uses one source Dijkstra
- lightweight clone is materially faster than `deepcopy`

### Task 7: Independent Review

**Files:**
- Review all changed files.

**Step 1: Spec-compliance review**

Check that every production change traces to a listed redundant computation and that no top-k, candidate-pool, auction, deadline, capacity, or paper semantic is changed.

**Step 2: Code-quality review**

Check mutable-state aliasing, cache correctness, tie ordering, test realism, and benchmark methodology.

**Step 3: Re-run verification after any review fix**

Run the full pytest and benchmark commands again before reporting completion.
