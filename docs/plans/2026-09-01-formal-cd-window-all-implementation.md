# `formal_cd` Window-All Experiment Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make `formal_cd` run the complete eligible `[13:00,14:00)` workload without parcel-count sampling, with `ev_num` interpreted per Platform and matching outputs and plots.

**Architecture:** Add a preset-owned workload policy and explicitly separate an unresolved window-all point description from the resolved point sent to workers. Branch only the `formal_cd` canonical preparation path: retain the current full-day centrally inset geometry, but select, audit, and deterministically allocate every eligible order from the real one-hour window. Keep fixed-quota behavior unchanged for all other presets.

**Tech Stack:** Python 3.11, dataclasses, pytest, existing process-worker JSON protocol, Matplotlib.

---

### Task 1: Formal preset, flow, and EV contract

**Files:**
- Modify: `experiments/specs.py`
- Modify: `experiments/flows.py`
- Modify: `experiments/run_suite.py`
- Modify: `experiments/preflight.py`
- Test: `tests/experiments/test_suite.py`
- Test: `tests/experiments/test_flows_and_seeds.py`

**Steps:**

1. Add focused failing tests that assert `formal_cd` uses `[13:00,14:00)`, exposes five flows without `parcel_num`, rejects a formal parcel override/flow, keeps other preset axes unchanged, and assigns every Platform the requested `ev_num` with `ev_total = ev_num * platform_num`.
2. Run only those tests and confirm failures come from the old preset-global axis list, old window, and federation-total EV split.
3. Add the smallest preset-owned workload/flow contract. Represent an unresolved `window_all` point explicitly; do not use zero, a large quota, or a hidden sample limit. Keep resolved fixed-quota points and all non-formal behavior compatible.
4. Update flow and CLI resolution so `all` asks each preset for its supported flow set.
5. Run the focused tests and the existing experiment spec/flow tests.
6. Commit with `feat(experiments): define formal window-all points`.

### Task 2: Full-window canonical selection and audit

**Files:**
- Modify: `env/utils/TaskUtils.py`
- Modify: `experiments/canonical_context.py`
- Modify: `experiments/axis_prepare_worker.py`
- Modify: `experiments/canonical_validation.py`
- Test: `tests/experiments/test_canonical_context.py`
- Test: `tests/dataset/test_platform_source_contract.py`
- Test: `tests/experiments/test_preflight.py`

**Steps:**

1. Add compact synthetic-data tests for the half-open real-time window, no time compression, semantic/canonical deduplication, central-region exclusion, map-match exclusion, audit reconciliation, seed-independent membership, and deterministic 2/4/8 Platform allocation. Do not add a Cartesian preset/axis matrix.
2. Run the new tests and confirm they fail because canonical preparation still uses quota reservoirs and full-day compression.
3. Add a streaming window-all loader alongside the existing quota loader. Preserve the existing full-day geometry scan and configured `0.415` inset. Return accepted typed orders plus `raw_in_window`, `duplicate`, `outside_service_region`, `unmappable`, and `accepted` audit counts.
4. Add the `formal_cd` canonical branch that stores the neutral accepted union and derives stable, exclusive Platform ownership. Resolve each point with actual pickup/drop-off counts before publication; fixed-quota branches remain untouched.
5. Include the window, schema/allocation versions, source identities, geometry settings, and audits in the cache identity and manifest so old compressed caches miss cleanly.
6. Validate conservation, global uniqueness, non-empty pickup supply, resolved counts, and per-Platform EV counts in preflight.
7. Run the focused tests plus existing canonical-context and platform-source tests.
8. Commit with `feat(experiments): prepare complete formal time window`.

### Task 3: Process protocol and result integration

**Files:**
- Modify: `experiments/process_orchestrator.py`
- Modify: `experiments/point_worker.py`
- Modify: `experiments/environment_runner.py`
- Modify: `experiments/orchestrator.py`
- Test: `tests/experiments/test_process_orchestrator.py`
- Test: `tests/experiments/test_point_process.py`
- Test: `tests/experiments/test_environment_runner.py`

**Steps:**

1. Add focused failing tests proving the axis-preparation result replaces unresolved formal specifications with resolved point payloads before point requests are written, while workers reject unresolved payloads.
2. Run the tests and verify the expected protocol/count mismatch failures.
3. Return resolved points in the axis manifest and make the parent validate and use them for scheduling, status, requests, metrics, and summaries. Keep custom test seams and non-formal process behavior unchanged.
4. Ensure AR uses the resolved accepted pickup count and outputs record `parcel_num`, `pickup_total`, `dropoff_total`, `parcel_total`, `ev_num`, `ev_total`, and per-Platform counts.
5. Run the focused process/runner tests.
6. Commit with `feat(experiments): run resolved formal workloads`.

### Task 4: Plotting, documentation, and regression verification

**Files:**
- Modify: `experiments/utility.py`
- Modify: `README.md`
- Modify: `.scratch/baseline-experiment-suite/spec.md`
- Modify: relevant stale statements under `docs/plans/`
- Test: `tests/experiments/test_flows_and_seeds.py`

**Steps:**

1. Add focused failing plot tests for the `EVs per platform` label, absence of formal parcel figures, adaptive roughly ten-minute clock ticks, and distinct `ALL`/`platform mean` labels.
2. Run them and confirm the old labels and fixed two-hour locator fail.
3. Update only the affected plotting labels/locator/legend names. Preserve raw CSV values, raw points, presentation-only smoothing, and OP/AR/BPT definitions.
4. Update README, the local experiment spec, and stale formal statements to document the new window-all population, central filtering, five flows, per-Platform EV semantics, audit fields, and actual-count outputs.
5. Run focused plotting tests, all `tests/experiments`, `git diff --check`, and the repository's configured lint/type checks if present. Review the full diff for unrelated changes.
6. Commit with `docs(experiments): document formal window-all workflow`.

### Task 5: Final review

1. Re-read the approved design and check each requirement against the final diff.
2. Run the complete relevant regression command fresh and record its pass/fail count.
3. Inspect `git status`, commit history, and generated artifacts to ensure only source, tests, specs, and documentation were committed.
4. Fix any review finding in a small follow-up commit and re-run the affected verification.
