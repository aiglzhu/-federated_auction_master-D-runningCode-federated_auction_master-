> **Superseded on 2026-09-01:** The current formal data-profile contract is in
> [`2026-09-01-formal-data-profiles-design.md`](2026-09-01-formal-data-profiles-design.md).
> This historical implementation plan is retained below for provenance.

# Formal Cainiao Preset Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add and maintain `formal_cainiao` as a fully executable Chengdu experiment preset with its requested scales, time window, and preset-owned 600-second pickup deadline.

**Architecture:** Extend `PresetSpec` so the existing preset contract owns the fixed pickup deadline alongside its time window. Pass that value through the existing `ParcelConfig` deadline fields and canonical context generation, while registering the new preset at the same CLI/process boundaries used by `formal_cd`.

**Tech Stack:** Python 3, frozen dataclasses, argparse, pytest

---

### Task 1: Specify preset values and deadline behavior

**Files:**
- Modify: `tests/experiments/test_suite.py`
- Modify: `tests/experiments/test_flows_and_seeds.py`
- Modify: `tests/experiments/test_canonical_context.py`

**Step 1: Write failing preset tests**

Add assertions that `formal_cainiao` has parcel values `(500, 1000, 2000,
5000, 10000)`, EV values `(100, 150, 200, 300, 500)`, serving ranges
`(1, 2, 4, 8, 10)`, the approved defaults, window `[46800, 50400)`, and
preset deadline 600.

**Step 2: Write failing integration tests**

Assert the runner writes min/max deadline 600 and horizon 51000, CLI dry-run
accepts the preset, and canonical preparation materializes deadline offsets and
manifest value 600 while formal_cd remains 720.

**Step 3: Run tests and confirm RED**

Run: `pytest -q tests/experiments/test_suite.py tests/experiments/test_flows_and_seeds.py tests/experiments/test_canonical_context.py`

Expected: failures because `formal_cainiao` and preset-owned deadline are not implemented.

### Task 2: Implement the preset contract

**Files:**
- Modify: `experiments/specs.py`
- Modify: `experiments/environment_runner.py`
- Modify: `experiments/canonical_context.py`

**Step 1: Add preset-owned deadline**

Add `pickup_deadline_s: int` to `PresetSpec`, validate it as positive, set
`formal_cd` to 720, preserve small's current configured behavior where needed,
and define `formal_cainiao` with deadline 600 and the approved axes/defaults.

**Step 2: Consume the preset contract**

Replace formal deadline constants/name branches in the runner and canonical
context with `get_preset(point.preset).pickup_deadline_s`. Continue writing the
value through existing `ParcelConfig.pickup_deadline_min_s/max_s` fields and
derive `simulation.end_time_s` from `window_end_s + pickup_deadline_s`.

**Step 3: Run focused tests and confirm GREEN**

Run: `pytest -q tests/experiments/test_suite.py tests/experiments/test_canonical_context.py`

Expected: all tests pass.

### Task 3: Register all built-in pipeline boundaries

**Files:**
- Modify: `experiments/run_suite.py`
- Modify: `experiments/preflight.py`
- Modify: `experiments/process_orchestrator.py`
- Modify: `experiments/point_worker.py`
- Modify: `experiments/environment_runner.py`

**Step 1: Extend allowlists and formal behavior sets**

Accept `formal_cainiao` in both CLIs, canonical process allowlists, required
artifact checks, and pickup-terminal stopping. Preserve `formal` solely as the
historical alias for `formal_cd`.

**Step 2: Run pipeline tests**

Run: `pytest -q tests/experiments/test_flows_and_seeds.py tests/experiments/test_preflight.py tests/experiments/test_point_process.py tests/experiments/test_process_orchestrator.py`

Expected: all tests pass.

### Task 4: Document and verify

**Files:**
- Modify: `README.md`

**Step 1: Document the preset**

Extend the preset contract, axis table, defaults, CLI option list, and example
commands with `formal_cainiao`, including `[13:00, 14:00)`, deadline 600, and
14:10 horizon.

**Step 2: Run the experiment regression suite**

Run: `pytest -q tests/experiments`

Expected: all tests pass.

**Step 3: Run static diff checks**

Run: `git diff --check`

Expected: no output and exit status 0.

### Task 5: Support double-digit platform IDs in runtime randomness

**Files:**
- Modify: `tests/experiments/test_environment_runner.py`
- Modify: `training/Experiment.py:1605-1637`

**Step 1: Write the failing regression test**

Build a `formal_cainiao` 16-platform point, create its runtime randomness, and
assert every platform has all 15 peer secrets and each pair receives identical
secret bytes from both providers.

**Step 2: Run the test and confirm RED**

Run: `python -m pytest -q tests/experiments/test_environment_runner.py::test_runtime_randomness_supports_double_digit_platform_ids`

Expected: FAIL with `KeyError: ('P10', 'P2')`.

**Step 3: Canonicalize pair identities at generation**

Use `tuple(sorted((left, right)))` as the dictionary key and `_runtime_secret`
identity when `pair_keys` is created, matching the existing lookup rule.

**Step 4: Run the test and confirm GREEN**

Run: `python -m pytest -q tests/experiments/test_environment_runner.py::test_runtime_randomness_supports_double_digit_platform_ids`

Expected: PASS.

### Task 6: Revise Cainiao sweep values and defaults

**Files:**
- Modify: `tests/experiments/test_suite.py`
- Modify: `tests/experiments/test_flows_and_seeds.py`
- Modify: `experiments/specs.py`
- Modify: `README.md`

**Step 1: Update tests first**

Require EV values `(100, 150, 200, 300, 500)`, serving ranges
`(1, 2, 4, 8, 10)`, default parcel count 5,000, default EV count 200, and
default serving range 4 km.

**Step 2: Run the focused tests and confirm RED**

Run: `python -m pytest -q tests/experiments/test_suite.py::test_formal_cainiao_axes_defaults_window_and_deadline tests/experiments/test_flows_and_seeds.py::test_cli_accepts_formal_cainiao`

Expected: failures showing the old values/defaults.

**Step 3: Update the preset and README**

Change only `formal_cainiao` axis/default entries and their documented table,
default description, and dry-run expectations.

**Step 4: Verify the complete experiment suite**

Run: `python -c 'import arguments; arguments.TRAINING_DEVICE="cpu"; import pytest; raise SystemExit(pytest.main(["-q", "tests/experiments"]))'`

Expected: all tests pass.
