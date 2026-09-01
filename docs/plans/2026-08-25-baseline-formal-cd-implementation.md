# Baseline and `formal_cd` corrections Implementation Plan

> **Superseded for formal_cd workload/data semantics by docs/plans/2026-09-01-formal-cd-window-all-design.md; other baseline decisions remain historical/current as applicable.**

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Align the six-method baseline suite with the approved cross-pool state machine, corrected economic metrics, and bounded `formal_cd` experiment lifecycle.

**Architecture:** Keep one authoritative `Environment` and settlement ledger. Add explicit local/cross strategy adapters at the baseline boundary, make cross-pool attempts one-shot and persistent, and pass structured Batch telemetry to the existing orchestrator. Keep raw metrics unchanged while making plotting and README presentation reflect the new time, seed, checkpoint, and percentage contracts.

**Tech Stack:** Python 3.11+, dataclasses, SciPy/NetworkX route planning, Rich, Matplotlib/PCHIP, pytest, existing CLI `python -m experiments.run_suite`.

---

### Task 1: Make local actions and the six-method registry explicit

**Files:**

- Modify: `baseline/Methods.py` (`_BatchPlan`, `_LocalAlgorithm.decide`, `BaselineComponents`, `build_baseline_components`)
- Modify: `experiments/specs.py` (`ALGORITHM_METHODS` and canonical method names)
- Test: `tests/baseline/test_methods.py` (update the existing LocalSum semantic test; add one focused action-contract assertion)
- Test: `tests/experiments/test_suite.py` (update the existing method-list assertion only if its expected names change)

**Step 1: Write the focused RED assertions**

Change `test_localsum_is_deadline_ordered_and_releases_the_unmatched_tail` to
assert `ParcelAction.WAIT` for the unmatched tail. Add one compact assertion
that a non-LocalSum method releases its non-local parcel while LocalSum does
not. Do not create a Cartesian matrix over methods, EV counts, and deadlines.

**Step 2: Run the focused tests**

Run:

```bash
python -m pytest tests/baseline/test_methods.py tests/experiments/test_suite.py -q
```

Expected: FAIL because the current policy maps every non-selected local parcel
to `RELEASE` and does not carry a deferred/local-waiting action plan.

**Step 3: Implement the minimum action contract**

Give `_BatchPlan` enough information to distinguish selected local proposals,
released parcels, and deferred parcels. Emit `WAIT` for LocalSum failures and
`RELEASE` only for methods whose approved design enters the cross pool. Keep
deadline/arrival/parcel ID ordering stable, retain the current matcher cache,
and keep `FLTA` out of `build_baseline_components`. Ensure the public registry
contains exactly `localsum`, `impgta`, `mra`, `rl-capa`, `fed-ltd`, and `flta`.

**Step 4: Run the focused tests GREEN**

Run the same pytest command. Expected: PASS, with the pre-existing tests for
MRA, ImpGTA, and Fed-LTD still exercising their current local contracts.

**Step 5: Commit**

```bash
git add baseline/Methods.py experiments/specs.py tests/baseline/test_methods.py tests/experiments/test_suite.py
git commit -m "fix(baseline): make local action contracts explicit"
```

### Task 2: Enforce one-shot cross-pool selection and deadline retries

**Files:**

- Modify: `baseline/Methods.py` (`RegionalPriorityCrossBidder`, random/residual strategy adapters, fixed-payment adapters)
- Modify: `env/Environment.py` (`step`, cross-pool collection/attempt bookkeeping, expiry telemetry)
- Modify: `env/utils/SettlementUtils.py` (`verify_cross_intents`/`commit_cross_awards` candidate binding)
- Test: `tests/baseline/test_methods.py` (one deterministic candidate-selection test)
- Test: `tests/item_credit/test_settlement_attribution.py` (update the existing cross settlement assertion for retry/no-payment semantics)

**Step 1: Write one high-value RED test**

Use a deterministic two-Batch fixture/stub to assert that a random
cross-platform parcel draws uniformly from one global pool of all same-Region,
non-origin opaque EV handles in Batch 1, does not try a second EV after the
selected insertion fails, remains in `CROSS_POOL`, and may draw again in Batch
2. Assert that the parcel expires at its deadline with no payment. Add one
small factory-mapping assertion that ImpGTA and MRA select the global-random
strategy while Fed-LTD selects residual-EV strategy. Modify the existing
settlement test rather than adding a second test for the same old fallback
behavior.

**Step 2: Run the focused tests**

```bash
python -m pytest tests/baseline/test_methods.py tests/item_credit/test_settlement_attribution.py -q
```

Expected: FAIL because random candidates are currently feasibility/availability
filtered and the cross path can expose more than one candidate to settlement.

**Step 3: Implement the explicit strategy boundary**

For ImpGTA/MRA random cross matching, build one global pool of all same-Region,
non-origin opaque EV handles, draw uniformly from that pool once per parcel and
Batch using a stable seed, and pass only that handle to the private feasibility
kernel. Do not choose a platform first, weight by platform candidate count, or
filter the public draw by exact route, location, capacity, status, or cost. The
factory mapping must be explicit and tested: both ImpGTA and MRA use the
global-random strategy. For Fed-LTD, use only the EV residual after that
Batch's KM matching. Keep a failed attempt as `CROSS_POOL`, increment its
counter once, and never fallback within the Batch. Resample on the next Batch
until `deadline_s` expires. Keep RL-CAPA's non-federated bid path and FLTA's
existing auction path separate. Preserve the authoritative copy-on-write
settlement and exactly-once payment behavior.

**Step 4: Run the focused tests GREEN**

Run the same pytest command. Expected: PASS, including no-payment-on-failure
and persistent cross-pool assertions.

**Step 5: Commit**

```bash
git add baseline/Methods.py env/Environment.py env/utils/SettlementUtils.py tests/baseline/test_methods.py tests/item_credit/test_settlement_attribution.py
git commit -m "fix(cross): enforce one-shot pool retries"
```

### Task 3: Correct CAPA/ImpGTA/Fed-LTD local semantics and FLTA availability

**Files:**

- Modify: `baseline/Methods.py` (`_capa`, `_impgta`, `_future_gate`, `_fed_ltd`)
- Modify: `experiments/environment_runner.py` (`_run_flta` unavailable result and method dispatch; no implicit checkpoint)
- Modify: `experiments/run_suite.py` (make `--checkpoint` opt-in with no repository-model default)
- Modify: `experiments/metrics.py` (`AlgorithmResult` status metadata and normalization)
- Modify: `experiments/orchestrator.py` (skip metrics/plots for unavailable methods while retaining status in summary)
- Test: `tests/baseline/test_methods.py` (update the existing CAPA/ImpGTA/Fed-LTD tests; add no method-product matrix)
- Test: `tests/experiments/test_environment_runner.py` (missing/incompatible checkpoint status)
- Test: `tests/experiments/test_flows_and_seeds.py` (formal CLI without explicit checkpoint is unavailable and never selects the repository model)

**Step 1: Write the focused RED assertions**

Update the existing CAPA threshold test to calculate and assert the approved
CAPA Eq. 6 capacity/detour utility and dynamic threshold. Keep the existing
future-gate and sparse-KM tests as the ImpGTA/Fed-LTD coverage. Add one FLTA
assertion requiring `status=unavailable`, empty metric series, and no fabricated
OP/AR/BPT curve when `--checkpoint` is omitted, missing, or incompatible; the
test must also prove that `model/flta-episode-000350.pt` is not selected by
default.

**Step 2: Run the focused tests**

```bash
python -m pytest tests/baseline/test_methods.py tests/experiments/test_environment_runner.py tests/experiments/test_flows_and_seeds.py -q
```

Expected: FAIL on the old CAPA formula and the current missing-checkpoint
exception/implicit repository-model result contract.

**Step 3: Implement the minimum algorithm corrections**

Implement CAPA Eq. 6's capacity and route-detour terms with the configured
dynamic threshold and no RL state. Keep ImpGTA's reference prediction accuracy,
bounded zero-mean noise, and capacity/fare gate; keep MRA's minimum-bid rounds;
keep Fed-LTD's sparse KM and residual EV set. Make FLTA run weights-only,
`explore=False`, `learning=False`, and require an explicitly supplied
`--checkpoint` for formal numeric inference. With no explicit path, a missing
path, or an incompatible checkpoint, return a typed unavailable
`AlgorithmResult`/summary entry rather than a fake metric series; never fall
back to `model/flta-episode-000350.pt`. Do not change checkpoint loading
lineage to silently accept old weights.

**Step 4: Run the focused tests GREEN**

Run the same pytest command. Expected: PASS, including the updated old
semantic tests.

**Step 5: Commit**

```bash
git add baseline/Methods.py experiments/environment_runner.py experiments/run_suite.py experiments/metrics.py experiments/orchestrator.py tests/baseline/test_methods.py tests/experiments/test_environment_runner.py tests/experiments/test_flows_and_seeds.py
git commit -m "fix(baselines): correct CAPA and FLTA availability"
```

### Task 4: Correct `formal_cd` stopping, OP/AR/BPT, and structured Batch telemetry

**Files:**

- Modify: `experiments/specs.py` (`formal_cd` window and canonical alias)
- Modify: `experiments/environment_runner.py` (720-second cap, early stop, Batch event payload)
- Modify: `env/Environment.py` (cross commit outcome/attempt counters exposed to the runner)
- Modify: `experiments/metrics.py` (unique assignment AR and OP component validation)
- Modify: `experiments/orchestrator.py` (forward Batch events without counting them as completed algorithms)
- Modify: `experiments/utility.py` (`ProgressReporter` Batch detail/percentage rendering)
- Test: `tests/experiments/test_suite.py` (update existing formal window/deadline tests)
- Test: `tests/experiments/test_flows_and_seeds.py` (update existing CLI dry-run canonical payload test)
- Test: `tests/experiments/test_environment_runner.py` (one early-stop/max-horizon test)
- Test: `tests/item_credit/test_settlement_attribution.py` (one cross-commit AR test)

**Step 1: Write the focused RED assertions**

Update the existing formal tests to require `[08:00, 09:00)`, fixed `720 s`,
and `simulation.end_time_s == 09:12`. Add one small fixture that assigns one
local and one cross parcel and asserts AR counts each pickup once and OP is the
sum of local, origin-cross, and serving-cross components. Add one stop test
that proves all-assigned/all-expired ends before the horizon and an unfinished
run cannot exceed `ceil(4320 / batch_interval)` Batches.

**Step 2: Run the focused tests**

```bash
python -m pytest tests/experiments/test_suite.py tests/experiments/test_flows_and_seeds.py tests/experiments/test_environment_runner.py tests/item_credit/test_settlement_attribution.py -q
```

Expected: FAIL on the current formal window and/or missing cross AR/Batch
telemetry assertions.

**Step 3: Implement the bounded lifecycle and accounting**

Make `formal_cd` canonical at 08:00–09:00 and set its fixed deadline to 720 s;
derive the inclusive upper bound only as `window_end + deadline`. Stop when
all pickups are `ASSIGNED`/`EXPIRED`, otherwise stop at that bound. Emit one
structured Batch event with simulated time, `batch/max_batches`, clamped
percentage, matched/expired counts, local waiting, cross-pool size, failed
attempts, OP, AR, BPT, and wall runtime. Count AR from unique committed
lifecycle transitions, ensure cross commits emit `CROSS_COMMITTED`, and keep
BPT limited to non-empty local decision plus final route matching time. Keep
auction/payment/UI/plot time out of BPT.

**Step 4: Run the focused tests GREEN**

Run the same pytest command. Expected: PASS, including the explicit cross AR
and formal stop checks.

**Step 5: Commit**

```bash
git add experiments/specs.py experiments/environment_runner.py env/Environment.py experiments/metrics.py experiments/orchestrator.py experiments/utility.py tests/experiments/test_suite.py tests/experiments/test_flows_and_seeds.py tests/experiments/test_environment_runner.py tests/item_credit/test_settlement_attribution.py
git commit -m "fix(experiments): bound formal lifecycle and metrics"
```

### Task 5: Preserve raw results, add PCHIP/seed CI presentation, and update README

**Files:**

- Modify: `experiments/metrics.py` (multi-seed mean/95% CI fields; cumulative AR validation)
- Modify: `experiments/utility.py` (PCHIP display interpolation, raw points, CI band)
- Modify: `experiments/orchestrator.py` (persist raw seed data and aggregate metadata)
- Modify: `experiments/run_suite.py` (only if required to expose the documented flags consistently)
- Modify: `README.md` (operator commands, parameter settings, checkpoints, outputs)
- Test: `tests/experiments/test_flows_and_seeds.py` (modify the existing multi-seed/plot tests to assert raw-point preservation, validated AR, and CI only for multiple seeds)

**Step 1: Write the focused RED assertions**

Change the existing plot test to assert that source CSV values are unchanged,
raw points remain visible, and PCHIP is used only for display. Extend the
existing multi-seed test with one assertion for mean plus 95% CI metadata and
one assertion that a single seed has no CI band. Assert that non-monotone
cumulative AR input fails validation; for valid input, PCHIP uses the monotone
points and preserves both raw endpoints. Do not add separate tests for every
metric/axis combination.

**Step 2: Run the focused tests**

```bash
python -m pytest tests/experiments/test_flows_and_seeds.py -q
```

Expected: FAIL because current plots are straight raw lines and aggregated
results do not expose seed confidence intervals.

**Step 3: Implement presentation and operator documentation**

Keep `metrics.csv`, `platform_timeseries.csv`, and raw seed values untouched.
Validate cumulative AR before aggregation or plotting and fail explicitly on a
decrease; never clamp or otherwise repair the input. Use SciPy PCHIP only for
validated monotone points and preserve both raw endpoints; overlay faint raw
points and draw mean/95% CI only when `--master-seeds` has multiple seeds.
Keep unavailable FLTA out of numeric curves. Update `README.md` by replacing
the existing incorrect `formal_cd` `[08:00, 22:00)` and `22:12` statements,
not merely appending a new paragraph. Document the exact `formal_cd` dry-run,
quick/small run, and full run commands; explain `--checkpoint`,
`--master-seeds`, `--methods`, `--max-workers`, `--no-progress`, and
`--dry-run`; state the 08:00–09:00 demand window, 720-second cap, 09:12 upper
bound, explicit-checkpoint/unavailable behavior, baseline parameter knobs,
Rich Batch percentage, and `summary.json`/`metrics.csv`/raw/aggregate output
layout.

The README's full numeric command must visibly pass a validated checkpoint,
for example:

```bash
python -m experiments.run_suite --preset formal_cd --experiment all \
  --output-dir output/baseline-experiments/formal \
  --checkpoint /absolute/path/to/validated-flta.pt --max-workers 2
```

It must also state that omitting `--checkpoint` leaves `flta` as
`unavailable` and never selects `model/flta-episode-000350.pt`.

**Step 4: Run focused and command-level verification**

```bash
python -m pytest tests/experiments/test_flows_and_seeds.py -q
python -m experiments.run_suite --preset formal_cd --experiment all --output-dir /tmp/formal-cd-dry-run --max-workers 2 --dry-run
```

Expected: pytest PASS; dry-run exits `0` and writes
`/tmp/formal-cd-dry-run/<flow>/points.json` with canonical `formal_cd` points.

**Step 5: Commit**

```bash
git add experiments/metrics.py experiments/utility.py experiments/orchestrator.py experiments/run_suite.py README.md tests/experiments/test_flows_and_seeds.py
git commit -m "docs: update formal cd commands and result presentation"
```

After the five commits, run the focused test commands above plus
`python -m pytest tests/baseline tests/experiments tests/item_credit -q` and
`git diff --check`. Do not stage or alter the user's pre-existing ADR and
`docs/update_0815_implementation.md` changes.
