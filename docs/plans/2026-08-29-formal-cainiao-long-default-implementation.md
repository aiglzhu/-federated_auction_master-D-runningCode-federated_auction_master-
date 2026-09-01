> **Superseded on 2026-09-01:** The current formal data-profile contract is in
> [`2026-09-01-formal-data-profiles-design.md`](2026-09-01-formal-data-profiles-design.md).
> This historical implementation plan is retained below for provenance.

# FLTA `formal_cainiao_long` Default Experiment Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add an independent 08:00–22:00 FLTA default experiment for 10,000 pickup parcels, 200 EVs, and four platforms, with two-minute OP/origin-OP/profit-rate artifacts.

**Architecture:** Register a new canonical suite preset and reuse the existing process-backed FLTA runner, canonical context, and settlement ledger. Derive a second two-minute report from the existing cumulative platform samples, leaving the raw per-batch CSV and numeric result protocol unchanged. Enable the existing default-point platform artifact hook and add the requested origin-OP/rate outputs.

**Tech Stack:** Python 3.11+, dataclasses, CSV/JSON, Matplotlib, existing canonical process runner, pytest, `python -m experiments.preflight`, and `python -m experiments.run_suite`.

---

### Task 1: Register the long-window canonical preset

**Files:**
- Modify: `experiments/specs.py` (`_AXIS_VALUES`, `PRESETS`)
- Modify: `experiments/run_suite.py` (`--preset` choices)
- Modify: `experiments/preflight.py` (`--preset` choices)
- Modify: `experiments/process_orchestrator.py` (`_CANONICAL_PROCESS_PRESETS`)
- Modify: `experiments/point_worker.py` (`_CANONICAL_PROCESS_PRESETS`, request validation)
- Modify: `env/Preparation.py` (formal canonical station-grid guard)
- Test: `tests/experiments/test_suite.py`
- Test: `tests/experiments/test_flows_and_seeds.py`
- Test: `tests/experiments/test_preflight.py`
- Test: `tests/experiments/test_point_process.py`

**Step 1: Write the failing preset and CLI tests**

Add assertions that `build_sweep_points(preset="formal_cainiao_long", axis="default")` returns one point with:

```text
parcel_num = 10000
ev_num = 200
platform_num = 4
capacity = 50
serving_range_km = 4.0
window_start_s = 08:00
window_end_s = 22:00
pickup_deadline_s = 600
```

Add a CLI dry-run assertion for the new preset and a preflight parser assertion. Add a worker request test showing the new formal preset requires canonical fingerprints.

**Step 2: Run the focused tests to verify RED**

Run:

```bash
python -m pytest tests/experiments/test_suite.py tests/experiments/test_flows_and_seeds.py tests/experiments/test_preflight.py tests/experiments/test_point_process.py -q
```

Expected: FAIL because `formal_cainiao_long` is not a recognized preset and is absent from the process/canonical allow-lists.

**Step 3: Implement the minimum registration**

Add `formal_cainiao_long` with the existing Cainiao axis values, requested default values, the `[08:00, 22:00)` arrival window, and `pickup_deadline_s=600`. Add the name to each explicit CLI/process/preparation allow-list. Do not change the existing Cainiao preset or generic `_config_for_point` deadline/horizon logic.

**Step 4: Run the focused tests to verify GREEN**

Run the same pytest command. Expected: PASS, including the existing formal and alias tests.

**Step 5: Commit**

```bash
git add experiments/specs.py experiments/run_suite.py experiments/preflight.py experiments/process_orchestrator.py experiments/point_worker.py env/Preparation.py tests/experiments/test_suite.py tests/experiments/test_flows_and_seeds.py tests/experiments/test_preflight.py tests/experiments/test_point_process.py
git commit -m "feat(experiments): add long-window Cainiao preset"
```

### Task 2: Add the two-minute profit data contract

**Files:**
- Modify: `arguments.py` (fixed `PROFIT_INTERVAL_S=120` setting)
- Modify: `experiments/utility.py` (interval derivation and CSV writer)
- Test: `tests/experiments/test_flows_and_seeds.py`

**Step 1: Write the failing artifact test**

Create a two-platform cumulative `AggregatedAlgorithmResult` with literal endpoints at 2-minute boundaries. Pass it to the new `write_profit_timeseries_csv` seam and assert that each platform gets interval deltas and that an `ALL` row sums components before computing rates. Assert one zero-OP row produces three zero rates.

For the first interval use independent expected values such as:

```text
P1: local=6, origin_cross=2, serving=2, op=10, origin_op=8
P2: local=4, origin_cross=1, serving=1, op=6, origin_op=5
ALL: local=10, origin_cross=3, serving=3, op=16, origin_op=13
ALL rates: 10/16, 3/16, 3/16
```

**Step 2: Run the focused test to verify RED**

Run:

```bash
python -m pytest tests/experiments/test_flows_and_seeds.py -k profit_timeseries -q
```

Expected: FAIL because the interval CSV seam and requested fields do not exist.

**Step 3: Implement the minimal interval projection**

Keep `platform_timeseries.csv` unchanged. Add the fixed 120-second setting and derive each interval from the existing six 20-second cumulative samples, taking the last endpoint and subtracting the prior cumulative component. Write `interval_start_s`, `interval_end_s`, component profits, `op`, `origin_op`, and the three component/op rates for each platform and `ALL`. Use zero when `op` is zero and calculate `ALL` rates after aggregation.

**Step 4: Run the focused test to verify GREEN**

Run the same pytest command. Expected: PASS with exact CSV values and no change to existing raw-series tests.

**Step 5: Commit**

```bash
git add arguments.py experiments/utility.py tests/experiments/test_flows_and_seeds.py
git commit -m "feat(metrics): write two-minute profit rates"
```

### Task 3: Add origin-OP/rate plots and default artifact wiring

**Files:**
- Modify: `experiments/utility.py` (`plot_platform_series`, new rate plot, `write_algorithm_artifacts`)
- Modify: `experiments/orchestrator.py` (default-point platform plots)
- Modify: `experiments/process_orchestrator.py` (default-point platform plots)
- Test: `tests/experiments/test_flows_and_seeds.py`
- Test: `tests/experiments/test_suite.py`

**Step 1: Write the failing plot/output assertions**

Extend the fixed result artifact test to require `profit_timeseries.csv`, `platform_origin_op.png`, and `platform_profit_rates.png`. Assert the rate figure has three axes and the requested rate titles. Add a default-point orchestration assertion that the FLTA method artifact map contains the new CSV and PNG paths.

**Step 2: Run the focused tests to verify RED**

Run:

```bash
python -m pytest tests/experiments/test_flows_and_seeds.py tests/experiments/test_suite.py -k 'platform_plot or orchestrator_prepares_once' -q
```

Expected: FAIL because the writer only emits the four existing component plots and default single-point paths do not request platform plots.

**Step 3: Implement the minimal plotting changes**

Allow `plot_platform_series` to derive cumulative origin OP as `total_profit - serving_cross_profit`. Add a three-subplot rate figure using the same P1–P4/average plotting style. When platform plots are enabled, write the interval CSV, origin-OP figure, and rate figure in addition to the existing artifacts. Enable `include_platform_plots` for default points in both orchestrator output paths; leave non-default sweep comparison figures unchanged.

**Step 4: Run the focused tests to verify GREEN**

Run the same pytest command. Expected: PASS, with the existing four plots preserved and the new artifacts recorded in the summary artifact map.

**Step 5: Commit**

```bash
git add experiments/utility.py experiments/orchestrator.py experiments/process_orchestrator.py tests/experiments/test_flows_and_seeds.py tests/experiments/test_suite.py
git commit -m "feat(metrics): plot default origin profit rates"
```

### Task 4: Document the preset and verify the runnable command

**Files:**
- Modify: `README.md` (preset table, output contract, preflight/run commands)

**Step 1: Update the documentation**

Document `formal_cainiao_long`, its 10,000/200/4 default, `[08:00,22:00)` arrival window, 22:10 deadline horizon, two-minute artifacts, and the exact FLTA-only command using `model/flta-episode-000200.pt`.

**Step 2: Run the dry-run verification**

Run:

```bash
python -m experiments.run_suite --preset formal_cainiao_long --experiment default --methods flta --output-dir /tmp/formal-cainiao-long-dry-run --dry-run
```

Expected: exit code 0 and `points.json` containing the requested one point.

**Step 3: Run the relevant test collection and static checks**

Run:

```bash
python -m pytest tests/experiments -q
python -m compileall -q arguments.py experiments env/Preparation.py
```

Expected: all collected experiment tests pass and compileall exits 0. If a configured lint command is available, run it only on changed Python files.

**Step 4: Commit the documentation**

```bash
git add README.md
git commit -m "docs: document long-window FLTA default run"
```

**Step 5: Hand off the formal execution commands**

Provide the preflight command followed by the FLTA-only run command. Explain that preflight and run should share the output directory for canonical-cache reuse, and point to `<output-dir>/formal_cainiao_long-default-default/flta/` for `profit_timeseries.csv`, `metrics.json`, and PNG artifacts.
