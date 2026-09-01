> **Superseded on 2026-09-01:** The current formal data-profile contract is in
> [`2026-09-01-formal-data-profiles-design.md`](2026-09-01-formal-data-profiles-design.md).
> This historical design is retained below for provenance.

# FLTA `formal_cainiao_long` Default Experiment Design

**Status:** approved by the user on 2026-08-29.

## Scope

Add one independent FLTA default experiment for the Chengdu process-backed
experiment suite. Its default point is 10,000 pickup parcels, 200 EVs, four
platforms, capacity 50, and a 4 km serving range. The parcel arrival window is
`[08:00, 22:00)` and the existing Cainiao fixed pickup deadline remains
`600 s`, so the simulation horizon ends at `22:10`.

Only the `flta` method is run by the documented command. Existing
`formal_cainiao`, `formal_cd`, and `formal` presets keep their current point
identity, time window, and output behavior.

## Architecture and data flow

Register a canonical `formal_cainiao_long` preset in `experiments/specs.py`.
It uses the existing Cainiao axis value sets so it remains a valid suite
preset, but its default point is the requested 10,000/200/4 workload and its
arrival window is 08:00–22:00. Register the preset with the run-suite and
preflight CLIs, process-worker canonical-preset validation, and the formal
canonical preparation station-grid guard. Existing generic point preparation
already derives the simulation end as `window_end + pickup_deadline` and will
be reused.

The existing `platform_timeseries.csv` remains the raw per-batch cumulative
series. A second artifact is derived from that same series after algorithm
execution, so the simulator and settlement ledger do not gain a second source
of truth. Default-point artifact writing is enabled for the existing process
and legacy orchestrator paths; non-default sweep comparison plots remain
unchanged.

## Interval metrics and artifacts

Use the fixed two-minute reporting interval (`120 s`). For each platform,
select each two-minute window endpoint from the cumulative samples and take
the difference from the preceding endpoint:

```text
op = local_profit + origin_cross_profit + serving_cross_profit
origin_op = op - serving_cross_profit
         = local_profit + origin_cross_profit
local_profit_rate = local_profit / op
origin_cross_profit_rate = origin_cross_profit / op
serving_cross_profit_rate = serving_cross_profit / op
```

When `op == 0`, each rate is `0`. For the `ALL` row, sum the three profit
components across platforms first and then calculate the rates; do not average
platform rates. The interval artifact includes the simulation deadline tail
from 22:00 to 22:10, with explicit interval start/end columns so it is
distinguishable from the main arrival window.

Each available default algorithm writes `profit_timeseries.csv` with one row
per platform and interval, including `P1`–`P4` and `ALL`, the interval bounds,
the three component profits, `op`, `origin_op`, and the three rates. Existing
raw metrics and cumulative CSV fields are preserved.

The existing `platform_total_profit.png` continues to represent OP per
two-minute interval. Add `platform_origin_op.png` and
`platform_profit_rates.png`; the latter has one subplot for each of the three
profit rates and follows the existing platform/average plotting style.

## Testing and verification

Test the public seams rather than private simulator internals:

1. Build the new default point and verify its workload, window, and deadline;
   verify the runner maps it to an 08:00 start and 22:10 simulation end.
2. Pass a small fixed cumulative metric result through the artifact writer and
   verify two-minute deltas, `op`, `origin_op`, component rates, and the
   sum-before-division `ALL` row in `profit_timeseries.csv`.
3. Verify the CLI accepts the new preset and default/FLTA method selection,
   and that default artifact writing records the new CSV and PNG paths.
4. Run the focused experiment tests, then the repository's relevant test
   collection and compile/lint checks for changed Python files.

The formal run is intentionally not part of pytest. It is launched only after
preflight with the explicitly selected weights-only checkpoint:

```bash
python -m experiments.preflight \
  --preset formal_cainiao_long \
  --experiment default \
  --dataset-split test \
  --output-dir output/baseline-experiments/formal-cainiao-long-default

python -m experiments.run_suite \
  --preset formal_cainiao_long \
  --experiment default \
  --methods flta \
  --dataset-split test \
  --output-dir output/baseline-experiments/formal-cainiao-long-default \
  --max-workers 1 \
  --flta-max-workers 1 \
  --checkpoint model/flta-episode-000200.pt \
  --no-progress
```

The point directory is
`formal_cainiao_long-default-default/flta/` below the output root. The
preflight and run share the output directory so the run can reuse the
canonical cache.
