# Formal Cainiao Preset Design

## Goal

Add a canonical `formal_cainiao` experiment preset that uses the existing
Chengdu experiment pipeline with a smaller parcel/EV scale, a 13:00-14:00
demand window, and a fixed 600-second pickup deadline.

## Preset contract

`formal_cainiao` is an independent preset identity, not an alias of
`formal_cd`.

- `parcel_num`: 500, 1,000, 2,000, 5,000, 10,000; default 2,000.
- `ev_num`: 50, 100, 200, 500, 1,000; default 200.
- Demand window: `[13:00, 14:00)`.
- Fixed pickup deadline: 600 seconds after parcel arrival.
- Simulation horizon: 14:10.
- `capacity`, `platform_num`, and `serving_range` sweep values and defaults are
  identical to `formal_cd`.

The deadline belongs to the preset contract. `PresetSpec` supplies it to the
existing `ParcelConfig.pickup_deadline_min_s` and
`ParcelConfig.pickup_deadline_max_s` fields. The runner and canonical context
must read the preset value; neither may select 600 or 720 by preset-name
branches.

## Pipeline integration

The preset uses the same Chengdu source mappings, road graph, canonical prefix
selection, preflight, process orchestration, algorithms, metrics, and plotting
flows as `formal_cd`. It has its own preset name in point IDs, derived seeds,
cache paths, manifests, and output directories.

The built-in CLI and process-preset allowlists accept `formal_cainiao`.
Pickup-terminal stopping and required canonical artifacts apply exactly as they
do for `formal_cd`.

## Verification

Tests will establish:

- exact sweep values, defaults, time window, and inherited formal axes;
- fixed 600-second runner deadline and 14:10 simulation horizon;
- CLI dry-run output and canonical preset identity;
- canonical context manifests and materialized pickup deadlines use 600;
- existing `formal_cd` remains fixed at 720 seconds;
- the focused experiment test suite passes.
