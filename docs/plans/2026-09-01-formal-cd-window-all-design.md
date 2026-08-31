# `formal_cd` Window-All Experiment Design

**Status:** approved by the user on 2026-09-01.

## Goal

Replace `formal_cd`'s fixed parcel-count sampling with the complete eligible
parcel population in the original local-time window `[13:00, 14:00)`, and
interpret `ev_num` as the EV count for each Platform. Preserve the current
central Chengdu service-area reduction so formal runs remain bounded.

The historical `formal` name remains an alias of `formal_cd`. Other presets
retain their existing quota, sampling, time-mapping, and sweep contracts.

## Experiment contract

`formal_cd` supports `default`, `ev_num`, `capacity`, `platform_num`, and
`serving_range`. It no longer supports a `parcel_num` flow or override, and
`--experiment all` runs only those five flows for this preset.

Every supported flow uses the same eligible parcel union from the selected
dataset split. Eligibility means that the source record:

1. arrives in the half-open Asia/Shanghai window `[13:00, 14:00)`;
2. survives semantic and canonical deduplication;
3. lies in the existing centrally reduced service grid; and
4. satisfies the existing 1,000-metre map-match contract.

Arrival times remain their original seconds of day. The old full-day
reservoir followed by linear compression is not used for `formal_cd`.
Pickup deadlines remain fixed at 720 seconds, so the maximum simulation
horizon is 14:12.

## Data preparation and resolved points

The experiment description must distinguish a pre-data point specification
from a resolved runnable point. A `formal_cd` specification carries the
`window_all` workload policy without inventing a parcel quota. Canonical
preparation resolves it into actual per-Platform pickup and drop-off counts;
only resolved points may cross the point-worker boundary.

Canonical geometry keeps the current bounded-city contract: use the selected
split's full-day reference bounds and the configured
`station_bounds_inset_ratio=0.415` to construct the 10-by-10 Region/Station
grid. Parcel ingestion itself reads only `[13:00, 14:00)`. The manifest records
per source group, Platform, and parcel type:

- `raw_in_window`;
- `duplicate`;
- `outside_service_region`;
- `unmappable`; and
- `accepted`.

The counts must reconcile, accepted parcel IDs must be globally unique, and a
formal run with no accepted pickup fails before point processes start.

For `default`, `ev_num`, `capacity`, and `serving_range`, the four-Platform
parcel IDs and ownership are identical. The `platform_num` flow retains the
same global accepted union while changing ownership deterministically:

- two Platforms combine the four existing source groups;
- four Platforms retain the current P1--P4 source mapping; and
- 8, 12, or 16 Platforms split each source group among its modulo-four
  Platform family in stable ID order.

No parcel is duplicated or discarded during this redistribution. Parcel
membership and ownership are independent of `master_seed`; seeds remain for
algorithm randomness and EV initialization.

## EV semantics

For `formal_cd`, `ev_num` is the count assigned to every Platform. Existing
sweep values `(1000, 2000, 3000, 4000, 5000)` and the default `2000` remain
unchanged. Therefore:

```text
ev_counts_by_platform[Pi] = ev_num
ev_total = ev_num * platform_num
```

Other presets continue to interpret `ev_num` according to their current
federation-total contract.

## Results and plots

Resolved results, CSV, summary, preflight, and manifests record
`pickup_total`, `dropoff_total`, `parcel_total`, per-Platform counts,
`ev_num`, and `ev_total`. For compatibility, `parcel_num` remains an output
alias of the resolved `pickup_total`; it is not a formal input parameter.

The `formal_cd` parcel sweep and its comparison figures disappear. The EV
sweep x-axis is labelled `EVs per platform`. Default time plots use the real
13:00--14:00 clock and cover the possible deadline tail through 14:12, with
an adaptive roughly ten-minute tick interval.

Amount plots show each Platform and an explicitly labelled unweighted
`platform mean`. Rate plots distinguish that line from `ALL`, which is
computed from summed federation profits. Raw CSV values and faint raw points
remain authoritative; smoothing is presentation-only. OP, AR, BPT, and their
aggregation definitions do not change.

## Verification and documentation

Focused tests cover the preset-specific flow set, real half-open time-window
selection, audit reconciliation, seed-independent all-window membership,
central service-area filtering, deterministic Platform redistribution,
per-Platform EV counts, result fields, and plot labels. Existing tests retain
coverage for the unchanged quota presets; no Cartesian test matrix is added.

Update `.scratch/baseline-experiment-suite/spec.md`, README operator guidance,
and stale formal design statements so they no longer describe parcel-prefix
sampling, time compression, or federation-total EVs as the current
`formal_cd` contract.
