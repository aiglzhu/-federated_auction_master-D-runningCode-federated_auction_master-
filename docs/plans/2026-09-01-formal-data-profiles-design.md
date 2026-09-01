# Formal Chengdu and Cainiao Data Profiles Design

**Status:** approved by the user on 2026-09-01.

## Goal

Make both formal presets run complete, bounded, real-time parcel windows without
fixed parcel-count sampling:

- `formal_cd`: one Chengdu day per Platform, 2016-11-21 through 2016-11-24,
  `[13:00,14:00)` Asia/Shanghai;
- `formal_cainiao`: one Shanghai LaDe day per Platform, 2026-06-19,
  2026-06-21, 2026-06-25, and 2026-06-26, `[09:00,10:00)` Asia/Shanghai.

Keep the deliberately reduced central service area for runtime control, even
when it excludes otherwise valid parcels. Interpret `ev_num` as EVs per
Platform in both presets. Remove the obsolete `formal_cainiao_long` preset.

## Preset-owned data profiles

Formal data selection and road preparation are explicit preset-owned profiles,
not preset-name conditionals scattered through the runner.

| Preset | Profile | Split | P1--P4 source dates | Window | Deadline | Bounds inset | Road parser |
|---|---|---|---|---|---:|---:|---|
| `formal_cd` | `chengdu_formal` | test only | 2016-11-21, 22, 23, 24 | `[13:00,14:00)` | 720 s | 0.415 | `legacy-chengdu-v1` |
| `formal_cainiao` | `shanghai_cainiao` | test only | 2026-06-19, 21, 25, 26 | `[09:00,10:00)` | 600 s | 0.275 | `osm-shanghai-v1` |

Both profiles reject `train` and `validation` before canonical preparation.
The historical `formal` alias remains an alias of `formal_cd`.

The four source groups are stable. With two Platforms, groups are combined
without loss; with four they map directly to P1--P4; with 8, 12, or 16 they
are divided in stable parcel-ID order among the matching modulo-four Platform
family. Platform-count sweeps preserve the accepted parcel union exactly.

## Window-all experiment contract

Both formal presets support only `default`, `ev_num`, `capacity`,
`platform_num`, and `serving_range`. Neither accepts a `parcel_num` flow or a
parcel quota override. Every point uses all parcels that survive the profile's
half-open local-time window, deduplication, central service-grid test, and
1,000-metre map-match contract. Original arrival seconds are retained; no
full-day reservoir, prefix sampling, or time compression is permitted.

`ev_num` is the requested count for every Platform:

```text
ev_counts_by_platform[Pi] = ev_num
ev_total = ev_num * platform_num
```

`formal_cd` retains its current formal axes and defaults, apart from the new
one-day source mapping. `formal_cainiao` uses:

- EVs per Platform: 100, 150, 200, 300, 500; default 200;
- capacity: 20, 30, 50, 80, 100; default 50;
- Platform count: 2, 4, 8, 12, 16; default 4;
- serving range: 1, 2, 4, 8, 10 km; default 4 km.

The `formal_cainiao_long` preset, CLI choice, tests, and documentation are
deleted rather than retained as an alias.

## LaDe Shanghai conversion

A committed deterministic conversion script reads:

- `dataset/LaDe/Shanghai/pickup/pickup_sh.csv`;
- `dataset/LaDe/Shanghai/delivery/delivery_sh.csv`.

It selects raw `ds` values 2026-06-19, 21, 25, and 26 and writes full-day
merged parcel-v2 files under `dataset/LaDe/Shanghai/parcel_v2/`:

```text
order_20260619
order_20260621
order_20260625
order_20260626
metadata.json
```

Generated parcel files remain local dataset artifacts and are not committed.
The script and conversion rules are committed. The metadata records input
identities, row counts, conversion seed, schema/version, reference year 2026,
and timezone Asia/Shanghai.

Pickup rows use `pickup_time`, tag `0`, and the pickup point for both endpoint
coordinate pairs. Delivery rows use `delivery_time`, tag `1`, and the delivery
point for both pairs. Runtime consumes only the endpoint relevant to the tag.
For both, `start_epoch_s == end_epoch_s == event time`. A raw service timestamp
may have a calendar date different from `ds`; `ds` selects the source day and
time-of-day selects the experiment window, while metadata audits the mismatch.

Pickup fare is a deterministic integer in `[10,15]`, delivery fare is zero,
and capacity is a deterministic integer in `[2,10]`. Pickup and delivery IDs
use distinct typed namespaces so raw-ID overlap cannot collide. Coordinates
are WGS84 / EPSG:4326 and must not receive Chengdu's GCJ transform.

## Shanghai road artifact

`formal_cainiao` reads
`dataset/LaDe/Shanghai/roadnetwork/osm_shanghai_drive.graphml`. The local file
is the authoritative source; downloading another graph is only a recovery path
if that file is absent or invalid.

The `osm-shanghai-v1` parser converts node `x`/`y` and edge `length` values to
floats, normalizes `length` to `length_m`, removes self-loops, collapses
parallel and reverse pairs by retaining the shortest length, converts to a
true undirected `networkx.Graph`, and retains its largest connected component.
It produces the same immutable road-artifact interface consumed by the Chengdu
runtime but has a separate parser and artifact fingerprint.

The central Region/Station grid is derived from the selected Shanghai
profile's full-day data bounds and inset by 0.275 on each side. The 10-by-10
grid and station map matching otherwise follow the Chengdu formal contract.
This deliberately trades coverage for bounded runtime.

For the approved four dates and `[09:00,10:00)` window, the design-time audit
at inset 0.275 found 4,486 accepted pickups and 676 accepted deliveries
(5,162 total), allocated for four Platforms as:

| Platform/date | Pickup | Delivery | Total |
|---|---:|---:|---:|
| P1 / 2026-06-19 | 984 | 141 | 1,125 |
| P2 / 2026-06-21 | 1,139 | 75 | 1,214 |
| P3 / 2026-06-25 | 1,170 | 220 | 1,390 |
| P4 / 2026-06-26 | 1,193 | 240 | 1,433 |

These figures are verification expectations, not hard-coded quotas. Runtime
manifests remain authoritative and must reconcile raw-in-window, duplicate,
outside-service-region, unmappable, and accepted counts.

## Pipeline and output

Canonical preparation resolves a profile-aware `window_all` point before it
crosses the point-worker boundary. Manifests and cache identities include the
profile, source files/dates, timezone, conversion schema, coordinate system,
window, deadline, bounds inset, road parser, road input identity, allocation
version, and audits. Old Chengdu/Cainiao caches therefore miss cleanly.

Result JSON/CSV and preflight continue to expose resolved `pickup_total`,
`dropoff_total`, `parcel_total`, per-Platform counts, `ev_num`, and `ev_total`.
The compatibility `parcel_num` output is the resolved pickup total only; it is
not an input axis. Plotting exposes no parcel-count experiment, labels the EV
axis `EVs per platform`, uses the true preset clock (including its deadline
tail), and preserves the existing `ALL` versus unweighted `platform mean`
definitions.

## Verification boundary

Focused TDD covers conversion schema/determinism/audits, Shanghai graph
normalization, profile dispatch, test-only validation, one-day mappings,
window-all allocation conservation, per-Platform EV semantics, removal of the
long preset, and plotting/documentation changes. One real-data conversion and
preflight verifies the expected accepted counts and local generated artifacts.
The existing focused experiment suite is run once at the end; no redundant
Cartesian test matrix or full training experiment is added.
