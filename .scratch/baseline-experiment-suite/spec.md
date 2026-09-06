# Baseline Experiment Suite

Status: reviewed

## Goal

Implement the six baseline methods on the authoritative federated logistics
environment. Every method reuses the same clock, Batch barrier, route
planning, lifecycle, settlement ledger, and OP/AR/BPT accounting. A baseline
may replace only its local policy/matcher and its explicitly declared
cross-platform strategy.

## Shared data and formal lifecycle

- Formal Chengdu uses `map_ChengDu`; Cainiao uses the Shanghai OSM drive graph;
  both retain the fixed 100-cell Region/Station layout. Small and other
  fixed-quota presets keep their
  historical bounds filtering, federation-wide `parcel_num`/`ev_num`, and
  deterministic drop-off rounding of `3/7 * parcel_num`.
- One point is prepared once. Every method receives the same prepared data and
  point seed through a fresh equivalent environment instance.
- `formal_cd` reads test data using real `Asia/Shanghai` local time in the
  half-open window `[13:00, 14:00)` with a `720 s` pickup deadline tail to
  `14:12`. `formal_cainiao` reads test data in `[09:00, 10:00)` with a
  `600 s` tail to `10:10`; its source dates are 2026-06-19, 21, 25, and 26.
  The Chengdu source dates are 2016-11-21, 22, 23, and 24.
- Chengdu converts GCJ-02 to WGS84 for the legacy parser; Cainiao is WGS84
  `EPSG:4326` identity. For `formal_cd` `default`, `ev_num`, `capacity`, and
  `serving_range`, P1--P4 use the complete Chengdu source dates 2016-11-21
  through 2016-11-24, with stable modulo-4 family assignment for larger
  platform counts. For `platform_num`, P1--P16 instead use independent
  one-day sources `order_20161101` through `order_20161116`; the maximum
  16-platform point therefore consumes 16 distinct days, with actual
  pickup/drop-off counts retained per platform.
- Both formal profiles are test-only, window-all workloads. They read all
  schema-valid records in the selected window, globally deduplicate
  semantic/canonical IDs, and accept points only inside the profile's central
  service inset (`0.415` for Chengdu, `0.275` for Cainiao) with map matching
  within `1000 m`. Raw, duplicate, service-area, map-match, and accepted
  counts are retained in the typed `window_audit`; there is no parcel sampling,
  `parcel_num` flow, quota override, fixed `3:7` ratio, or random order sample.
- Both formal profiles have exactly five flows: `default`, `ev_num`,
  `capacity`, `platform_num`, and `serving_range`, for 21 points in `all`.
  `ev_num` is per platform, so federation EVs equal `ev_num * platform_num`.
  Defaults are Chengdu 300 EV/platform, capacity 30, four platforms, 4 km;
  Cainiao 100 EV/platform, capacity 50, four platforms, 4 km.
- Axis values are Chengdu `ev_num` 100/200/300/400/500, capacity
  10/20/30/40/50, platforms 2/4/8/12/16, range 2/3/4/5/6; Cainiao uses
  `ev_num` 20/50/100/200/300 and range 1/2/4/8/10, with its existing
  capacity 20/30/50/80/100 and platform axes. The default values above are
  selected from these lists.
- Formal source ownership preserves the complete accepted-order union for the
  baseline four-day context. The `platform_num` Chengdu context uses direct
  one-day ownership instead: P1 gets 2016-11-01, P2 gets 2016-11-02, and so
  on through P16/2016-11-16, with no modulo rotation or cross-platform
  duplicate order.
- Formal outputs report actual pickup/drop-off/parcel totals, per-platform
  counts, source mappings, fingerprints, and the typed window audit. `parcel_num`
  is only a compatibility field equal to actual accepted pickups. Runtime
  preflight manifests, not design-time estimates, are authoritative. `formal`
  resolves to `formal_cd`.
- Small axes and defaults are likewise sourced from `experiments/specs.py`,
  not duplicated in this document.

## Methods and cross-pool state

The lifecycle is `local success -> ASSIGNED`, LocalSum local failure -> local
`WAIT`, and every other released order -> persistent `CROSS_POOL`. A released
order never returns to local policy. Each Cross Pool order attempts at most one
EV per Batch. A failed attempt remains in the pool, creates no payment, and is
retried in a later Batch until assignment or deadline expiry; there is no
same-Batch fallback EV.

- **LocalSum:** deadline-ordered greedy local insertion. A failed local order
  remains in the local WAIT queue and never enters Cross Pool.
- **ImpGTA:** samples future real orders with `future_accuracy`, applies
  bounded zero-mean `future_noise_ratio` noise and `future_weight` over the
  `future_horizon_s` window, then applies the reference capacity/fare gate.
  Cross selection draws one opaque EV uniformly from the global federation
  pool of same-Region, non-origin EVs per order and Batch.
- **MRA:** reference repeated minimum-bid local matching. Its cross phase uses
  the same global same-Region, non-origin opaque-EV one-draw strategy as
  ImpGTA.
- **rl-capa:** non-RL CAPA with the CAPA Eq.6 capacity/detour utility and a
  dynamic threshold. Its cross phase uses the non-federated EV auction path;
  no federated/RL policy is used for this baseline.
- **Fed-LTD:** per-platform Batch KM/Hungarian local matching. Unassigned
  orders and unused EVs become the residual candidate pool; one same-Region
  residual EV is drawn per order and Batch.
- **FLTA:** online inference from an explicitly supplied validated checkpoint,
  weights-only, with no training or exploration. No checkpoint, missing
  checkpoint, or incompatible checkpoint yields `unavailable`; the repository
  model `model/flta-episode-000350.pt` is never selected implicitly.

Non-auction random cross methods use `payment = sharing_rate * fare`, with the
current default `sharing_rate=0.3`.

## Metrics and artifacts

- **OP:** authoritative ledger sum of LOCAL `fare-cost`, origin CROSS
  `fare-payment`, and serving CROSS `payment-cost`.
- **avg_op:** arithmetic mean of platform OP, computed as
  `overall_profit / platform_count`; it is the comparison metric for the
  formal Chengdu sweep.
- **AR:** unique pickup transitions into `LOCAL_COMMITTED` or
  `CROSS_COMMITTED`, divided by the actual accepted pickup total in the
  selected demand window; the profile's runtime manifest is authoritative.
- **BPT:** non-empty platform local decision plus final route matching time;
  candidate publication, random choice, auction/payment, UI refresh, and plot
  time are excluded. Preserve mean, sum, median, p95, and count.
- `summary.json` and `metrics.csv` hold point-level status and metrics.
  `raw/seed-<seed>/<point>/<method>/` preserves each seed's original
  `metrics.json` and `platform_timeseries.csv`. Multi-seed results are under
  `aggregate/<point>/<method>/`; sweep OP/AR/BPT PNGs are under the aggregate
  output root. Unavailable FLTA retains status/reason only, with empty numeric
  CSV fields and no curve.
- Raw CSV values are never smoothed or rewritten. Platform and sweep plots
  retain faint raw lines/markers. With at least three ordered distinct x
  points, SciPy PCHIP is used only for display and passes through the raw
  endpoints; fewer points or missing SciPy falls back to a straight line.
  Formal sweep plots label EV x-values as `EVs per platform`, use clocks
  `13:00–14:12` (Chengdu) and `09:00–10:10` (Cainiao) with roughly 10-minute
  ticks, and do not emit parcel-count figures. `ALL` is the federation
  aggregate while `platform mean` is the unweighted platform mean.
  Multi-seed metadata contains the mean and `1.96 * sample_std / sqrt(n)` 95%
  CI for OP/AR/BPT; a single seed has no CI metadata or band.
- The `formal_cd` default flow runs `localsum` and `flta` when methods are not
  explicitly supplied. Its profit artifacts aggregate every three Batches
  (60 seconds), retain federation `ALL` totals, and add `AVG` rows plus an
  `avg_op_timeseries.png` curve for average platform profit.
- Cumulative matched/AR inputs must be naturally non-decreasing. A decrease or
  an invalid matched-above-total value is an explicit error, never a clamp or
  repair. AR need not be monotone across different sweep axes.

## Verification scope

Keep tests focused on method contracts, shared point/seed behavior, metric
accounting, checkpoint availability, raw-output preservation, cumulative
validation, and one small end-to-end flow. Do not add Cartesian tests for every
method, metric, or sweep axis.
