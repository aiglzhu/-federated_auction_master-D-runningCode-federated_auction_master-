# Baseline Experiment Suite

Status: reviewed

## Goal

Implement the six baseline methods on the authoritative federated logistics
environment. Every method reuses the same clock, Batch barrier, route
planning, lifecycle, settlement ledger, and OP/AR/BPT accounting. A baseline
may replace only its local policy/matcher and its explicitly declared
cross-platform strategy.

## Shared data and formal lifecycle

- Chengdu uses the existing `map_ChengDu` road graph and fixed 100-cell
  Region/Station layout. Small and other fixed-quota presets keep their
  historical bounds filtering, federation-wide `parcel_num`/`ev_num`, and
  deterministic drop-off rounding of `3/7 * parcel_num`.
- One point is prepared once. Every method receives the same prepared data and
  point seed through a fresh equivalent environment instance.
- `formal_cd` reads the selected split using real `Asia/Shanghai` local time in
  the half-open demand window `[13:00, 14:00)`. Its pickup deadline tail ends
  at `14:12`; stop early when all pickups are `ASSIGNED` or `EXPIRED`.
- The formal window loader reads every schema-valid pickup/drop-off in that
  selected split window, then globally deduplicates semantic/canonical IDs.
  A pickup or drop-off is accepted only inside the central `0.415` inset of
  the fixed legacy Station service area and when it map-matches within `1000 m`.
  There is no `parcel_num` flow or override, fixed `3:7` workload ratio,
  reservoir, or random order sampling. The central map crop intentionally
  excludes rows for speed; raw, duplicate, service-area, map-match, and
  accepted counts are retained in the audit.
- `formal_cd` has exactly five flows: `default`, `ev_num`, `capacity`,
  `platform_num`, and `serving_range`, for 21 points in `all` (one default plus
  four five-point sweeps). `ev_num` is the EV count per platform, so the
  federation total is `ev_num * platform_num`.
- Formal source ownership preserves the complete accepted-order union. With
  two platforms, group 1+3 goes to P1 and group 2+4 to P2; four platforms keep
  P1--P4. At 8/12/16 platforms, each modulo-4 source family is assigned by
  stable canonical-ID round-robin with no duplicate order.
- `formal_cd` reports actual pickup/drop-off totals, per-platform counts,
  source mappings, fingerprints, and the typed window audit. `formal` is only
  a compatibility alias and resolves to `formal_cd`.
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
- **AR:** unique pickup transitions into `LOCAL_COMMITTED` or
  `CROSS_COMMITTED`, divided by the actual accepted pickup total in the
  selected demand window (`[13:00, 14:00)` for `formal_cd`).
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
  Multi-seed metadata contains the mean and `1.96 * sample_std / sqrt(n)` 95%
  CI for OP/AR/BPT; a single seed has no CI metadata or band.
- Cumulative matched/AR inputs must be naturally non-decreasing. A decrease or
  an invalid matched-above-total value is an explicit error, never a clamp or
  repair. AR need not be monotone across different sweep axes.

## Verification scope

Keep tests focused on method contracts, shared point/seed behavior, metric
accounting, checkpoint availability, raw-output preservation, cumulative
validation, and one small end-to-end flow. Do not add Cartesian tests for every
method, metric, or sweep axis.
