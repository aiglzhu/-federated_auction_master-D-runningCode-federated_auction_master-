# Baseline Experiment Suite

Status: ready-for-agent

## Goal

Implement LocalSum, CAPA (published as `rl-capa`), MRA, ImpGTA,
Fed-LTD, and FLTA evaluation on the existing federated logistics
environment.  Every method must reuse the same environment clock, route
planning, lifecycle, settlement, and economic-profit ledger.  A baseline may
replace only its parcel decisions, local matching, and cross-platform
selection mechanism.

## Chengdu data contract

- Keep the existing Chengdu road graph parser and the fixed legacy 10x10
  Region/Station grid derived from `order_20161101` with the existing inset.
- Reject orders outside the fixed Region bounds before sampling.
- Small runs default to 08:00-09:00. Formal runs default to 08:00-22:00.
- Platforms reuse the four source pools by modulo-four identity:
  P1/P5/P9/P13, P2/P6/P10/P14, P3/P7/P11/P15, and
  P4/P8/P12/P16.
- Platforms in the same source-pool group load mutually exclusive orders.
  Do not hash-partition files. Use one seeded reservoir shuffle and round-robin
  quota filling with a shared used-order set.
- `parcel_num` is the federation-wide pickup total and `ev_num` is the
  federation-wide EV total; each is distributed as evenly as possible over
  platforms. Dropoff parcels are additional and total
  `3/7 * parcel_num` (deterministically rounded when needed).
- Prepare a point once. Every algorithm at that point receives identical
  prepared data and the same seed through a fresh environment instance.

## Algorithms

- **LocalSum:** one greedy local pass over the Batch. Unmatched parcels are
  released. Cross selection chooses the non-origin platform with the most
  available EVs in the parcel Region. Ties are seeded.
- **rl-capa:** use non-RL CAPA. Its online historical threshold controls the
  LOCAL and RELEASE pools; unmatched local-pool parcels are released. The
  cross phase uses the existing private reverse-Vickrey auction without FL.
  CAPA selection utility uses local plus release utility, excluding serving
  utility.
- **MRA:** local repeated bipartite mutual-minimum-bid matching from the
  reference implementation. Unmatched parcels use the LocalSum cross phase.
- **ImpGTA:** restore the reference future-window dispatch gate without a
  prediction network. It may read future true own-platform orders, retain
  them with prediction accuracy 0.8, add seeded zero-mean clipped noise with
  ratio 0.1, and weight the forecast by 0.8 over a 300-second horizon.
  Unmatched parcels use the LocalSum cross phase.
- **Fed-LTD:** run KM/Hungarian per platform Batch with local-net-utility edge
  weights. Unmatched tasks and unused EVs form a residual sharing pool.
  Cross candidates require only that an available EV and parcel share a
  Region. Randomly select the first opaque EV from a seeded permutation;
  unified settlement privately validates the exact route. Failure is a
  no-trade for the Batch.
- **FLTA:** copy the selected episode-350 checkpoint from
  `output/v4_chengdu_4platform_10ev_300parcel_deadline720_ep500` into
  `model/`, with provenance. Load network weights only. P5/P9/P13 reuse P1,
  P6/P10/P14 reuse P2, P7/P11/P15 reuse P3, and P8/P12/P16 reuse P4.
- Non-auction cross phases use `payment = sharing_rate * fare`, with default
  sharing rate 0.3. A candidate whose exact travel cost exceeds payment does
  not trade and remains in the Cross Pool.

## Experiments

- Small test points:
  - `ev_num`: 5, 10, 15, 20, 30
  - `parcel_num`: 100, 200, 300, 400, 500
  - `capacity`: 10, 20, 30, 40, 50
  - `platform_num`: 2, 3, 4
  - `serving_range`: 0.5, 1.0, 1.5, 2.0, 2.5 km
- Formal reference points:
  - `parcel_num`: 5000, 20000, 50000, 100000, 200000
  - `ev_num`: 1000, 2000, 3000, 4000, 5000
  - `capacity`: 25, 50, 75, 100, 125
  - `platform_num`: 2, 4, 8, 12, 16
  - `serving_range`: 0.5, 1.0, 1.5, 2.0, 2.5 km
- The sixth experiment is the default-point six-algorithm comparison.
- Formal default: 50,000 pickup parcels, 3,000 EVs, 4 platforms,
  capacity 50, range 1 km, deadline 720 seconds, and the environment's common
  20-second Batch.
- Formal runs default to one parameterized seed. Additional seeds are opt-in.
- Parallelize sweep points conservatively. Run algorithms sequentially within
  a point; serialize CUDA FLTA work. Display Rich progress.

## Metrics and artifacts

- OP is the authoritative environment-ledger total:
  LOCAL `fare-cost`, cross origin `fare-payment`, cross serving
  `payment-cost`.
- AR is committed local plus cross assignments divided by all pickup orders.
- BPT measures each platform's local decision and LocalMatcher planning wall
  time for non-empty Batches. Plot mean milliseconds per platform-Batch and
  preserve sum, median, p95, and count in CSV/JSON.
- Each sweep writes one three-panel OP/AR/BPT comparison figure plus normalized
  CSV/JSON.
- Each algorithm and sweep point writes one cross-seed aggregate platform
  time-series figure for total, local, origin-cross, and serving-cross
  cumulative profit. Per-seed time series remain in CSV.

## Verification

- Keep tests focused: policy/matcher contract tests, shared-seed/data equality,
  metric accounting, checkpoint weight extraction/loading, and one small
  end-to-end Chengdu run covering all algorithms.
- Review the final working diff against starting commit `7dcdb73` on separate
  Standards and Spec axes.
