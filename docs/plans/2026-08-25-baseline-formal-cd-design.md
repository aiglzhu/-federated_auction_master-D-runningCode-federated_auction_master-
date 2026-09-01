# Baseline and `formal_cd` correction design

> **Superseded for formal_cd workload/data semantics by docs/plans/2026-09-01-formal-cd-window-all-design.md; other baseline decisions remain historical/current as applicable.**

**Status:** approved by the user on 2026-08-25.

## Scope

The comparison suite keeps one authoritative `Environment`, clock, route
planner, lifecycle, settlement ledger, and output schema. A baseline supplies
only its local policy/matcher and its explicitly named cross-platform strategy.
The six runnable methods are:

| Method | Local phase | Cross-platform phase |
| --- | --- | --- |
| `localsum` | Deadline-ordered greedy local insertion. A failed local parcel remains in the origin platform's local waiting queue. | None; it never enters `CROSS_POOL`. |
| `impgta` | Future real orders are sampled with `prediction_accuracy`, weighted, and perturbed by bounded zero-mean noise. The reference capacity/fare gate controls greedy local insertion. | One opaque same-Region, non-origin EV draw per parcel and Batch; fixed sharing-rate payment. |
| `mra` | Reference multi-round minimum-bid matching. | The same one-shot regional random strategy as ImpGTA. |
| `rl-capa` | Non-RL CAPA: capacity/detour utility from CAPA Eq. 6 and a dynamic threshold. | The non-federated EV-bid/auction path; no RL or federated state is used. |
| `fed-ltd` | Batch KM/Hungarian matching. Unassigned parcels and EVs not used by that KM form the residual cross candidate pool. | One random draw from the residual same-Region EVs with fixed sharing rate. |
| `flta` | Inference from a trained checkpoint only; no training or exploration. | Existing FLTA privacy-aware auction semantics. |

`flta` is a suite method, not a `baseline.Methods` local component. Formal
suite numeric inference is enabled only when the user explicitly supplies
`--checkpoint PATH`; the repository's `model/flta-episode-000350.pt` is never
an implicit formal checkpoint. If `--checkpoint` is omitted, missing, or
incompatible, the result is explicitly `unavailable`; no synthetic metrics or
curve are emitted.

## Cross-pool state machine

```text
new pickup
  ├─ local success ───────────────> ASSIGNED
  ├─ LocalSum local failure ──────> LOCAL_WAITING
  └─ other-method release ────────> CROSS_POOL
                                      ├─ one Batch attempt succeeds -> ASSIGNED
                                      ├─ attempt fails              -> CROSS_POOL
                                      └─ deadline expires            -> EXPIRED
```

`CROSS_POOL` is persistent and irreversible: a released parcel is never sent
back to local policy. A cross-platform parcel is attempted at most once per
Batch. A failed draw cannot switch EV or fall back to another candidate in the
same Batch; the next Batch resamples according to the method's strategy. The
selection seed is derived from experiment seed, parcel token, and Batch/frame,
so retries are reproducible while different Batches can draw differently.

Random strategies build one global pool of opaque same-Region, non-origin EV
handles across all serving platforms, then draw uniformly over handles. They do
not choose a platform first, weight by platform candidate count, or pre-filter
by exact location, route, capacity, status, or cost. The selected handle is
checked by the authoritative private feasibility kernel only after selection.
A failed insertion records one failed attempt and creates no payment.
Fed-LTD's candidate set is the residual set produced by its Batch KM;
RL-CAPA and FLTA keep their declared auction/bid semantics.

## Time and termination contract

`formal_cd` uses the half-open demand window `[08:00, 09:00)`. Every pickup has
the fixed `720 s` deadline, so the maximum simulation end is `09:12` (or,
generally, `window_end + deadline`). The horizon is an upper bound, not a
requirement to run empty Batches: stop as soon as every pickup is
`ASSIGNED` or `EXPIRED`, otherwise stop at the deadline bound. The maximum
Batch count is `ceil((end - start) / batch_interval)` and progress percentage is
clamped to `100%`.

## Metrics

- **OP:** authoritative ledger sum of local `fare - cost`, origin cross
  `fare - payment`, and serving cross `payment - cost`.
- **AR:** unique pickup lifecycle transitions into `LOCAL_COMMITTED` or
  `CROSS_COMMITTED`, divided by all pickups arriving in `[08:00, 09:00)`.
  Retries, releases, and duplicate events cannot increase AR twice.
- **BPT:** local policy decision plus the final local/cross route matching
  operation for non-empty platform Batches. Candidate publication, random
  choice, auction/bid, payment settlement, UI refresh, and plotting time are
  excluded.

The environment emits one structured Batch progress event containing simulated
time, Batch number/max, percentage, matched and expired counts, local waiting,
cross-pool size, failed cross attempts, OP, AR, BPT, and wall-clock runtime.

## Output and plots

Raw per-Batch CSV values are immutable and remain the source of truth. The AR
input is required to be cumulative and monotone; a violation is a failed test
or an explicit validation error, never a value to repair for presentation.
Only validated monotone points may be passed to shape-preserving PCHIP, and the
display curve must pass through the raw endpoints. Plotting may overlay the
interpolation and faint raw points; it must never rewrite or smooth the raw CSV.
With multiple master seeds, plots show the mean and a 95% confidence band. A
single seed has no invented confidence band.

## Guardrails

The implementation updates the existing semantic tests instead of adding
duplicate tests for the old contract. It must not modify the user's existing
working changes in `docs/adr/0001...`, `0003...`, `0004...`, `0007...`, or
`docs/update_0815_implementation.md`. README changes are limited to the
operator commands, parameters, checkpoints, and output interpretation needed
for this design.
