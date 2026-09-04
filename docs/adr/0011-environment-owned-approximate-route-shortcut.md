# ADR 0011 — Environment-Owned Approximate Route Shortcut

Date: 2026-09-03
Status: accepted
Supersedes: [ADR-0002](0002-greedy-route-insertion-for-local-assignment.md) for
the formal candidate-EV discovery scope

## Context

Formal Chengdu and Cainiao runs retain their complete accepted workload, EV
scale, time windows, and exact route commitment. Enumerating every EV with an
exact insertion projection for every private parcel query is the dominant
cost at that scale. The routing decision needs a bounded first pass without
moving approximate facts into the public auction or the final assignment.

The planning state is a private snapshot of one physical `Batch`. A platform
may sequence several parcel actions against a copied shadow route within that
frame. Rebuilding a fleet-wide candidate set after every shadow change would
turn that sequential work into a `P² × K` scan and would make completion order
observable.

## Decision

### Profile defaults and scope

The shared routing fields are recorded in the resolved config and experiment
manifest:

| profile | `routing.shortcut_mode` | first-pass K | rescue/total K |
|---|---|---:|---:|
| ordinary / synthetic | `exact` | all EVs | — |
| `formal_cd` / `formal_cainiao` | `balanced-shortcut-v1` | 64 | 128 |

The K limits apply per `Platform` and per parcel. In balanced mode, the first
64 candidates are evaluated with exact insertion. The deterministic rescue
tail up to 128 is evaluated only when that complete first pass has no exact
feasible option. There is no random fallback or repeated re-clear. Explicit
`routing.shortcut_mode = "exact"` remains available for formal full-fleet
audits; the candidate-limit fields remain part of the complete schema and
manifest even though exact mode bypasses their bound.

This ADR supersedes the full-fleet exact candidate-discovery scope implied by
[ADR-0002](0002-greedy-route-insertion-for-local-assignment.md) only for the
formal balanced profiles. ADR-0002's exact greedy insertion and feasibility
rules still govern every shortlisted candidate and all exact-mode runs. It
also replaces the sentence in [ADR-0004](0004-privacy-safe-cooperation-fee-auction.md)
that formal route profiles remain exact; the rest of ADR-0004 remains in force.
The historical ADR files are unchanged.

### Candidate screening and exact boundary

For each private parcel query, the selector works from the current immutable
platform planning snapshot:

1. A service-range spatial index narrows the EVs that can reach the parcel.
2. Vehicle state and duplicate-parcel checks remove ineligible EVs.
3. A route-prefix capacity check rejects insertions that cannot carry the
   parcel at the relevant prefix.
4. A straight-line distance lower bound rejects an EV that cannot meet the
   deadline even under that optimistic distance.

The remaining candidates are ranked deterministically and split into the
first-pass and rescue sets. These predicates only reject clearly impossible
cases; they do not establish route feasibility. Every shortlisted EV still
uses the exact road network, every insertion position, and the complete route
projection. The final commit rechecks the current route version and exact
commit evidence, so an approximate shortlist never becomes approximate
settlement evidence.

Within one FLTA physical `Batch`, the candidate set is frame-frozen. When a
sequential shadow assignment changes a vehicle, only that vehicle's exact
edges inside the frozen shortlist are refreshed. If a parcel's edge set
changes from non-empty to empty, the rescue expansion occurs at most once;
this bounds the sequential refresh instead of rescanning all platforms and
all K candidates.

Chengdu and Shanghai formal road graphs are undirected, so exact insertion
distances reuse the pickup-source exact distance tree. This preserves the
Chengdu map choice in [ADR-0009](0009-undirected-chengdu-map-and-legacy-grid.md).
A directed graph keeps its directional shortest-path semantics; no symmetry is
assumed for it.

### Frame and parallelism

Platform-private policy and local matcher planning may run concurrently,
bounded by `training.cpu_workers` (default `4`). Baseline and FLTA policies
are executed per `Platform` under that bound; the Environment uses the same
bound for each Platform's local matcher. Completion order is not a result:
all work joins the physical-`Batch` barrier and is merged in canonical
platform order. Shared clock advancement, settlement, and auction decisions
happen after the barrier against the frozen frame.

## Consequences

- Formal runs perform substantially fewer exact route projections while
  retaining exact feasibility and route-version checks for every evaluated
  option.
- Balanced mode can miss a feasible EV ranked after the first 128 candidates;
  that is the accepted accuracy/performance tradeoff. Exact mode is the
  comparison and audit path when full candidate recall is required.
- Candidate IDs, coarse scores, route projections, and commit evidence remain
  private platform state. Public lots, bids, and economic terms are unchanged.
- Resolved configs/manifests carry `routing.shortcut_mode`,
  `routing.shortcut_candidate_ev_limit`, and
  `routing.shortcut_rescue_ev_limit`, keeping the routing choice attached to
  experiment identity and audit output.
