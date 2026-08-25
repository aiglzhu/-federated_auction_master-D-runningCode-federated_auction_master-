# Formal Chengdu Canonical Pools and Point-Process UI Design

## Goal

Make every `formal_cd` sweep point runnable with comparable inputs, including
the 200,000-pickup point, while avoiding repeated road parsing and presenting
all active points in one Rich interface. Preserve the existing algorithm and
OP/AR/BPT semantics.

## Accepted decisions

- Build one canonical context per experiment axis from that axis's maximum
  point.
- Read only the requested dataset split.
- Draw real, non-repeated orders from the selected split's full-day sources,
  then linearly compress seconds-of-day into `[08:00, 09:00)`.
- Set formal pickup deadlines to the mapped arrival time plus 720 seconds.
- Use one axis-level random permutation. Smaller parcel and EV points take
  nested prefixes; point seeds remain reserved for algorithm randomness.
- Compile the road XML once into a fingerprinted, read-only artifact and let
  point processes memory-map it.
- Run experiment axes sequentially. Within an axis, assign each point to an
  independent subprocess, bounded by `--max-workers`.
- Run algorithms sequentially inside each point process.
- Serialize FLTA by default and allow explicit concurrency through
  `--flta-max-workers`.
- Use atomic progress files and a parent-owned Rich Live display.
- Continue healthy points after a point failure, but fail fast on a global
  road, geometry, or canonical-pool preparation error.

## Rejected alternatives

Pickling a complete prepared environment would closely resemble the reference
project, but the current `RoadNetwork`, Region and Station indexes, Rich
reporter, locks, and mapping proxies are not safe Windows-spawn payloads.
Linux `fork` would share the parsed graph efficiently but would make the
formal runner platform-dependent. A central routing service would parse once,
but shortest-path IPC would move overhead into the matching hot path.

The selected boundary is therefore a set of immutable on-disk artifacts plus
small JSON-safe subprocess arguments.

## Artifact layers

### Road artifact

The road source is compiled into immutable node IDs, coordinates, adjacency
CSR arrays, direction metadata, and parser audit data. Its fingerprint covers
the source identity, parser version, and graph-normalization contract.

Point processes memory-map the immutable arrays and construct only local
runtime state: KD-tree objects, locks, profiler hooks, and bounded shortest-path
caches. XML parsing, NetworkX graph construction, and CSR conversion do not
repeat after a cache hit.

### Axis canonical context

Each axis has a fingerprinted context containing:

- the selected split and source identities;
- canonical seed and stable task permutation;
- maximum-point pickup and drop-off pools by platform;
- fixed Region and Station definitions;
- maximum EV pool and its stable order;
- time-mapping parameters;
- quotas, counts, map-match audits, and Station offsets.

The fingerprint covers all inputs that change these results: source files,
split, parser/schema versions, map-match and grid settings, time mapping, axis
maximum configuration, and master seed. `--rebuild-data-pool` bypasses a valid
cache and rebuilds it atomically.

The large normalized payload uses a local binary representation for fast
loading. A companion JSON manifest remains human-readable and auditable.

## Canonical data construction

For the requested split, stream full-day source orders, perform coordinate
conversion and semantic deduplication, and map-match observed order locations
with the existing 1,000-metre limit. Use the axis canonical seed to establish
stable platform/type candidate order.

Construct the axis maximum candidate pool before deriving smaller points.
Build the 10-by-10 legacy-compatible Region grid from that maximum context.
Station grid centres snap to the nearest road node without applying the order
map-match limit because Stations are generated infrastructure rather than
observed locations. Record every Station's snap distance in the manifest.

After fixing geometry, form the maximum per-platform pickup and drop-off pools
inside the Regions. Validate every maximum quota before launching a point. A
shortage reports split, platform, parcel type, required count, and available
count.

Map an order at original second-of-day `t` to:

```text
08:00 + t / 24
```

This compresses a full daily demand profile into one hour while retaining
chronological peak and valley structure. Formal pickup deadlines become the
mapped arrival plus 720 seconds. The simulator therefore runs through 09:12 so
all matched or expired decisions are observed without waiting for delivery.

## Point derivation and EVs

The parcel axis uses one stable prefix hierarchy:

```text
5,000 ⊂ 20,000 ⊂ 50,000 ⊂ 100,000 ⊂ 200,000 pickups
```

Drop-off quotas retain the existing 3:7 ratio and platform-even allocation.
The EV axis similarly uses:

```text
1,000 ⊂ 2,000 ⊂ 3,000 ⊂ 4,000 ⊂ 5,000 EVs
```

The maximum context generates EVs from maximum-point Region demand weights.
The parcel axis keeps the same default EV set at every point. Axes that vary
capacity, platform count, or serving range derive only the requested parameter
or stable platform prefix; they do not resample unrelated inputs.

Every algorithm in a point receives a fresh mutable environment derived from
the same point context. Immutable road arrays are shared read-only. Dynamic
shortest-path caches reset before each algorithm so algorithm order cannot
bias BPT, while all existing within-algorithm source-tree, pair-distance, and
batch-local reuse remains enabled.

## Process orchestration

The parent runs axes sequentially. For the active axis it launches at most
`--max-workers` independent point subprocesses using the current Python
interpreter and module entry point. The default remains two, the old hard upper
bound of two is removed, and five permits all five points in an axis to run at
once.

Subprocess arguments contain only primitive values, paths, and fingerprints.
Each point loads the artifacts, derives its inputs, and runs the configured
algorithms sequentially. It writes results in its own directory rather than
returning non-pickleable domain objects.

FLTA acquires one of `--flta-max-workers` cross-platform file-backed slots
before loading the checkpoint. The default is one. Waiting points report
`waiting-flta-slot`; users with sufficient devices may explicitly raise the
limit up to `--max-workers`.

## Progress UI and files

Only the parent owns Rich. Each point atomically replaces `progress.json` and
appends lifecycle and batch events to `events.jsonl`. Its stdout and stderr go
to point-local logs. The parent atomically updates `split_status.json`, polls
point state, and renders:

- preset, axis, split, and cache status;
- overall point and algorithm progress;
- one row per point with PID, state, current algorithm, batch percentage,
  matched/expired/total counts, cross-pool size, OP, AR, BPT, and elapsed time.

Initialization, cache loading, FLTA waiting, aggregation, and plotting have
explicit phases. Batch percentages are used only when a real batch denominator
exists.

## Failure and interruption behavior

Road, geometry, or canonical-context failure prevents all point launches for
that axis. A point failure records its traceback and nonzero exit status while
other points continue. The suite returns nonzero after retaining and
aggregating all successful point artifacts.

On interruption, the parent first requests graceful child shutdown and then
terminates children that exceed the grace period. It closes Rich and log
handles and does not delete completed results.

## Verification

Use a small, focused verification set:

1. One canonical-pool test covers determinism, nested task and EV prefixes,
   exact quotas, uniqueness, mapped time range, and 720-second deadlines.
2. One road-artifact test compares graph identity and representative shortest
   distances, checks fingerprint invalidation, and distinguishes Station snap
   policy from order map matching.
3. One two-point subprocess smoke test covers worker bounds, JSON-safe
   arguments, atomic progress, and result aggregation.
4. One fake-FLTA scheduling test verifies the default and explicit concurrency
   limits without loading a model.
5. One formal-data preflight builds every axis maximum context and verifies
   that all configured points can be derived without running expensive full
   matching experiments.

Do not snapshot Rich colours or layout text. Existing experiment, environment,
metric, and baseline regression tests remain the semantic safety net.

## Documentation and delivery

Update README command guidance for cold/warm data preparation,
`--rebuild-data-pool`, `--max-workers`, `--flta-max-workers`, WSL and Windows
small/full one-line commands, 64-GB worker recommendations, cache/output
layouts, time compression, and failure diagnosis.

Implementation stays on `exp/v5-mixed-attribution`. Preserve unrelated user
changes. Keep commits reviewable: design, artifacts/data preparation,
process/UI, and documentation/verification.
