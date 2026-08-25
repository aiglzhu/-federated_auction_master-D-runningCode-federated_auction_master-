# Formal Chengdu Canonical Pools and Point-Process UI Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make every formal Chengdu point derive from a sufficient, reproducible maximum pool and run point-isolated subprocesses with one Rich progress UI, without repeatedly parsing the road XML.

**Architecture:** Compile the road graph into immutable fingerprinted arrays, build one selected-split canonical context per experiment axis, and derive nested point inputs from it. A parent process runs bounded point subprocesses, polls atomic progress files, owns Rich, and serializes FLTA through file-backed slots.

**Tech Stack:** Python 3.10+, NumPy/SciPy memory maps, NetworkX compatibility at the compile boundary, dataclasses/JSON/pickle for trusted local caches, `subprocess`, Rich, pytest.

**Execution constraint:** Work directly on `exp/v5-mixed-attribution`; do not create a worktree. Use Luna Max implementation agents, keep edits surgical, preserve unrelated user changes, and commit after each task group.

---

### Task 1: Compile and reload an immutable road artifact

**Files:**
- Create: `env/utils/RoadArtifact.py`
- Modify: `env/utils/RoadNetwork.py`
- Modify: `env/utils/GraphUtils.py`
- Test: `tests/env/test_road_artifact.py`

**Step 1: Write the failing parity test**

Create a tiny graph fixture, compile it, reload it, and assert node IDs,
coordinates, directionality, CSR edges, nearest-node results, and fixed-pair
distances equal a `RoadNetwork` built through the current graph constructor.
Also assert that changing the source fingerprint produces a different cache
key and that all loaded immutable NumPy arrays reject writes.

**Step 2: Run the focused test and verify failure**

Run:

```bash
python -m pytest tests/env/test_road_artifact.py -q
```

Expected: collection/import failure because `RoadArtifact` does not exist.

**Step 3: Add the minimal artifact API**

Implement these module-level contracts:

```python
@dataclass(frozen=True, slots=True)
class RoadArtifactManifest:
    fingerprint: str
    source_path: str
    source_size: int
    source_mtime_ns: int
    parser_version: str
    directed: bool
    node_count: int
    edge_count: int
    audit: Mapping[str, int]

def road_artifact_fingerprint(source_path: Path, parser_version: str) -> str: ...

def compile_road_artifact(
    source_path: Path,
    artifact_dir: Path,
    *,
    force: bool = False,
) -> RoadArtifactManifest: ...

def load_road_network_artifact(
    artifact_dir: Path,
    *,
    source_cache_size: int,
) -> RoadNetwork: ...
```

Store node IDs, coordinates, CSR `data/indices/indptr`, and graph metadata as
separate files so arrays can use `numpy.load(..., mmap_mode="r")`. Write the
manifest and arrays into a temporary sibling directory and rename only after
validation. Do not serialize locks, caches, KD-trees, or NetworkX objects.

Add a narrow `RoadNetwork.from_arrays(...)` constructor that validates the
arrays, keeps them read-only, and creates only worker-local KD-tree/cache/lock
state. Keep the existing `RoadNetwork(graph, ...)` API unchanged for fixtures
and non-Chengdu adapters.

**Step 4: Run parity and existing graph tests**

Run:

```bash
python -m pytest tests/env/test_road_artifact.py tests/env/test_domain_and_graph.py -q
```

Expected: all pass.

**Step 5: Commit**

```bash
git add env/utils/RoadArtifact.py env/utils/RoadNetwork.py env/utils/GraphUtils.py tests/env/test_road_artifact.py
git commit -m "perf: cache immutable Chengdu road artifacts"
```

---

### Task 2: Define canonical axis contexts and deterministic time mapping

**Files:**
- Create: `experiments/canonical_context.py`
- Modify: `experiments/specs.py`
- Modify: `env/utils/TaskUtils.py`
- Test: `tests/experiments/test_canonical_context.py`

**Step 1: Write one table-driven failing test**

Use small primitive order fixtures to cover in one test:

- axis seed derivation is stable and independent of point seed;
- full-day seconds map with `window_start + seconds_of_day / 24`;
- mapped arrivals lie in `[08:00, 09:00)`;
- mapped pickup deadlines equal arrival plus 720;
- smaller task and EV selections are prefixes of one shuffled maximum pool;
- platform/type selections have exact quotas and unique canonical IDs.

**Step 2: Verify the focused failure**

```bash
python -m pytest tests/experiments/test_canonical_context.py -q
```

Expected: missing canonical-context API.

**Step 3: Implement only the immutable contracts**

Add JSON-safe/frozen records and pure helpers with these public shapes:

```python
def derive_axis_seed(master_seed: int, preset: str, axis_name: str) -> int: ...

def compress_seconds_of_day(
    seconds_of_day: float,
    *,
    window_start_s: int,
    window_end_s: int,
) -> float: ...

@dataclass(frozen=True, slots=True)
class CanonicalContextManifest:
    fingerprint: str
    preset: str
    axis_name: str
    dataset_split: str
    canonical_seed: int
    road_fingerprint: str
    region_station_fingerprint: str
    source_ids: tuple[str, ...]
    pickup_counts_by_platform: Mapping[str, int]
    dropoff_counts_by_platform: Mapping[str, int]
    ev_counts_by_platform: Mapping[str, int]
    time_mapping: Mapping[str, float | str]

@dataclass(frozen=True, slots=True)
class CanonicalAxisContext:
    manifest: CanonicalContextManifest
    orders_by_platform: Mapping[str, tuple[CanonicalOrder, ...]]
    vehicles_by_platform: Mapping[str, tuple[VehicleSnapshot, ...]]
    regions: tuple[Region, ...]
    stations: tuple[Station, ...]

def derive_point_selection(context: CanonicalAxisContext, point: ExperimentPoint) -> ...: ...
```

Use stable BLAKE2/SHA identities and `random.Random(axis_seed).shuffle`; never
use Python's process-randomized `hash()`. Keep point seed out of data selection.

**Step 4: Run the focused and existing seed tests**

```bash
python -m pytest tests/experiments/test_canonical_context.py tests/experiments/test_flows_and_seeds.py -q
```

Expected: all pass.

**Step 5: Commit**

```bash
git add experiments/canonical_context.py experiments/specs.py env/utils/TaskUtils.py tests/experiments/test_canonical_context.py
git commit -m "feat: define deterministic formal axis contexts"
```

---

### Task 3: Build and cache a selected-split maximum context

**Files:**
- Modify: `env/utils/GraphUtils.py`
- Modify: `env/Preparation.py`
- Modify: `env/Environment.py`
- Modify: `experiments/canonical_context.py`
- Modify: `experiments/environment_runner.py`
- Test: `tests/env/test_preparation_adapters.py`
- Test: `tests/experiments/test_environment_runner.py`
- Test: `tests/experiments/test_canonical_context.py`

**Step 1: Add failing selected-split and Station-policy tests**

Assert that a test-only preparation does not open train/validation sources,
that order map matching still rejects a location beyond 1,000 metres, and that
a generated Station may snap farther than 1,000 metres while recording its
distance. Assert cache reuse skips the source reader and `force=True` rebuilds.

**Step 2: Verify the tests fail for the current all-split path**

```bash
python -m pytest tests/env/test_preparation_adapters.py tests/experiments/test_canonical_context.py -q
```

Expected: selected-split and canonical-cache assertions fail.

**Step 3: Add a selected-split preparation seam**

Introduce:

```python
def prepare_environment_split(
    config: ExperimentConfig,
    split: DatasetSplit,
    *,
    road_artifact_dir: Path | None = None,
    canonical_context_path: Path | None = None,
    stage_reporter: object | None = None,
) -> PreparedEnvironment: ...
```

Refactor the body shared with `_prepare_pools` into a one-split helper. Keep
`prepare_environment_splits()` and `PreparedEnvironmentSplits` intact for
training and compatibility. Change the experiment runner to hold the selected
`PreparedEnvironment` directly; adapt the FLTA runtime seam to accept that
selected prepared input without manufacturing unused train/validation data.

**Step 4: Build canonical contexts atomically**

Stream only the selected split's full-day sources, perform existing semantic
deduplication and 1,000-metre order map matching, create the maximum fixed grid,
snap Stations without the order distance cap, then select exact maximum quotas.
Generate maximum EVs once from maximum Region counts. Persist a trusted local
binary payload plus JSON manifest under:

```text
<output-dir>/.cache/formal_cd/<fingerprint>/
```

Before commit, run a small synthetic context twice and prove the second load
does not call source parsing.

**Step 5: Run focused preparation and runner regressions**

```bash
python -m pytest tests/env/test_preparation_adapters.py tests/experiments/test_environment_runner.py tests/experiments/test_canonical_context.py -q
```

Expected: all pass.

**Step 6: Commit**

```bash
git add env/utils/GraphUtils.py env/Preparation.py env/Environment.py experiments/canonical_context.py experiments/environment_runner.py tests/env/test_preparation_adapters.py tests/experiments/test_environment_runner.py tests/experiments/test_canonical_context.py
git commit -m "feat: prepare formal points from cached maximum pools"
```

---

### Task 4: Add the point subprocess protocol and atomic progress files

**Files:**
- Create: `experiments/point_worker.py`
- Create: `experiments/process_progress.py`
- Modify: `experiments/environment_runner.py`
- Modify: `experiments/metrics.py`
- Test: `tests/experiments/test_point_process.py`

**Step 1: Write a two-point subprocess smoke test**

Launch two tiny synthetic point workers through `sys.executable -m
experiments.point_worker`. Assert primitive JSON request parsing, independent
PIDs, point-local `progress.json/events.jsonl/stdout.log/stderr.log`, atomic
status updates, and JSON result reconstruction. Include one intentional failure
and assert the traceback is retained.

**Step 2: Verify failure**

```bash
python -m pytest tests/experiments/test_point_process.py -q
```

Expected: worker module missing.

**Step 3: Implement the worker request/result protocol**

Use versioned JSON payloads, not pickled domain objects:

```python
@dataclass(frozen=True, slots=True)
class PointWorkerRequest:
    version: int
    point: Mapping[str, object]
    methods: tuple[str, ...]
    base_config_path: str | None
    checkpoint_path: str | None
    dataset_split: str
    canonical_context_path: str
    road_artifact_path: str
    output_dir: str
    flta_slot_dir: str
    flta_max_workers: int
```

Provide module-level serialization helpers and `main()` guarded by
`if __name__ == "__main__"`. Write progress via sibling temporary files plus
`os.replace`. Append events only after flushing. Convert results to plain JSON
inside the worker.

**Step 4: Run the smoke test**

```bash
python -m pytest tests/experiments/test_point_process.py -q
```

Expected: all pass on the local platform using independent interpreters.

**Step 5: Commit**

```bash
git add experiments/point_worker.py experiments/process_progress.py experiments/environment_runner.py experiments/metrics.py tests/experiments/test_point_process.py
git commit -m "feat: run experiment points in isolated subprocesses"
```

---

### Task 5: Add bounded scheduling, FLTA slots, and the Rich point table

**Files:**
- Create: `experiments/process_orchestrator.py`
- Modify: `experiments/process_progress.py`
- Modify: `experiments/utility.py`
- Modify: `experiments/flows.py`
- Test: `tests/experiments/test_point_process.py`
- Test: `tests/experiments/test_suite.py`

**Step 1: Extend the failing smoke test**

Use a fake worker command that records start/end timestamps. Assert active
point count never exceeds `max_workers`, healthy points finish after one point
fails, final status is failed, and all completed artifacts remain. Use a fake
FLTA critical section to prove `flta_max_workers=1` serializes only FLTA and a
higher value permits the requested overlap.

**Step 2: Implement a bounded `Popen` scheduler**

The scheduler must:

- launch at most `max_workers` point commands;
- redirect each child stdout/stderr to its point directory;
- atomically maintain `split_status.json`;
- continue after point failure and return a failure summary;
- terminate all live children on interruption;
- aggregate successful point JSON through existing metric/result constructors;
- run axes sequentially in `run_all`.

Implement portable FLTA slots with atomic slot files named `slot-0` through
`slot-N`. A worker must claim a slot before loading the checkpoint and release
it in `finally`; stale claims include PID/start metadata and are reclaimed only
after the owner is confirmed dead.

**Step 3: Replace the single-latest Rich view**

Keep `BatchProgressEvent` as the metric payload. Build a parent-only Rich Panel
with point and algorithm totals plus one row per point:

```text
point | pid | state | algorithm | batch | matched/expired/total |
cross pool | OP | AR | BPT | elapsed
```

Do not snapshot colours or text. Test only normalized progress aggregation and
out-of-order point updates.

**Step 4: Run scheduler and existing suite tests**

```bash
python -m pytest tests/experiments/test_point_process.py tests/experiments/test_suite.py tests/experiments/test_flows_and_seeds.py -q
```

Expected: all pass.

**Step 5: Commit**

```bash
git add experiments/process_orchestrator.py experiments/process_progress.py experiments/utility.py experiments/flows.py tests/experiments/test_point_process.py tests/experiments/test_suite.py
git commit -m "feat: orchestrate formal points with Rich process progress"
```

---

### Task 6: Wire CLI flags and cache-aware formal execution

**Files:**
- Modify: `experiments/run_suite.py`
- Modify: `experiments/orchestrator.py`
- Modify: `experiments/flows.py`
- Test: `tests/experiments/test_suite.py`

**Step 1: Add failing parser and dispatch tests**

Cover:

- positive unrestricted `--max-workers`;
- `--flta-max-workers` default one and `<= max-workers` validation;
- `--rebuild-data-pool`;
- built-in runner selecting subprocess orchestration;
- injected `--runner-module` retaining the existing in-process test seam;
- `--experiment all` invoking axes sequentially.

**Step 2: Implement minimal CLI routing**

Remove `choices=(1, 2)`, validate positive values after parsing, and pass the
new fields through the process suite entry point. Keep dry-run free of artifact
construction. Do not change the six method names, point IDs, metrics schema, or
plotting inputs.

**Step 3: Run CLI/suite regressions**

```bash
python -m pytest tests/experiments/test_suite.py tests/experiments/test_flows_and_seeds.py -q
```

Expected: all pass.

**Step 4: Commit**

```bash
git add experiments/run_suite.py experiments/orchestrator.py experiments/flows.py tests/experiments/test_suite.py
git commit -m "feat: expose cached point-process experiment controls"
```

---

### Task 7: Preflight real formal data, update README, and verify

**Files:**
- Create: `experiments/preflight.py`
- Modify: `README.md`
- Modify: `tests/experiments/test_canonical_context.py`

**Step 1: Add a manifest-only preflight command**

The command builds or loads every requested axis maximum context and prints a
compact table of split/platform/type required and available counts, Region and
Station fingerprints, Station maximum snap distance, task/EV prefix counts,
cache hits, and artifact paths. It must not run a matching algorithm.

**Step 2: Run formal test-split preflight**

Run:

```bash
python -m experiments.preflight --preset formal_cd --experiment all --dataset-split test --output-dir output/baseline-experiments/formal_cd-preflight
```

Expected: exit 0; all five parcel points, 5,000 EV point, and 16-platform point
derive with exact quotas. Record the counts and artifact fingerprints in the
verification notes, not as brittle test constants.

**Step 3: Update README commands and semantics**

Document:

- first-run versus warm-cache behavior;
- full-day-to-one-hour time compression and 720-second deadline;
- selected-split-only preparation;
- `--rebuild-data-pool`, `--max-workers`, and `--flta-max-workers`;
- cache, point log, progress, and result directories;
- WSL and Windows one-line commands for small/full experiments;
- default two workers and a 64-GB baseline recommendation of four, increasing
  to five only after observing single-point peak memory;
- FLTA default serialization and explicit multi-device override;
- preflight and failure troubleshooting.

**Step 4: Run focused and full existing tests**

Run:

```bash
python -m pytest tests/experiments tests/env/test_preparation_adapters.py tests/env/test_road_artifact.py -q
python -m pytest tests -q
git diff --check
```

Expected: focused tests pass; repository tests pass under the repository's
documented test environment; no whitespace errors. If a known unrelated legacy
collection failure remains, report its exact command/output and still require
all touched-area tests to pass.

**Step 5: Perform a cheap end-to-end process smoke**

Run the small preset with two workers and no model-dependent FLTA when a usable
checkpoint is unavailable. Confirm two distinct point PIDs, point-local logs,
atomic progress, aggregate summary, and plots.

**Step 6: Commit**

```bash
git add experiments/preflight.py tests/experiments/test_canonical_context.py README.md
git commit -m "docs: document cached formal experiment execution"
```

---

### Task 8: Independent review and final handoff

**Files:**
- Review all files changed since commit `f808b25`.

**Step 1: Run standards and specification reviews in parallel**

Use `review-agent`/code-review behavior with two independent Luna Max reviewers:
one checks repository standards and Windows process safety; the other checks
the approved design, data comparability, metric preservation, and failure
semantics.

**Step 2: Fix only confirmed findings**

For each accepted finding, add or adjust the smallest focused test, implement
the surgical correction, rerun the affected suite, and commit the correction.
Do not refactor unrelated code.

**Step 3: Re-run final evidence**

Repeat the touched-area tests, formal preflight, cheap process smoke, and
`git diff --check`. Report commit hashes, exact commands, cache artifact paths,
preflight counts, and any unrun expensive/model-dependent checks.
