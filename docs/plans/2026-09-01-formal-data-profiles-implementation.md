# Formal Chengdu and Cainiao Data Profiles Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Run `formal_cd` and `formal_cainiao` from their approved one-day-per-Platform, window-all data profiles, including deterministic LaDe conversion and an undirected Shanghai road artifact.

**Architecture:** Introduce one immutable profile registry that supplies preset-specific dataset roots, source mappings, coordinate semantics, road parser, central-grid inset, time window, and allowed split. Reuse the existing canonical window-all selection, allocation, artifact arrays, process protocol, outputs, and plotting; add only the LaDe converter and Shanghai GraphML normalization needed at the profile seam.

**Tech Stack:** Python 3.11, dataclasses, csv/json/hashlib/zoneinfo, NetworkX, NumPy/SciPy, pytest, existing process-worker JSON protocol and Matplotlib.

---

### Task 1: Deterministic LaDe parcel-v2 conversion

**Files:**
- Create: `dataset/LaDe/Shanghai/convert_to_parcel_v2.py`
- Create: `tests/dataset/test_lade_shanghai_conversion.py`
- Local generated only: `dataset/LaDe/Shanghai/parcel_v2/order_20260619`
- Local generated only: `dataset/LaDe/Shanghai/parcel_v2/order_20260621`
- Local generated only: `dataset/LaDe/Shanghai/parcel_v2/order_20260625`
- Local generated only: `dataset/LaDe/Shanghai/parcel_v2/order_20260626`
- Local generated only: `dataset/LaDe/Shanghai/parcel_v2/metadata.json`

**Step 1: Write focused failing converter tests**

Use tiny pickup/delivery CSV fixtures to require: selection by raw `ds`; event
time from `pickup_time`/`delivery_time`; Asia/Shanghai timezone-aware epoch
conversion with reference year 2026; tag 0/1; copied known endpoint; typed,
non-overlapping IDs; equal start/end epoch; deterministic pickup fare `[10,15]`;
drop-off fare zero; deterministic capacity `[2,10]`; date-mismatch audit; stable
metadata and output regardless of input row order.

**Step 2: Run RED**

Run: `python -m pytest -q tests/dataset/test_lade_shanghai_conversion.py`

Expected: collection failure because the converter module does not exist.

**Step 3: Implement the minimal streaming converter**

Use `csv.DictReader` and one output handle per selected `ds`. Derive fare and
capacity from a fixed conversion seed plus typed semantic identity through a
stable digest, never process-global random state. Emit the existing ten-column
parcel-v2 row order:

```text
id,start_epoch_s,end_epoch_s,pickup_lng,pickup_lat,dropoff_lng,dropoff_lat,tag,fare,capacity
```

Expose a small callable conversion function and a CLI with repository-relative
defaults. Write outputs via temporary files and atomic replacement. Record
source SHA-256, selected/raw/written counts by day/type, mismatch counts,
schema `lade_shanghai_parcel_v2`, schema version, seed, year, timezone,
coordinate CRS, and generation rules in `metadata.json`.

**Step 4: Run GREEN and commit**

Run: `python -m pytest -q tests/dataset/test_lade_shanghai_conversion.py`

Run: `git diff --check`

Commit: `feat(dataset): convert selected LaDe Shanghai days`

### Task 2: Shanghai GraphML normalization and artifact dispatch

**Files:**
- Modify: `env/utils/GraphUtils.py`
- Modify: `env/utils/RoadArtifact.py`
- Test: `tests/env/test_road_artifact.py`

**Step 1: Write failing graph tests**

Build a tiny GraphML `MultiDiGraph` fixture containing string coordinates,
parallel edges, reverse edges, a self-loop, and a disconnected component.
Require `osm-shanghai-v1` to return a true undirected largest component,
float WGS84 coordinates, `length_m`, no self-loops, and the shortest edge for
every collapsed unordered pair. Require artifact fingerprints/manifests to
distinguish Chengdu and Shanghai parsers and artifact reload to preserve
undirected shortest paths.

**Step 2: Run RED**

Run: `python -m pytest -q tests/env/test_road_artifact.py`

Expected: failures because only the Chengdu parser is accepted.

**Step 3: Implement parser-selected compilation**

Add `OSM_SHANGHAI_PARSER_VERSION = "osm-shanghai-v1"` and a narrowly scoped
GraphML loader. Change `compile_road_artifact` to accept an explicit parser
version/loader dispatch while preserving Chengdu as the default for existing
callers. Reuse the current immutable artifact arrays, validation, locking,
atomic replacement, and loader without duplicating storage code.

**Step 4: Run GREEN and commit**

Run: `python -m pytest -q tests/env/test_road_artifact.py`

Run: `git diff --check`

Commit: `feat(map): normalize Shanghai road artifacts`

### Task 3: Preset-owned formal data profiles

**Files:**
- Create: `experiments/data_profiles.py`
- Modify: `experiments/specs.py`
- Modify: `config.py`
- Modify: `env/utils/TaskUtils.py`
- Modify: `env/Preparation.py`
- Test: `tests/experiments/test_suite.py`
- Test: `tests/dataset/test_platform_source_contract.py`

**Step 1: Write failing profile tests**

Require exact profile fields and mappings:

```text
formal_cd       P1..P4 = order_20161121..24, test, 13:00--14:00, 720, 0.415
formal_cainiao  P1..P4 = order_20260619/21/25/26, test, 09:00--10:00, 600, 0.275
```

Require Shanghai dataset root/GraphML path, WGS84 identity coordinates, and
schema metadata validation. Require both formal presets to expose only five
flows with window-all/per-Platform EV semantics. Require lookup of the
obsolete long-window preset and parcel overrides to fail.

**Step 2: Run RED**

Run: `python -m pytest -q tests/experiments/test_suite.py tests/dataset/test_platform_source_contract.py`

Expected: failures from old global Chengdu mappings, fixed Cainiao quota, and
the still-registered long preset.

**Step 3: Implement the profile registry and compatible config values**

Define a frozen `FormalDataProfile` with canonical preset, dataset name/root,
schema, split, four source groups, CRS/transform, road path/parser, inset,
window, deadline, and metadata contract. Extend `DatasetConfig` literals only
as far as required for `lade_shanghai_parcel_v2` and identity WGS84 handling.
Generalize the parcel-v2 reader predicate from the Chengdu schema name to the
two explicit parcel-v2 schemas. Generalize metadata validation by schema while
keeping the existing Chengdu contract unchanged.

Update `formal_cainiao` axes/defaults to the approved values, mark it
window-all with five flows, and remove every obsolete long-window spec entry.

**Step 4: Run GREEN and commit**

Run: `python -m pytest -q tests/experiments/test_suite.py tests/dataset/test_platform_source_contract.py`

Run: `git diff --check`

Commit: `feat(experiments): define formal data profiles`

### Task 4: Canonical profile dispatch and one-day window-all preparation

**Files:**
- Modify: `experiments/canonical_context.py`
- Modify: `experiments/canonical_validation.py`
- Modify: `experiments/axis_prepare_worker.py`
- Modify: `experiments/environment_runner.py`
- Test: `tests/experiments/test_canonical_context.py`
- Test: `tests/experiments/test_environment_runner.py`
- Test: `tests/experiments/test_preflight.py`

**Step 1: Write failing canonical tests**

Use compact temporary parcel-v2 and GraphML fixtures to require profile-driven
paths, parser, inset, window, source groups, and identity coordinate transform.
Require `train`/`validation` to fail before artifacts are built. Require stable
2/4/8/12/16 allocation to conserve the accepted union, source group ownership
to be independent of master seed, and every Platform to receive `ev_num` EVs.
Require manifests/cache identity to include profile, schema, sources, CRS,
road parser/input, inset, deadline, and audit fields.

**Step 2: Run RED**

Run: `python -m pytest -q tests/experiments/test_canonical_context.py tests/experiments/test_environment_runner.py tests/experiments/test_preflight.py`

Expected: failures because canonical preparation hardcodes the Chengdu base
config/parser and Cainiao remains fixed-quota.

**Step 3: Implement minimal profile dispatch**

Resolve the data profile once at the axis preparation boundary and derive an
`ExperimentConfig` with the profile's paths and fields. Pass its road parser to
artifact compilation/loading. Reuse the existing full-day bounds scan,
`build_legacy_station_grid`, real window scan, audit reconciliation,
window-all manifest, modulo-four allocation, point resolution, and worker
protocol. Replace Chengdu-specific window-all error text with profile-neutral
terms. Do not add another Cainiao runner or another selection algorithm.

**Step 4: Run GREEN and commit**

Run: `python -m pytest -q tests/experiments/test_canonical_context.py tests/experiments/test_environment_runner.py tests/experiments/test_preflight.py`

Run: `git diff --check`

Commit: `feat(experiments): prepare profile-aware formal windows`

### Task 5: CLI cleanup, plots, operator docs, and local data build

**Files:**
- Modify: `experiments/run_suite.py`
- Modify: `experiments/preflight.py`
- Modify: `experiments/process_orchestrator.py`
- Modify: `experiments/point_worker.py`
- Modify: `experiments/utility.py`
- Modify: `tests/experiments/test_flows_and_seeds.py`
- Modify: `tests/experiments/test_point_process.py`
- Modify: `tests/experiments/test_process_orchestrator.py`
- Modify: `README.md`
- Modify: `.scratch/baseline-experiment-suite/spec.md`
- Modify: `docs/plans/2026-08-27-formal-cainiao-design.md`
- Modify: `docs/plans/2026-08-29-formal-cainiao-long-default-design.md`

**Step 1: Write focused failing boundary tests**

Require both formal CLIs to accept only `test`, expose the same five flows,
reject parcel flow/override, and reject the removed long preset. Require
Cainiao's EV label, true 09:00--10:10 clock, actual-count fields, and absence
of parcel-flow plots. Preserve existing `ALL` and `platform mean` definitions.

**Step 2: Run RED**

Run: `python -m pytest -q tests/experiments/test_flows_and_seeds.py tests/experiments/test_point_process.py tests/experiments/test_process_orchestrator.py`

Expected: failures at old preset choices/allowlists and old Cainiao flow/plot
contracts.

**Step 3: Apply the boundary and documentation changes**

Remove the obsolete long-window preset from all CLI/process allowlists. Enforce test-only
for built-in formal profiles. Route both formal presets through resolved
window-all points. Update README with the converter command, exact preflight
and run commands, data mappings, windows, deadlines, inset ratios, axes,
defaults, actual-count interpretation, cache reuse, and expected local output
locations. Update the local experiment spec and mark historical Cainiao/long
designs superseded instead of rewriting their historical bodies.

**Step 4: Run GREEN and commit**

Run: `python -m pytest -q tests/experiments/test_flows_and_seeds.py tests/experiments/test_point_process.py tests/experiments/test_process_orchestrator.py`

Run: `git diff --check`

Commit: `docs(experiments): document formal data workflows`

**Step 5: Generate and audit real local LaDe artifacts**

Run: `python dataset/LaDe/Shanghai/convert_to_parcel_v2.py`

Check: four output files plus metadata exist; metadata full-day totals are
55,526 pickups and 28,118 deliveries across the selected dates; generated
files remain ignored/untracked.

Run: `python -m experiments.preflight --preset formal_cainiao --experiment default --dataset-split test --output-dir output/baseline-experiments/formal-cainiao-preflight --rebuild-data-pool`

Check: accepted counts are 4,486 pickups and 676 deliveries in total and
P1--P4 counts match the approved design table. If they do not, stop and audit
the conversion/filter manifest rather than hard-coding expected values.

Run: `python -m experiments.preflight --preset formal_cd --experiment default --dataset-split test --output-dir output/baseline-experiments/formal-cd-preflight --rebuild-data-pool`

Check: source mapping is 2016-11-21 through 24, window is `[13:00,14:00)`,
and actual accepted counts reconcile under inset 0.415.

### Task 6: Final verification and review

**Step 1: Run the non-redundant regression set fresh**

Run: `python -m pytest -q tests/dataset/test_lade_shanghai_conversion.py tests/env/test_road_artifact.py tests/dataset/test_platform_source_contract.py tests/experiments`

Expected: zero failures.

**Step 2: Inspect repository state**

Run: `git diff --check`

Run: `git status --short --untracked-files=all`

Run: `git log --oneline -12`

Check that no generated parcel-v2 data, cache, preflight output, model, or
unrelated user file is staged or committed.

**Step 3: Review against the approved design**

Perform a line-by-line spec review followed by a code-quality review. Fix every
critical or important finding in a small follow-up commit and rerun the
affected focused test plus the final regression command.
