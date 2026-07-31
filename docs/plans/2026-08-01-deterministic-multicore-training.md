# Deterministic Multicore Training Implementation Plan

> **For Codex:** Follow this plan in the current session with test-driven
> development and verify every performance claim against measured output.

**Goal:** Use four CPU cores for independent FLTA context construction, reduce
repeated shortest-path work, preserve same-seed training semantics, and restart
the formal CUDA experiment with verified resource utilization.

**Architecture:** Add configuration-backed runtime parallelism to
`MultiPlatformTrainer`, retaining serial action selection and settlement. Make
`RoadNetwork`'s source-tree LRU safe for concurrent readers/builders and enlarge
the formal cache. Use fixed submission/result order and conservative numerical
library thread settings to prevent oversubscription.

**Tech stack:** Python 3.13, `concurrent.futures`, `threading`, SciPy sparse
Dijkstra, PyTorch/CUDA, pytest, TensorBoard.

---

## Task 1: Add validated runtime CPU configuration

**Files:**

- Modify: `config.py`
- Test: `tests/test_config.py`

1. Add failing tests asserting positive integer validation for
   `training.cpu_workers`, `training.torch_cpu_threads`, and
   `training.torch_interop_threads`, plus JSON round-trip coverage.
2. Run `pytest tests/test_config.py -q` and confirm the new tests fail for the
   expected missing fields.
3. Add the three fields to `TrainingConfig`, validate them, update schema and
   checkpoint fingerprint migration only where required, and configure the
   formal default for four workers.
4. Set `graph.shortest_path_source_cache_size` to 512 in the formal default;
   keep bounded smoke/synthetic profiles suitable for their workloads.
5. Re-run `pytest tests/test_config.py -q` and confirm it passes.

## Task 2: Make the shortest-path source cache concurrency-safe

**Files:**

- Modify: `env/utils/GraphUtils.py`
- Test: `tests/env/test_domain_and_graph.py`

1. Add a failing test that concurrently queries repeated and distinct sources,
   verifies exact distances/paths against serial output, validates cache
   counters and size bounds, and repeatedly clears/reads cache safely.
2. Run the focused test and confirm the unprotected implementation fails or is
   detected as lacking the required synchronization contract.
3. Add a private lock to `RoadNetwork`; guard cache lookup, LRU mutation,
   statistics, `cache_info`, and `clear_cache`.
4. Compute a missing immutable source tree outside the lock, then re-check and
   insert under the lock. Count one logical miss per uncached caller while
   preserving bounded LRU state.
5. Run `pytest tests/env/test_domain_and_graph.py -q`.

## Task 3: Add deterministic platform context workers

**Files:**

- Modify: `training/Trainer.py`
- Modify: `training/Experiment.py`
- Test: `tests/training/test_trainer_and_progress.py`
- Test: `tests/e2e/test_multi_platform_training.py`

1. Add failing tests for fixed-order parallel context collection, worker-error
   propagation, executor shutdown, and equality of serial versus four-worker
   same-seed episode outputs.
2. Run the focused trainer tests and confirm failure for the missing behavior.
3. Create one trainer-owned `ThreadPoolExecutor` only when `cpu_workers > 1`.
   Add a helper that submits platform context builds in canonical order and
   reconstructs the result mapping in that same order.
4. Replace both serial context-build comprehensions in `step()` with the helper.
   Keep policy decisions, state extraction, settlement, replay, and optimization
   serial.
5. Add idempotent trainer `close()` and ensure experiment/runtime execution
   closes it in normal and exceptional paths without disrupting checkpoints.
6. Configure PyTorch CPU thread counts once during runtime construction, before
   parallel work starts; handle PyTorch's one-time inter-op limitation with a
   clear compatibility check rather than silently changing it mid-run.
7. Run focused trainer/e2e tests.

## Task 4: Repair and extend performance measurement

**Files:**

- Modify: `benchmarks/benchmark_environment.py`
- Modify: `tests/test_performance_protection.py`

1. Add a failing regression test reproducing the `medium-v1` generic
   “did not cover every Task-25 metric” failure.
2. Make validation report the exact missing metrics and adjust the medium
   workload or metric handling so a valid representative run completes.
3. Include CPU worker count and cache size in benchmark provenance/output.
4. Run `pytest tests/test_performance_protection.py -q` and a single
   `medium-v1` benchmark.

## Task 5: Verify correctness and measured speedup

**Files:**

- No production edits unless verification reveals a defect.

1. Run focused suites:
   `pytest tests/test_config.py tests/env/test_domain_and_graph.py tests/training/test_trainer_and_progress.py tests/test_performance_protection.py -q`.
2. Run integration coverage:
   `pytest tests/e2e/test_multi_platform_training.py -q`.
3. Run serial and four-worker benchmark repetitions with identical seeds and
   compare outcome fingerprints, step-wall p50/p95, cache hit rate, RSS, CPU,
   and CUDA memory.
4. If four workers do not materially improve context-heavy wall time, set the
   formal worker count back to one while retaining the safe cache improvement.
5. Run `git diff --check` and the repository's practical full test command.

## Task 6: Commit and restart the formal experiment

**Files:**

- Generated output only below the configured `output/` tree; do not commit it.

1. Review `git diff`, verify only intended source/tests/docs/config changes,
   and commit with an optimization-focused message.
2. Confirm no stale `run_experiment.py` training process exists and TensorBoard
   is still listening on port 6006.
3. Activate Conda base, export
   `LD_LIBRARY_PATH=/home/sxh/miniconda3/lib`, and start
   `python run_experiment.py --mode train --method flta` in a persistent PTY.
4. Observe startup and several frames; verify multiple CPU cores are active,
   CUDA libraries/device are attached, RSS remains within available memory,
   JSONL/TensorBoard event files update, and no exception is emitted.
5. Report the commit, PID/session, measured speedup/resource readings, log paths,
   and TensorBoard URL.
