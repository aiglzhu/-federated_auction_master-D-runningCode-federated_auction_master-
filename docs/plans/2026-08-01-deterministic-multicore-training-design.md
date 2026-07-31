# Deterministic Multicore Training Optimization Design

**Date:** 2026-08-01

## Goal

Reduce wall-clock time for the four-platform Chengdu training experiment while
preserving the existing training semantics, fixed platform merge order, and
same-seed reproducibility. Keep CUDA enabled for neural-network work and use
the available CPU cores for independent platform context construction without
exceeding the current memory budget.

## Current bottleneck

The formal profile contains four platforms, fifty vehicles per platform, and
10,000 total tasks over 225 simulation frames. Runtime inspection showed one
CPU core near saturation, low GPU utilization, roughly 1.66 GiB resident
memory, and more than 9 GiB available memory. The dominant work is repeated
route feasibility and shortest-path projection, not DDQN tensor operations.

Each trainer step currently performs two serial four-platform context builds.
All platforms share a `RoadNetwork` whose bounded source-tree LRU cache has only
64 entries and is not thread-safe. Directly adding a thread pool would race on
the cache and could make result ordering dependent on scheduling.

## Chosen approach

### Deterministic platform-level threading

Add an explicit runtime CPU worker setting, defaulting to one for backward
compatibility and set to four in the formal experiment configuration. Reuse one
trainer-owned thread pool to build the four independent platform contexts in
parallel. Submit and collect work in the canonical platform order so exceptions
and returned mappings are deterministic.

Only context construction is parallelized. Action selection, exploratory random
choices, environment settlement, replay mutation, optimizer updates, federation
rounds, logging, and checkpointing remain ordered. This preserves random-number
consumption and the global one-step barrier.

### Thread-safe shortest-path cache

Protect cache metadata and LRU mutations with a lock. On a cache miss, compute
the immutable SciPy shortest-path tree outside the lock, then re-check and
insert under the lock. Concurrent duplicate computation is acceptable; cached
values are exact and immutable. Cache statistics and eviction remain internally
consistent without holding a lock during Dijkstra.

Increase the formal profile's source-tree cache from 64 to 512 entries. For the
26,221-node Chengdu graph this is expected to add roughly 135--160 MiB relative
to the old cache, safely below the observed memory headroom.

### Avoid nested oversubscription

Expose CPU worker and numerical-library thread settings through configuration.
With four outer workers, configure PyTorch CPU inter-op/intra-op work and common
BLAS/OpenMP pools conservatively so the process does not create several nested
thread pools competing for sixteen logical CPUs. CUDA remains the configured
DDQN device.

## Configuration

The optimization must be controllable by editing the experiment JSON/config,
without requiring command-line flags. The runtime configuration will include:

- `cpu_workers`: number of deterministic platform context workers;
- `torch_cpu_threads`: PyTorch CPU intra-op thread count;
- `torch_interop_threads`: PyTorch CPU inter-op thread count.

The formal experiment will use four context workers and conservative PyTorch
CPU thread counts. Existing configs that omit these fields remain serial.

## Correctness and failure handling

- Validate all worker/thread counts as positive integers.
- Never mutate the environment from worker threads.
- Cancel pending futures if one platform build fails, then propagate the error.
- Shut down the trainer-owned executor on trainer close and failed construction.
- Keep all returned dictionaries in canonical platform order.
- Add tests comparing serial and parallel same-seed contexts and training output.
- Add concurrency tests for cache hit/miss integrity and exact path equality.

## Performance verification

Repair the medium benchmark so its workload either exercises all required
metrics or reports precisely which metric was not covered. Capture a serial
baseline and a four-worker result on the same machine and profile. Acceptance
requires:

- identical protected semantic checks and same-seed outcome fingerprints;
- no test-suite regression;
- no material memory-budget violation;
- a measurable wall-time improvement for context-heavy work.

If four-worker threading fails to improve the representative workload, retain
the larger cache and safe infrastructure but set the formal profile back to one
worker. A process pool is deliberately excluded because duplicating graph,
environment, model, and CUDA state would consume substantially more memory and
make deterministic coordination fragile.

## Operational rollout

Stop only the current experiment process, leaving TensorBoard running. After
tests and benchmarks pass, commit the implementation and configuration together,
then restart `python run_experiment.py --mode train --method flta` in the base
Conda environment with the persistent C++ runtime-library fix. Verify the new
PID, live progress log, TensorBoard event output, CPU-core utilization, GPU
attachment, and memory use before handoff.
