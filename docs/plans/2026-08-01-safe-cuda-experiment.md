# Safe CUDA Experiment Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Restore realistic EV speed and route all supported neural computation to CUDA while preserving serial environment semantics.

**Architecture:** Change only the typed experiment defaults. Existing device propagation already covers origin DDQN, candidate DDQN, and federated clients; existing batched tensor paths provide GPU parallelism without introducing unsafe platform concurrency.

**Tech Stack:** Python 3.13, PyTorch CUDA, pytest.

---

### Task 1: Update the experiment defaults

**Files:**
- Modify: `config.py`

1. Set `EVConfig.speed_km_per_s` to `0.02`.
2. Set `TrainingConfig.device` to `cuda`.
3. Run `ExperimentConfig().validate()`.

### Task 2: Verify CUDA propagation and bounded execution

**Files:**
- Test: `tests/test_config.py`
- Test: `tests/flta/test_ddqn.py`
- Test: `tests/flta/test_candidate_ddqn.py`
- Test: `tests/flta/test_federated_learning.py`

1. Confirm CUDA is available and accepts tensor operations.
2. Assemble a bounded CUDA runtime and verify model parameter devices.
3. Run focused tests.
4. Run a bounded synthetic FLTA training and report peak CUDA memory.
