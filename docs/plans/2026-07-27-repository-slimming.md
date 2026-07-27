# Repository Slimming and TensorBoard Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Remove the obsolete FA2C source path, add optional episode-level TensorBoard monitoring to the supported DDQN/FLTA trainer, and make the README a complete operator guide.

**Architecture:** Keep one `run_experiment.py -> training -> env -> method` path. Move obsolete files into an ignored local `legacy/` archive, remove eager legacy exports, and add a small lazy TensorBoard adapter beside the existing JSONL/progress utilities.

**Tech Stack:** Python 3.11+, dataclasses, PyTorch DDQN, TensorBoard, pytest, Ruff, Git.

---

### Task 1: Lock the supported repository layout

**Files:**
- Create: `tests/test_core_layout.py`
- Modify: `.gitignore`
- Modify: `flta/__init__.py`
- Move locally: old root entries, old JSON, lowercase `flta` modules, and their dedicated tests/benchmark/docs to `legacy/`

**Step 1: Write the failing layout test**

Assert that the two old Python entry points, the old JSON files, and all nine
lowercase legacy `flta` modules are absent. Assert that `/legacy/` is an exact
Git ignore rule and that importing `flta` does not expose old engine/model
symbols.

**Step 2: Run the test to verify RED**

Run:

```bash
/home/sxh/miniconda3/envs/bench/bin/python -m pytest tests/test_core_layout.py -q --capture=no
```

Expected: FAIL because the old paths still exist and `flta` still imports
`flta.engine`.

**Step 3: Make the minimal layout change**

Move the audited obsolete files under `legacy/`, add `/legacy/` to
`.gitignore`, and reduce `flta/__init__.py` to package documentation without
legacy eager imports.

**Step 4: Run the test to verify GREEN**

Run the same focused pytest command. Expected: PASS.

### Task 2: Add opt-in TensorBoard configuration

**Files:**
- Modify: `config.py`
- Modify: `run_experiment.py`
- Modify: `requirements.txt`
- Test: `tests/test_config.py`
- Test: `tests/test_installation_smoke.py`

**Step 1: Write failing tests**

Cover the default-disabled monitoring fields, configuration snapshot
round-trip, output-root rebasing, and `--tensorboard` CLI opt-in.

**Step 2: Run tests to verify RED**

```bash
/home/sxh/miniconda3/envs/bench/bin/python -m pytest tests/test_config.py tests/test_installation_smoke.py -q --capture=no
```

Expected: FAIL because TensorBoard fields and the CLI option do not exist.

**Step 3: Implement the minimum configuration**

Add `PathConfig.tensorboard_log_dir`,
`TrainingConfig.tensorboard_enabled`, and
`TrainingConfig.tensorboard_flush_secs`. Increment the configuration schema,
update snapshot path decoding and smoke/output-root rebasing, add
`--tensorboard`, and declare the runtime dependency.

**Step 4: Run focused tests to verify GREEN**

Run the same focused pytest command. Expected: PASS.

### Task 3: Write stable episode metrics

**Files:**
- Modify: `training/utils/ProgressUtils.py`
- Modify: `training/utils/__init__.py`
- Modify: `training/Trainer.py`
- Modify: `training/Experiment.py`
- Test: `tests/training/test_trainer_and_progress.py`

**Step 1: Write failing logger tests**

Use an injected in-memory writer factory to verify tags and steps. Also prove
that disabled monitoring never constructs or imports a writer.

**Step 2: Run the focused test to verify RED**

```bash
/home/sxh/miniconda3/envs/bench/bin/python -m pytest tests/training/test_trainer_and_progress.py -q --capture=no
```

Expected: FAIL because `TensorBoardMetricLogger` is absent.

**Step 3: Implement the lazy adapter**

Create a context-managed logger with `log_training_episode` and
`log_evaluation_episode`. Lazily import `SummaryWriter`, close it reliably,
and produce a direct error message when enabled without TensorBoard.

**Step 4: Integrate with the trainer**

Open the logger beside `JsonlEventLogger`, emit metrics after completed train
and evaluation episodes, and pass an artifact-specific log directory from the
experiment layer.

**Step 5: Run focused tests to verify GREEN**

Run the same focused pytest command. Expected: PASS.

### Task 4: Rewrite the operator README

**Files:**
- Modify: `README`
- Modify: `docs/simulation_environment.md`

**Step 1: Replace legacy-facing text**

Document only supported modules and state that the old implementation was
removed from the tracked tree.

**Step 2: Add operational sections**

Describe environment barriers, datasets, parameter meanings and overrides,
training flow, minimal/full commands, TensorBoard setup and tags, artifacts,
resume/evaluation, progress behavior, and verification.

**Step 3: Audit commands and names**

Check every documented flag against `run_experiment.py --help` and every
configuration field against `config.py`.

### Task 5: Verify and submit

**Files:**
- Verify all changed and supported files

**Step 1: Run static legacy/import audits**

Use `rg`, `find`, and `git check-ignore` to prove the old tracked paths are
gone, the local archive is ignored, and production modules do not import
legacy lowercase modules.

**Step 2: Run Ruff**

```bash
/home/sxh/miniconda3/envs/bench/bin/python -m ruff check config.py utility.py run_experiment.py env baseline flta training tests benchmarks
```

Expected: exit 0.

**Step 3: Run the full suite**

```bash
/home/sxh/miniconda3/envs/bench/bin/python -m pytest tests -q --capture=no
```

Expected: exit 0 with no failures.

**Step 4: Run real commands**

Run `run_experiment.py --help`, greedy smoke training, FLTA smoke training
with `--tensorboard`, TensorBoard event discovery, and FLTA smoke evaluation.

**Step 5: Review and commit**

Inspect `git diff --check`, `git diff --stat`, and the complete staged diff.
Commit using the current `user.name` and `user.email`, then merge the feature
branch into `main` without deleting the local archive.
