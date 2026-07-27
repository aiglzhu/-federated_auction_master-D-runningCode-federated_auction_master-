# Repository Slimming and TensorBoard Design

## Scope

The repository will expose one supported execution path:

```text
run_experiment.py
  -> training/Experiment.py
  -> training/Trainer.py
  -> env/Environment.py
  -> baseline/Greedy.py or flta/{FLTA,DDQN,...}.py
```

The old FA2C path is no longer part of the supported source tree. Its root
entry points, JSON configuration, lowercase `flta` modules, and tests or
benchmarks that import those modules will be moved into a local root
`legacy/` archive. `/legacy/` will be ignored by Git, so the committed change
removes the obsolete implementation while the working copy remains locally
recoverable. Dataset preparation and road-network utilities are not legacy
code and will remain tracked.

## Alternatives considered

1. Permanently delete the old files. This produces the smallest working tree,
   but makes local comparison unnecessarily difficult.
2. Keep a tracked `legacy/` tree. This preserves history twice and does not
   materially slim the repository.
3. Move the files to an ignored local `legacy/` tree. This is the selected
   approach because it keeps the supported repository small while retaining a
   local recovery copy; Git history remains the authoritative long-term
   archive.

## TensorBoard monitoring

The current framework has structured JSONL audit logs but no live dashboard.
W&B is installed in one development environment, but the project does not
configure or initialize it, so TensorBoard will be added as the supported
optional dashboard.

TensorBoard is disabled by default. `TrainingConfig` controls whether it is
enabled and the writer flush interval; `PathConfig` owns its output root.
`run_experiment.py --tensorboard` enables it without changing source code.
Each FLTA training run writes an isolated directory below
`output/tensorboard/<artifact-stem>/`.

The writer records only stable episode-level metrics:

- total and per-platform training reward;
- total and per-platform evaluation reward;
- training global steps;
- federated model version.

JSONL remains the detailed audit record. TensorBoard is a view of selected
numeric metrics, not a replacement for manifests or checkpoints. Import of
TensorBoard is lazy so normal commands remain usable when monitoring is
disabled, with a clear installation error if it is explicitly enabled without
the dependency.

## Configuration and compatibility

Adding a TensorBoard path changes the serialized typed configuration, so the
configuration schema version will be incremented. Smoke and CLI output-root
overrides must rebase checkpoints, manifests, JSONL logs, and TensorBoard logs
together.

`flta/__init__.py` will stop importing lowercase legacy modules. Supported
callers import explicit current modules such as `flta.DDQN` and `flta.FLTA`;
the removed old convenience exports will not receive compatibility shims.

## Documentation

The root `README` will become the standalone operator guide. It will document:

- supported project structure and entry points;
- the synchronized environment `step` barriers;
- dataset placement, schema, map matching, private partitioning, and smoke
  profile;
- parameter groups, units, constraints, and `dataclasses.replace` examples;
- minimal and complete train/evaluate commands;
- TensorBoard installation, activation, launch, tags, and output location;
- checkpoints, JSONL/manifests, resume behavior, progress output, and tests.

The environment reference remains the detailed semantic specification. The
old hot-path plan that applies only to the removed FA2C implementation is
archived with that implementation.

## Verification

The change is accepted only if:

1. a regression test proves forbidden legacy files are absent and
   `/legacy/` is ignored;
2. TensorBoard logger tests pass through a real writer interface and prove the
   disabled path has no dependency side effect;
3. CLI/config tests prove opt-in behavior and output-root rebasing;
4. all current tests, Ruff, source audits, and real-data smoke commands pass;
5. the final commit is made with the repository's current Git identity.
