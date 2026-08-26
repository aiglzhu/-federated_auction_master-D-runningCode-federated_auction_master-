from __future__ import annotations

from pathlib import Path

from experiments.process_orchestrator import ProcessOrchestrator
from experiments.specs import build_sweep_points


def test_custom_process_keeps_legacy_seed_seam(tmp_path: Path) -> None:
    """Injected process runners must not inherit built-in canonical checks."""

    point = build_sweep_points(
        preset="small", axis="parcel_num", master_seed=7
    )[0]
    orchestrator = ProcessOrchestrator(
        output_dir=tmp_path / "run",
        methods=("localsum",),
        command_builder=lambda *_args: ("custom-worker",),
    )

    # The custom seam historically accepts a point's own seed and does not
    # require the built-in orchestrator's master_seed/canonical bootstrap.
    orchestrator._bootstrap_axis((point,))
    assert not (tmp_path / "run" / ".cache").exists()
