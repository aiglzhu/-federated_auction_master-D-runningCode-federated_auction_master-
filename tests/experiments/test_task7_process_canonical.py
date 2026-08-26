from __future__ import annotations

from pathlib import Path

from experiments.process_orchestrator import ProcessOrchestrator
from experiments.specs import ExperimentPoint, build_sweep_points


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


def test_point_normalizes_numeric_fields_and_p10_platform_order() -> None:
    platforms = {f"P{index}": 1 for index in range(10, 0, -1)}
    point = ExperimentPoint(
        preset="small",
        axis_name="default",
        axis_value=None,
        seed=7,
        parcel_num=10,
        ev_num=10,
        platform_num=10,
        capacity=30,
        serving_range_km=1,
        window_start_s=0,
        window_end_s=60,
        pickup_counts_by_platform=platforms,
        dropoff_counts_by_platform=platforms,
        ev_counts_by_platform=platforms,
    )

    assert point.capacity == 30.0
    assert point.serving_range_km == 1.0
    assert tuple(point.pickup_counts_by_platform) == tuple(
        f"P{index}" for index in range(1, 11)
    )
