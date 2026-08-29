from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments import preflight
from experiments.process_progress import read_json, write_json_atomic
from experiments.specs import build_sweep_points


def _worker_manifest(points, *, available: int | None = None) -> dict[str, object]:
    point = points[0]
    required = {
        platform_id: {
            "pickup": count,
            "dropoff": point.dropoff_counts_by_platform[platform_id],
            "ev": point.ev_counts_by_platform[platform_id],
        }
        for platform_id, count in point.pickup_counts_by_platform.items()
    }
    supplied = {
        platform_id: {
            "pickup": available if available is not None else values["pickup"],
            "dropoff": values["dropoff"],
            "ev": values["ev"],
        }
        for platform_id, values in required.items()
    }
    return {
        "version": 1,
        "status": "success",
        "preset": point.preset,
        "axis_name": point.axis_name,
        "dataset_split": "test",
        "master_seed": 7,
        "canonical_context_path": "/tmp/context",
        "road_artifact_path": "/tmp/road",
        "canonical_context_fingerprint": "context-fingerprint",
        "road_artifact_fingerprint": "road-fingerprint",
        "region_station_fingerprint": "region-station-fingerprint",
        "station_max_snap_distance_m": 0.0,
        "cache_status": "hit",
        "cache_hit": True,
        "required_counts_by_platform": required,
        "available_counts_by_platform": supplied,
        "point_prefix_counts": [
            {
                "point_id": item.point_id,
                "pickup_counts_by_platform": dict(item.pickup_counts_by_platform),
                "dropoff_counts_by_platform": dict(item.dropoff_counts_by_platform),
                "ev_counts_by_platform": dict(item.ev_counts_by_platform),
                "pickup_total": item.pickup_total,
                "dropoff_total": item.dropoff_total,
                "ev_total": item.ev_num,
            }
            for item in points
        ],
        "validated_points": len(points),
    }


def test_preflight_uses_axis_manifest_and_writes_compact_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    points = build_sweep_points(preset="small", axis="default", master_seed=7)
    calls: list[tuple[str, ...]] = []

    def fake_prepare_axis(axis_points, **_kwargs):
        calls.append(tuple(point.point_id for point in axis_points))
        return _worker_manifest(axis_points)

    monkeypatch.setattr(preflight, "_prepare_axis", fake_prepare_axis)

    output_dir = tmp_path / "preflight"
    assert (
        preflight.main(
            [
                "--preset",
                "small",
                "--experiment",
                "default",
                "--dataset-split",
                "test",
                "--master-seed",
                "7",
                "--output-dir",
                str(output_dir),
            ]
        )
        == 0
    )

    assert calls == [(points[0].point_id,)]
    summary = json.loads((output_dir / "preflight.json").read_text())
    assert summary["status"] == "success"
    assert summary["axes"][0]["cache_hit"] is True
    rendered = capsys.readouterr().out
    assert "split" in rendered
    assert "test" in rendered
    assert "pickup" in rendered
    assert "required/available" in rendered
    assert "context-fingerprint" in rendered


def test_preflight_cli_accepts_formal_cainiao(tmp_path: Path) -> None:
    args = preflight.build_parser().parse_args(
        [
            "--preset",
            "formal_cainiao",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert args.preset == "formal_cainiao"


def test_preflight_cli_accepts_formal_cainiao_long(tmp_path: Path) -> None:
    args = preflight.build_parser().parse_args(
        [
            "--preset",
            "formal_cainiao_long",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert args.preset == "formal_cainiao_long"


def test_preflight_rejects_zero_available_and_non_exact_prefixes() -> None:
    points = build_sweep_points(preset="small", axis="default", master_seed=7)
    manifest = _worker_manifest(points, available=0)
    with pytest.raises(ValueError, match="available"):
        preflight.validate_axis_report(points, manifest)


def test_prepare_axis_passes_parent_identity_and_cleans_worker_tmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    points = build_sweep_points(preset="small", axis="default", master_seed=7)
    observed: dict[str, object] = {}

    class FakeProcess:
        pid = 321

        def wait(self, *_args, **_kwargs) -> int:
            return 0

    def fake_popen(command, **kwargs):
        request = read_json(Path(command[-1]))
        observed["request"] = request
        observed["env"] = kwargs["env"]
        write_json_atomic(Path(request["manifest_path"]), _worker_manifest(points))
        return FakeProcess()

    monkeypatch.setattr(preflight.subprocess, "Popen", fake_popen)
    preflight._prepare_axis(
        points,
        output_dir=tmp_path / "preflight",
        dataset_split="test",
        master_seed=7,
    )

    request = observed["request"]
    assert isinstance(request, dict)
    assert request["parent_pid"] > 0
    assert request["parent_process_start_ticks"] is not None
    env = observed["env"]
    assert isinstance(env, dict)
    tmp_root = Path(env["TMPDIR"])
    assert not tmp_root.exists()

    manifest = _worker_manifest(points)
    prefixes = manifest["point_prefix_counts"]
    assert isinstance(prefixes, list)
    prefixes[0]["ev_counts_by_platform"]["P1"] = 0
    with pytest.raises(ValueError, match="prefix"):
        preflight.validate_axis_report(points, manifest)


def test_platform_axis_point_survives_sorted_json_keys() -> None:
    point = build_sweep_points(
        preset="formal_cd",
        axis="platform_num",
        master_seed=7,
    )[3]
    payload = json.loads(json.dumps(point.to_dict(), sort_keys=True))

    from experiments.point_worker import _point_from_mapping

    restored = _point_from_mapping(payload)
    assert restored == point
    assert tuple(restored.pickup_counts_by_platform) == tuple(
        f"P{index}" for index in range(1, 13)
    )
