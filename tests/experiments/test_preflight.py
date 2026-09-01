from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import preflight
from experiments import axis_prepare_worker
from experiments.process_progress import read_json, write_json_atomic
from experiments.specs import ExperimentPoint, ExperimentPointSpec, build_sweep_points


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


@pytest.mark.parametrize("preset", ("formal_cd", "formal", "formal_cainiao"))
@pytest.mark.parametrize("dataset_split", ("train", "validation"))
def test_preflight_rejects_formal_non_test_split_before_artifacts(
    tmp_path: Path,
    preset: str,
    dataset_split: str,
) -> None:
    output_dir = tmp_path / f"{preset}-{dataset_split}"
    with pytest.raises(ValueError, match="test"):
        preflight.run_preflight(
            preset=preset,
            experiment="default",
            dataset_split=dataset_split,
            output_dir=output_dir,
        )
    assert not output_dir.exists()


def test_preflight_rejects_formal_report_without_profile_id() -> None:
    spec = build_sweep_points(
        preset="formal_cd",
        axis="default",
        master_seed=7,
    )[0]
    platform_ids = tuple(f"P{index}" for index in range(1, spec.platform_num + 1))
    resolved = ExperimentPoint(
        preset=spec.preset,
        axis_name=spec.axis_name,
        axis_value=spec.axis_value,
        seed=spec.seed,
        parcel_num=spec.platform_num,
        ev_num=spec.ev_num,
        platform_num=spec.platform_num,
        capacity=spec.capacity,
        serving_range_km=spec.serving_range_km,
        window_start_s=spec.window_start_s,
        window_end_s=spec.window_end_s,
        pickup_counts_by_platform={platform_id: 1 for platform_id in platform_ids},
        dropoff_counts_by_platform={platform_id: 0 for platform_id in platform_ids},
        ev_counts_by_platform={
            platform_id: spec.ev_num for platform_id in platform_ids
        },
    )
    counts = {
        platform_id: {
            "pickup": 1,
            "dropoff": 0,
            "ev": spec.ev_num,
        }
        for platform_id in platform_ids
    }
    report = {
        "status": "success",
        "dataset_split": "test",
        "resolved_points": [resolved.to_dict()],
        "required_counts_by_platform": counts,
        "available_counts_by_platform": counts,
        "point_prefix_counts": [
            {
                "point_id": resolved.point_id,
                "pickup_counts_by_platform": dict(
                    resolved.pickup_counts_by_platform
                ),
                "dropoff_counts_by_platform": dict(
                    resolved.dropoff_counts_by_platform
                ),
                "ev_counts_by_platform": dict(resolved.ev_counts_by_platform),
                "pickup_total": resolved.pickup_total,
                "dropoff_total": resolved.dropoff_total,
                "ev_total": resolved.ev_total,
            }
        ],
        "window_audit": {},
        "workload_policy": "window_all",
        "context_manifest": {
            "workload_policy": "window_all",
            "profile_metadata": {"schema_name": "didi_chengdu_parcel_v2"},
        },
        "validated_points": 1,
        "canonical_context_fingerprint": "context-fingerprint",
        "road_artifact_fingerprint": "road-fingerprint",
        "region_station_fingerprint": "region-station-fingerprint",
        "canonical_context_path": "/tmp/context",
        "road_artifact_path": "/tmp/road",
        "station_max_snap_distance_m": 0.0,
        "cache_status": "hit",
        "cache_hit": True,
    }

    with pytest.raises(ValueError, match="profile"):
        preflight.validate_axis_report((spec,), report)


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


def test_platform_axis_spec_survives_sorted_json_keys() -> None:
    point = build_sweep_points(
        preset="formal_cd",
        axis="platform_num",
        master_seed=7,
    )[3]
    payload = json.loads(json.dumps(point.to_dict(), sort_keys=True))

    from experiments.axis_prepare_worker import _point_from_prepare_mapping

    restored = _point_from_prepare_mapping(payload)
    assert restored == point
    assert restored.parcel_num is None
    assert restored.platform_num == 12


def test_axis_prepare_resolves_window_all_specs_before_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = build_sweep_points(
        preset="formal_cd", axis="default", master_seed=7
    )[0]
    assert isinstance(spec, ExperimentPointSpec)
    platform_ids = tuple(f"P{index}" for index in range(1, 5))
    resolved = ExperimentPoint(
        preset=spec.preset,
        axis_name=spec.axis_name,
        axis_value=spec.axis_value,
        seed=spec.seed,
        parcel_num=8,
        ev_num=spec.ev_num,
        platform_num=spec.platform_num,
        capacity=spec.capacity,
        serving_range_km=spec.serving_range_km,
        window_start_s=spec.window_start_s,
        window_end_s=spec.window_end_s,
        pickup_counts_by_platform={platform_id: 2 for platform_id in platform_ids},
        dropoff_counts_by_platform={platform_id: 1 for platform_id in platform_ids},
        ev_counts_by_platform={platform_id: spec.ev_num for platform_id in platform_ids},
    )
    manifest = SimpleNamespace(
        pickup_counts_by_platform={platform_id: 2 for platform_id in platform_ids},
        dropoff_counts_by_platform={platform_id: 1 for platform_id in platform_ids},
        ev_counts_by_platform={platform_id: spec.ev_num for platform_id in platform_ids},
        region_station_fingerprint="region-station",
        workload_policy="window_all",
        window_audit={"P1": {"pickup": {"raw_in_window": 8}}},
        to_dict=lambda: {
            "workload_policy": "window_all",
            "window_audit": {"P1": {"pickup": {"raw_in_window": 8}}},
        },
    )
    context = SimpleNamespace(
        manifest=manifest,
        fingerprint="context-fingerprint",
        orders_by_platform={
            platform_id: (
                SimpleNamespace(parcel_type=axis_prepare_worker.ParcelType.PICKUP),
                SimpleNamespace(parcel_type=axis_prepare_worker.ParcelType.PICKUP),
                SimpleNamespace(parcel_type=axis_prepare_worker.ParcelType.DROPOFF),
            )
            for platform_id in platform_ids
        },
        vehicles_by_platform={
            platform_id: tuple(range(spec.ev_num)) for platform_id in platform_ids
        },
    )
    observed: dict[str, object] = {}

    def fake_build(_config, points, *_args, **kwargs):
        observed["build_points"] = tuple(points)
        kwargs["cache_status_reporter"]("hit")
        return context

    def fake_resolve(context_arg, point_spec):
        observed["resolved_spec"] = point_spec
        assert context_arg is context
        return resolved

    def fake_select(context_arg, point):
        observed["selected_point"] = point
        assert context_arg is context
        return SimpleNamespace(
            pickup_orders_by_platform={
                platform_id: tuple(range(2)) for platform_id in platform_ids
            },
            dropoff_orders_by_platform={
                platform_id: tuple(range(1)) for platform_id in platform_ids
            },
            vehicles_selected_by_platform={},
            vehicles_by_platform={
                platform_id: tuple(range(spec.ev_num)) for platform_id in platform_ids
            },
        )

    monkeypatch.setattr(axis_prepare_worker, "build_or_load_canonical_context", fake_build)
    monkeypatch.setattr(axis_prepare_worker, "resolve_point_from_context", fake_resolve, raising=False)
    monkeypatch.setattr(axis_prepare_worker, "derive_point_selection", fake_select)
    context_path = tmp_path / "context"
    context_path.mkdir()
    (context_path / "manifest.json").write_text(
        json.dumps({"grid_audit": {"station_snap_distances_m": [0.0]}}),
        encoding="utf-8",
    )
    road_path = tmp_path / "road"
    road_path.mkdir()
    (road_path / "manifest.json").write_text(
        json.dumps({"fingerprint": "road-fingerprint"}),
        encoding="utf-8",
    )
    request_path = tmp_path / "request.json"
    write_json_atomic(
        request_path,
        {
            "version": 1,
            "points": [spec.to_dict()],
            "dataset_split": "test",
            "master_seed": 7,
            "canonical_context_path": str(context_path),
            "road_artifact_path": str(road_path),
            "trusted_root_path": str(tmp_path),
            "manifest_path": str(tmp_path / "prepare.json"),
        },
    )

    assert axis_prepare_worker.run(request_path) == 0

    assert observed["build_points"] == (spec,)
    assert observed["resolved_spec"] == spec
    assert observed["selected_point"] == resolved
    report = read_json(tmp_path / "prepare.json")
    assert report["resolved_points"] == [resolved.to_dict()]
    assert report["window_audit"] == manifest.window_audit
    assert report["point_prefix_counts"][0]["ev_total"] == resolved.ev_total
