from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from artifact_schema import DATA_SPLIT_MANIFEST_SCHEMA_VERSION
from config import ExperimentConfig, synthetic_experiment_config
from env.Preparation import _validate_chengdu_parcel_metadata


def test_default_config_uses_parameterized_chengdu_v2_day() -> None:
    config = ExperimentConfig()

    assert config.paths.dataset_root.name == "parcel_v2"
    assert config.dataset.schema_name == "didi_chengdu_parcel_v2"
    assert config.dataset.arrival_window_start_s == 8 * 60 * 60
    assert config.dataset.arrival_window_end_s == 22 * 60 * 60
    assert config.parcel.pickup_deadline_min_s == 900
    assert config.parcel.pickup_deadline_max_s == 900
    assert config.simulation.end_time_s == 22 * 60 * 60 + 900
    assert not hasattr(config.parcel, "pickup_fare_amount")
    assert not hasattr(config.parcel, "capacity_units_per_parcel")
    assert DATA_SPLIT_MANIFEST_SCHEMA_VERSION == 2

    with pytest.raises(ValueError, match="adapter and schema are incompatible"):
        replace(
            config.dataset,
            schema_name="didi_chengdu_order_v1",
        ).validate()


def test_simulation_horizon_must_cover_window_and_deadline(
    tmp_path: Path,
) -> None:
    base = synthetic_experiment_config(output_root=tmp_path)
    config = replace(
        base,
        dataset=replace(
            base.dataset,
            arrival_window_start_s=0,
            arrival_window_end_s=100,
        ),
        parcel=replace(
            base.parcel,
            pickup_deadline_min_s=20,
            pickup_deadline_max_s=20,
        ),
        simulation=replace(base.simulation, end_time_s=119),
    )

    with pytest.raises(ValueError, match="does not cover pickup deadlines"):
        config.validate()

    replace(
        config,
        simulation=replace(config.simulation, end_time_s=120),
    ).validate()


def test_chengdu_v2_metadata_must_cover_configured_sources(
    tmp_path: Path,
) -> None:
    base = ExperimentConfig()
    sources = sorted(
        {
            source_file
            for split_sources in (
                base.dataset.train_source_files,
                base.dataset.validation_source_files,
                base.dataset.test_source_files,
            )
            for source_file in split_sources
        }
    )
    metadata = {
        "schema_name": "didi_chengdu_parcel_v2",
        "schema_version": 1,
        "fare_rule": {
            "pickup_cents_min": 1000,
            "pickup_cents_max": 1500,
            "dropoff_cents": 0,
        },
        "capacity_rule": {"minimum": 2, "maximum": 10},
        "sources": [{"source_file": source} for source in sources],
    }
    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    config = replace(base, paths=replace(base.paths, dataset_root=tmp_path))

    _validate_chengdu_parcel_metadata(config)
    metadata["sources"].pop()
    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="omits configured sources"):
        _validate_chengdu_parcel_metadata(config)
