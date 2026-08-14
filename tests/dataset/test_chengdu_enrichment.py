from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path

import pytest

from dataset.prepare_chengdu_parcel_v2 import enrich_chengdu_dataset


def _write_source(path: Path, count: int) -> bytes:
    rows = [
        (
            f"order-{index}",
            1477964800 + index,
            1477964900 + index,
            104.0,
            30.0,
            104.1,
            30.1,
        )
        for index in range(count)
    ]
    content = "".join(",".join(map(str, row)) + "\n" for row in rows).encode()
    path.write_bytes(content)
    return content


def test_enrichment_is_deterministic_and_preserves_source_fields(tmp_path: Path) -> None:
    source_root = tmp_path / "raw"
    first_output = tmp_path / "first"
    second_output = tmp_path / "second"
    source_root.mkdir()
    source_bytes = _write_source(source_root / "order_20161101", 2_000)

    first_metadata = enrich_chengdu_dataset(source_root, first_output, seed=17)
    second_metadata = enrich_chengdu_dataset(source_root, second_output, seed=17)

    first_bytes = (first_output / "order_20161101").read_bytes()
    assert first_bytes == (second_output / "order_20161101").read_bytes()
    assert first_metadata == second_metadata
    assert first_metadata["sources"] == [
        {
            "source_file": "order_20161101",
            "source_sha256": sha256(source_bytes).hexdigest(),
            "record_count": 2_000,
            "pickup_count": first_metadata["pickup_count"],
            "dropoff_count": first_metadata["dropoff_count"],
        }
    ]
    assert first_metadata["actual_pickup_ratio"] == pytest.approx(0.7, abs=0.03)
    assert json.loads((first_output / "metadata.json").read_text()) == first_metadata

    rows = list(csv.reader(first_bytes.decode().splitlines()))
    assert len(rows) == 2_000
    for index, row in enumerate(rows):
        assert row[:7] == [
            f"order-{index}",
            str(1477964800 + index),
            str(1477964900 + index),
            "104.0",
            "30.0",
            "104.1",
            "30.1",
        ]
        assert row[7] in {"0", "1"}
        fare = float(row[8])
        assert 10.0 <= fare <= 15.0 if row[7] == "0" else fare == 0.0
        assert 2 <= int(row[9]) <= 10


def test_enrichment_rejects_malformed_source_without_publishing_file(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "raw"
    output_root = tmp_path / "derived"
    source_root.mkdir()
    (source_root / "order_bad").write_text("id,1,2,104,30,104\n")

    with pytest.raises(ValueError, match="exactly 7 columns"):
        enrich_chengdu_dataset(source_root, output_root, seed=1)

    assert not (output_root / "order_bad").exists()
    assert not (output_root / "metadata.json").exists()
