"""Download New York City's drivable OpenStreetMap road network and report its size."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import osmnx as ox


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and summarize an OpenStreetMap road network")
    parser.add_argument("--place", default="New York City, New York, USA")
    parser.add_argument("--network-type", default="drive", choices=("drive", "walk", "bike", "all"))
    parser.add_argument("--output", type=Path, default=ROOT / "new_york_city_drive.graphml")
    args = parser.parse_args()

    ox.settings.use_cache = True
    graph = ox.graph_from_place(args.place, network_type=args.network_type)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(graph, args.output)

    summary = {
        "place": args.place,
        "network_type": args.network_type,
        "nodes": graph.number_of_nodes(),
        "directed_edges": graph.number_of_edges(),
        "graphml": str(args.output),
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
