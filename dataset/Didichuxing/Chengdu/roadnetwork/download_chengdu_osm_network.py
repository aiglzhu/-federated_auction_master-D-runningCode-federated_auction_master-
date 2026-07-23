"""Download a separate Chengdu OSM driving network and report its size."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import osmnx as ox


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "osm_download"


def network_summary(graph: nx.MultiDiGraph) -> dict[str, int | str]:
    return {
        "graph_type": type(graph).__name__,
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "weakly_connected_components": nx.number_weakly_connected_components(graph),
        "strongly_connected_components": nx.number_strongly_connected_components(graph),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Chengdu OSM driving network without touching existing GraphML files")
    parser.add_argument("--place", default="Chengdu, Sichuan, China", help="Nominatim place query")
    parser.add_argument("--network-type", default="drive", choices=("drive", "drive_service", "all", "walk", "bike"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    graph_path = args.output_dir / f"chengdu_{args.network_type}.graphml"
    summary_path = args.output_dir / f"chengdu_{args.network_type}_summary.json"
    if graph_path.exists():
        raise FileExistsError(f"refusing to overwrite existing download: {graph_path}")

    graph = ox.graph_from_place(args.place, network_type=args.network_type, simplify=True, retain_all=True)
    ox.save_graphml(graph, graph_path)
    summary = {"place": args.place, "network_type": args.network_type, **network_summary(graph)}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"graph={graph_path}")
    print(f"summary={summary_path}")
    print("; ".join(f"{key}={value}" for key, value in summary.items()))


if __name__ == "__main__":
    main()
