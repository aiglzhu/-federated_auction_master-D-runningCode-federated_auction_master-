"""Download a separate Shanghai driving road network from OpenStreetMap."""

from pathlib import Path

import osmnx as ox


OUTPUT_PATH = Path(__file__).parent / "roadnetwork" / "osm_shanghai_drive.graphml"


def main() -> None:
    if OUTPUT_PATH.exists():
        graph = ox.load_graphml(OUTPUT_PATH)
        print(f"using existing graph: {OUTPUT_PATH}")
    else:
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        graph = ox.graph_from_place("Shanghai, China", network_type="drive", simplify=True)
        ox.save_graphml(graph, OUTPUT_PATH)
        print(f"saved new graph: {OUTPUT_PATH}")

    print(f"nodes: {graph.number_of_nodes():,}")
    print(f"directed edges: {graph.number_of_edges():,}")


if __name__ == "__main__":
    main()
