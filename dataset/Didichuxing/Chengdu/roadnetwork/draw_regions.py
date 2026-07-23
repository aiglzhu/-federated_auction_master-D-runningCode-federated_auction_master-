"""K-means Chengdu service regions, medoid stations, and pickup-density map."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances


plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 15


ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent / "dataset"


def projected(points: np.ndarray, latitude_reference: float) -> np.ndarray:
    """Longitude/latitude coordinates scaled for geographic Euclidean distance."""
    return np.column_stack((points[:, 0] * np.cos(np.deg2rad(latitude_reference)), points[:, 1]))


def read_pickups(path: Path) -> np.ndarray:
    locations = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) >= 7:
                locations.append((float(row[3]), float(row[4])))
    return np.asarray(locations, dtype=float)


def cluster_stations(node_xy: np.ndarray, k: int) -> tuple[KMeans, np.ndarray, np.ndarray]:
    latitude_reference = float(np.mean(node_xy[:, 1]))
    coordinates = projected(node_xy, latitude_reference)
    model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(coordinates)
    labels = model.labels_
    station_indices = []
    for region in range(k):
        members = np.flatnonzero(labels == region)
        distances = pairwise_distances(coordinates[members], metric="euclidean")
        station_indices.append(members[int(np.argmin(distances.sum(axis=1)))])
    return model, labels, np.asarray(station_indices, dtype=int)


def save_centers(path: Path, station_indices: np.ndarray, node_ids: list[str], node_xy: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("region_id", "node_id", "lng", "lat"))
        for region_id, node_index in enumerate(station_indices, start=1):
            writer.writerow((region_id, node_ids[node_index], node_xy[node_index, 0], node_xy[node_index, 1]))


def save_region_nodes(path: Path, labels: np.ndarray, node_ids: list[str], node_xy: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("region_id", "node_id", "lng", "lat"))
        for node_index, region in enumerate(labels):
            writer.writerow((int(region) + 1, node_ids[node_index], node_xy[node_index, 0], node_xy[node_index, 1]))


def save_pickup_counts(path: Path, station_indices: np.ndarray, node_ids: list[str], node_xy: np.ndarray,
                       pickup_counts: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total = int(pickup_counts.sum())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("region_id", "station_node_id", "station_lng", "station_lat", "pickup_count", "pickup_share"))
        for region_id, node_index in enumerate(station_indices, start=1):
            writer.writerow((region_id, node_ids[node_index], node_xy[node_index, 0], node_xy[node_index, 1],
                             int(pickup_counts[region_id - 1]), pickup_counts[region_id - 1] / total if total else 0.0))


def draw(graph: nx.MultiDiGraph, node_ids: list[str], node_xy: np.ndarray, labels: np.ndarray,
         station_indices: np.ndarray, pickup_counts: np.ndarray, output_path: Path, show: bool) -> None:
    figure, axis = plt.subplots(figsize=(11, 9))
    region_lines: dict[int, list] = defaultdict(list)
    node_index = {node_id: index for index, node_id in enumerate(node_ids)}
    for left, right in graph.edges():
        region = int(labels[node_index[str(left)]])
        region_lines[region].append((node_xy[node_index[str(left)]], node_xy[node_index[str(right)]]))
    colors = plt.cm.tab20(np.linspace(0, 1, max(20, len(station_indices))))
    for region, lines in region_lines.items():
        axis.add_collection(LineCollection(lines, colors=[colors[region % len(colors)]], linewidths=0.35, alpha=0.72, zorder=1))
    norm = Normalize(vmin=0, vmax=max(1, int(pickup_counts.max())))
    stations = node_xy[station_indices]
    marker = axis.scatter(stations[:, 0], stations[:, 1], c=pickup_counts, cmap="Oranges", norm=norm,
                          s=58, edgecolors="black", linewidths=0.45, zorder=3, label="Station")
    colorbar = figure.colorbar(marker, ax=axis, shrink=0.82, pad=0.02)
    colorbar.set_ticks([0, 10_000, 20_000, 30_000, 40_000])
    colorbar.set_ticklabels(["0", "10K", "20K", "30K", "40K"])
    longitude_min, latitude_min = node_xy.min(axis=0)
    longitude_max, latitude_max = node_xy.max(axis=0)
    axis.set_xlim(longitude_min - (longitude_max - longitude_min) * 0.035, longitude_max + (longitude_max - longitude_min) * 0.035)
    axis.set_ylim(latitude_min - (latitude_max - latitude_min) * 0.035, latitude_max + (latitude_max - latitude_min) * 0.035)
    axis.set_xticks([103.90, 104.00, 104.10, 104.20])
    axis.set_yticks([30.50, 30.60, 30.70, 30.80])
    axis.set_xlabel("Longitude", fontsize=25)
    axis.set_ylabel("Latitude", fontsize=25)
    axis.set_aspect("equal", adjustable="box")
    axis.legend(loc="upper right")
    figure.tight_layout(pad=1.4)
    figure.savefig(output_path, dpi=400)
    if show:
        plt.show()
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw K-means service regions and stations")
    # 调整画区域的数量
    parser.add_argument("--regions", type=int, default=50, help="number of service regions (default: 50)")
    parser.add_argument("--order-file", type=Path, default=DATASET / "order_20161101")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--counts-output", type=Path, default=None)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    graph = nx.read_graphml(ROOT / "chengdu.graphml")
    node_ids = [str(node) for node in graph.nodes]
    node_xy = np.asarray([(float(graph.nodes[node]["x"]), float(graph.nodes[node]["y"])) for node in graph.nodes])
    model, labels, station_indices = cluster_stations(node_xy, args.regions)
    latitude_reference = float(np.mean(node_xy[:, 1]))
    pickup_labels = model.predict(projected(read_pickups(args.order_file), latitude_reference))
    pickup_counts = np.bincount(pickup_labels, minlength=args.regions)
    save_centers(ROOT / "regions" / "region_centers.data", station_indices, node_ids, node_xy)
    region_nodes_path = ROOT / "regions" / "region_nodes.data"
    save_region_nodes(region_nodes_path, labels, node_ids, node_xy)
    counts_output = args.counts_output or ROOT / "regions" / f"pickup_counts_{args.regions}.csv"
    save_pickup_counts(counts_output, station_indices, node_ids, node_xy, pickup_counts)
    output_path = args.output or ROOT / f"chengdu_{args.regions}_regions.png"
    draw(graph, node_ids, node_xy, labels, station_indices, pickup_counts, output_path, args.show)
    print(f"regions={args.regions}; pickup_total={pickup_counts.sum()}; pickup_per_region=[{pickup_counts.min()}, {pickup_counts.max()}]; counts={counts_output}; stations={ROOT / 'regions' / 'region_centers.data'}; nodes={region_nodes_path}; figure={output_path}")


if __name__ == "__main__":
    main()
