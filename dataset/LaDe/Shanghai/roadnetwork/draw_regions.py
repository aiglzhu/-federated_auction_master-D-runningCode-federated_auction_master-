"""K-means Shanghai service regions, medoid stations, and pickup-density map."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from math import ceil, floor, log10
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
PICKUP_FILE = ROOT.parent / "pickup" / "pickup_new.txt"


def projected(points: np.ndarray, latitude_reference: float) -> np.ndarray:
    return np.column_stack((points[:, 0] * np.cos(np.deg2rad(latitude_reference)), points[:, 1]))


def read_pickups(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return np.asarray([(float(row["lng"]), float(row["lat"])) for row in csv.DictReader(handle, delimiter="\t")], dtype=float)


def cluster_stations(node_xy: np.ndarray, k: int) -> tuple[KMeans, np.ndarray, np.ndarray]:
    coordinates = projected(node_xy, float(np.mean(node_xy[:, 1])))
    model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(coordinates)
    stations = []
    for region in range(k):
        members = np.flatnonzero(model.labels_ == region)
        stations.append(members[int(np.argmin(pairwise_distances(coordinates[members]).sum(axis=1)))])
    return model, model.labels_, np.asarray(stations, dtype=int)


def save_centers(path: Path, station_indices: np.ndarray, node_ids: list[str], node_xy: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(("region_id", "node_id", "lng", "lat"))
        for region_id, index in enumerate(station_indices, start=1):
            writer.writerow((region_id, node_ids[index], node_xy[index, 0], node_xy[index, 1]))


def save_region_nodes(path: Path, labels: np.ndarray, node_ids: list[str], node_xy: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("region_id", "node_id", "lng", "lat"))
        for node_index, region in enumerate(labels):
            writer.writerow((int(region) + 1, node_ids[node_index], node_xy[node_index, 0], node_xy[node_index, 1]))


def pickup_ticks(maximum: int) -> tuple[list[int], list[str]]:
    """Use 1/2/5 × 10^n intervals; labels remain compact K values."""
    if maximum <= 0:
        return [0], ["0"]
    raw_step = maximum / 4
    base = 10 ** floor(log10(raw_step))
    step = next(multiplier * base for multiplier in (1, 2, 5, 10) if multiplier * base >= raw_step)
    ticks = list(range(0, int(ceil(maximum / step) * step) + 1, int(step)))
    return ticks, ["0" if value == 0 else f"{value // 1000}K" for value in ticks]


def draw(graph, node_ids, node_xy, labels, station_indices, pickup_counts, output_path, show) -> None:
    figure, axis = plt.subplots(figsize=(11, 9))
    index = {node_id: position for position, node_id in enumerate(node_ids)}
    region_lines = defaultdict(list)
    for left, right in graph.edges():
        region_lines[int(labels[index[str(left)]])].append((node_xy[index[str(left)]], node_xy[index[str(right)]]))
    colors = plt.cm.tab20(np.linspace(0, 1, max(20, len(station_indices))))
    for region, lines in region_lines.items():
        axis.add_collection(LineCollection(lines, colors=[colors[region % len(colors)]], linewidths=0.35, alpha=0.72, zorder=1))
    marker = axis.scatter(node_xy[station_indices, 0], node_xy[station_indices, 1], c=pickup_counts,
                          cmap="Oranges", norm=Normalize(0, max(1, int(pickup_counts.max()))), s=58,
                          edgecolors="black", linewidths=0.45, zorder=3, label="Station")
    colorbar = figure.colorbar(marker, ax=axis, shrink=0.82, pad=0.02)
    ticks, labels_for_ticks = pickup_ticks(int(pickup_counts.max()))
    colorbar.set_ticks(ticks); colorbar.set_ticklabels(labels_for_ticks)
    low, high = node_xy.min(axis=0), node_xy.max(axis=0)
    axis.set_xlim(low[0] - (high[0] - low[0]) * 0.035, high[0] + (high[0] - low[0]) * 0.035)
    axis.set_ylim(low[1] - (high[1] - low[1]) * 0.035, high[1] + (high[1] - low[1]) * 0.035)
    axis.set_xticks([121.20, 121.40, 121.60, 121.80])
    axis.set_yticks([31.10, 31.20, 31.30, 31.40, 31.50])
    axis.set_xlabel("Longitude", fontsize=25); axis.set_ylabel("Latitude", fontsize=25)
    axis.set_aspect("auto"); axis.legend(loc="upper right")
    figure.tight_layout(pad=1.4); figure.savefig(output_path, dpi=400)
    if show: plt.show()
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw Shanghai K-means service regions and stations")
    parser.add_argument("--regions", type=int, default=50)
    parser.add_argument("--pickup-file", type=Path, default=PICKUP_FILE)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    graph = nx.read_graphml(ROOT / "shanghai.graphml")
    node_ids = [str(node) for node in graph.nodes]
    node_xy = np.asarray([(float(graph.nodes[node]["x"]), float(graph.nodes[node]["y"])) for node in graph.nodes])
    model, labels, stations = cluster_stations(node_xy, args.regions)
    pickup_labels = model.predict(projected(read_pickups(args.pickup_file), float(np.mean(node_xy[:, 1]))))
    pickup_counts = np.bincount(pickup_labels, minlength=args.regions)
    save_centers(ROOT / "regions" / "region_centers.data", stations, node_ids, node_xy)
    region_nodes_path = ROOT / "regions" / "region_nodes.data"
    save_region_nodes(region_nodes_path, labels, node_ids, node_xy)
    output = args.output or ROOT / f"shanghai_{args.regions}_regions.png"
    draw(graph, node_ids, node_xy, labels, stations, pickup_counts, output, args.show)
    print(f"regions={args.regions}; pickup_total={pickup_counts.sum()}; pickup_per_region=[{pickup_counts.min()}, {pickup_counts.max()}]; stations={ROOT / 'regions' / 'region_centers.data'}; nodes={region_nodes_path}; figure={output}")


if __name__ == "__main__":
    main()
