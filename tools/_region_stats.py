"""Region-partition stats over the real default pools (coordinate-level proxy)."""

from collections import Counter
from dataclasses import replace

import numpy as np

from config import DatasetSplit, ExperimentConfig
from env.Domain import ParcelType
from env.utils.TaskUtils import read_canonical_orders

BASE = ExperimentConfig()


def grid_bounds(orders, inset_ratio):
    longitudes = [p.longitude_deg for o in orders for p in (o.pickup_location, o.dropoff_location)]
    latitudes = [p.latitude_deg for o in orders for p in (o.pickup_location, o.dropoff_location)]
    min_lng, max_lng = min(longitudes), max(longitudes)
    min_lat, max_lat = min(latitudes), max(latitudes)
    lng_span, lat_span = max_lng - min_lng, max_lat - min_lat
    return (
        min_lng + lng_span * inset_ratio,
        min_lat + lat_span * inset_ratio,
        max_lng - lng_span * inset_ratio,
        max_lat - lat_span * inset_ratio,
    )


def cell_of(point, lng_edges, lat_edges):
    lng_idx = np.searchsorted(lng_edges, point.longitude_deg, side="right") - 1
    lat_idx = np.searchsorted(lat_edges, point.latitude_deg, side="right") - 1
    n = len(lng_edges) - 1
    if 0 <= lng_idx < n and 0 <= lat_idx < n:
        return lng_idx * n + lat_idx
    return -1


reference = read_canonical_orders(
    (BASE.paths.dataset_root / BASE.stations.reference_source_file,),
    replace(BASE.dataset, arrival_window_start_s=0, arrival_window_end_s=86_400),
)

for parts in (7, 9, 11, 13, 15):
    bounds = grid_bounds(reference, BASE.stations.station_bounds_inset_ratio)
    lng_edges = np.linspace(bounds[0], bounds[2], num=parts)
    lat_edges = np.linspace(bounds[1], bounds[3], num=parts)
    rows = []
    for platform_id in BASE.platform_ids:
        files = BASE.dataset.source_files_for_platform(
            platform_id,
            DatasetSplit.TRAIN,
        )
        pool = read_canonical_orders(
            tuple(BASE.paths.dataset_root / name for name in files),
            BASE.dataset,
        )
        pickup_cells = Counter()
        dropoff_cells = Counter()
        for order in pool:
            if order.parcel_type is None:
                continue
            is_pickup = order.parcel_type is ParcelType.PICKUP
            cell = cell_of(
                order.pickup_location if is_pickup else order.dropoff_location,
                lng_edges,
                lat_edges,
            )
            if cell < 0:
                continue
            if is_pickup:
                pickup_cells[cell] += 1
            else:
                dropoff_cells[cell] += 1
        occupied = set(pickup_cells) | set(dropoff_cells)
        pickup_values = sorted(pickup_cells.values(), reverse=True)
        rows.append(
            (
                platform_id,
                len(occupied),
                len(pickup_cells),
                int(np.median(list(pickup_cells.values()))) if pickup_cells else 0,
                pickup_values[:5],
                int(np.median(list(dropoff_cells.values()))) if dropoff_cells else 0,
            )
        )
    print(f"parts={parts} cells={(parts - 1) ** 2}")
    for row in rows:
        print(
            f"  {row[0]}: occupied={row[1]}/{ (parts - 1) ** 2} "
            f"pickup_regions={row[2]} median_pickups={row[3]} "
            f"top5={row[4]} median_dropoffs={row[5]}"
        )
