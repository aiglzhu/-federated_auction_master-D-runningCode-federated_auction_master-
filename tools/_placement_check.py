"""End-to-end check: default build succeeds and EV placement matches task spread."""

from collections import Counter

from config import ExperimentConfig
from training.Experiment import ExperimentMethod, build_experiment_runtime


def main() -> None:
    config = ExperimentConfig()
    runtime = build_experiment_runtime(config=config, method=ExperimentMethod.FLTA)
    try:
        prepared = runtime.environment.prepared_splits  # may not exist; fallback below
    except AttributeError:
        prepared = None
    runtime.close()

    # Access prepared splits through a direct preparation instead.
    from env.Environment import Environment

    splits = Environment.prepare_split_bundle_from_config(config)
    for split in splits.by_split:
        prepared = splits.by_split[split]
        print(f"== split {split.value} ==")
        for platform_id in config.platform_ids:
            dataset = prepared.task_partition.datasets[platform_id]
            counts = dict(dataset.region_task_counts)
            vehicles = prepared.initial_vehicles[platform_id]
            placed_regions = Counter(
                vehicle.current_road_node_id for vehicle in vehicles
            )
            station_region = {
                station.road_node_id: station.region_id
                for station in prepared.station_index.stations
            }
            vehicle_regions = Counter(
                station_region[vehicle.current_road_node_id]
                for vehicle in vehicles
            )
            task_regions = set(counts)
            vehicle_regions_set = set(vehicle_regions)
            assert vehicle_regions_set <= task_regions, (
                platform_id,
                vehicle_regions_set - task_regions,
            )
            assert sum(vehicle_regions.values()) == config.ev.vehicles_per_platform
            top_tasks = sorted(counts.items(), key=lambda item: -item[1])[:5]
            top_vehicles = vehicle_regions.most_common(5)
            print(
                f"  {platform_id}: task_regions={len(task_regions)} "
                f"top_tasks={top_tasks} top_ev_regions={top_vehicles}"
            )
    print("PLACEMENT OK")


if __name__ == "__main__":
    main()
