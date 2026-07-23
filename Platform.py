"""Run Chengdu dynamic-EV FLTA baseline with bid-or-not fixed to one."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from flta.data import load_chengdu_platforms
from flta.engine import FLTAConfig, FLTAEngine
from flta.federated import FederatedBidPolicy


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Chengdu dynamic-EV parcel assignment")
    parser.add_argument("--experiment-config", type=Path, default=ROOT / "config" / "experiment.json")
    parser.add_argument("--batches", type=int, default=None, help="maximum continuous batches")
    parser.add_argument("--verbose-batches", action="store_true")
    parser.add_argument("--rl-model", type=Path, help="trained FA2C bid-or-not checkpoint")
    args = parser.parse_args()
    with args.experiment_config.open("r", encoding="utf-8") as handle:
        experiment = json.load(handle)
    dataset, ev, parcel, simulation, output, auction = (
        experiment["dataset"], experiment["ev"], experiment["parcel"], experiment["simulation"], experiment["output"], experiment["auction"]
    )
    platforms, _, router = load_chengdu_platforms(
        ROOT, dataset["platforms"], dataset["pickup_days_per_platform"], dataset["vehicles_per_platform"],
        ev["max_carrying_capacity"], ev["initial_dropoff_load"], ev["service_radius_km"],
        parcel["pickup_deadline_s"], parcel["pickup_fare"], parcel["dropoff_deadline_s"], parcel["dropoff_fare"],
        experiment.get("initialization"),
    )
    config = FLTAConfig(
        batch_size_s=simulation["batch_size_s"], speed_km_per_s=simulation["ev_max_speed_km_per_s"],
        cost_per_km=simulation["cost_per_km"], training_log_path=output["training_log_path"],
        basic_fare=auction["basic_fare"], revenue_sharing_ratio=auction["revenue_sharing_ratio"],
        predefined_threshold_t_bar_d_s=experiment["location_obfuscation"]["predefined_threshold_t_bar_d_s"],
        platform_preferences=auction["platform_preferences"],
    )
    policy = FederatedBidPolicy.load(args.rl_model) if args.rl_model else None
    engine = FLTAEngine(platforms, router, config, policy)
    results = engine.run_continuous(args.batches)
    if args.verbose_batches:
        for result in results:
            print(f"batch={result.batch_index}: scheduled={len(result.local_assignments) + len(result.cross_platform_assignments)}, pickup_done={len(result.completed_pickups)}, dropoff_done={len(result.completed_dropoffs)}, deferred={len(result.deferred_parcels)}, expired={len(result.expired_parcels)}, time={result.processing_time_s:.4f}s")
    print("experiment metrics:", asdict(engine.metrics()))
    print("training dashboard:", engine.monitor.dashboard_path)


if __name__ == "__main__":
    main()
