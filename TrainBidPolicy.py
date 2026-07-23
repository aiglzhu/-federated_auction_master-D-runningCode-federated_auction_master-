"""Train federated Actor-Critic bid-or-not policy on persisted Chengdu initialization."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from datetime import datetime
from pathlib import Path
import tqdm

import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from flta.data import load_chengdu_platforms
from flta.federated import FA2CConfig, FederatedBidPolicy, train_episode


ROOT = Path(__file__).resolve().parent


def main() -> None:
    print("herer")
    parser = argparse.ArgumentParser(description="Train federated Actor-Critic bid-or-not policy")
    parser.add_argument("--experiment-config", type=Path, default=ROOT / "config" / "experiment.json")
    parser.add_argument("--rl-config", type=Path, default=ROOT / "config" / "rl_settings.json")
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()
    experiment = json.loads(args.experiment_config.read_text(encoding="utf-8"))
    values = json.loads(args.rl_config.read_text(encoding="utf-8"))
    values.pop("_comment", None)
    configured_episodes = values.pop("episodes")
    episodes = args.episodes or configured_episodes
    max_tasks = values.pop("max_tasks_per_episode", None)
    model_path = ROOT / values.pop("model_path")
    figure_path = ROOT / values.pop("figure_path")
    tensorboard_path = ROOT / values.pop("tensorboard_log_dir")
    raw_metrics_path = ROOT / experiment["output"]["raw_metrics_path"]
    dataset, ev, parcel, simulation, auction = (
        experiment["dataset"], experiment["ev"], experiment["parcel"], experiment["simulation"], experiment["auction"]
    )
    window = experiment.get("initialization", {})
    print(f"initializing real pickup data: {window.get('pickup_start_hour', 0):02d}:00 for {window.get('pickup_duration_s', 86400) / 3600:g} hours", flush=True)
    base_platforms, _, router = load_chengdu_platforms(
        ROOT, dataset["platforms"], dataset["pickup_days_per_platform"], dataset["vehicles_per_platform"],
        ev["max_carrying_capacity"], ev["initial_dropoff_load"], ev["service_radius_km"],
        parcel["pickup_deadline_s"], parcel["pickup_fare"], parcel["dropoff_deadline_s"], parcel["dropoff_fare"], experiment.get("initialization"),
    )
    acceleration = experiment["acceleration"]
    router.prepare_landmarks(acceleration["landmark_count"])
    print(f"initialization complete: pickup_tasks={sum(len(platform.local_parcels) for platform in base_platforms)}", flush=True)
    policy = FederatedBidPolicy(FA2CConfig(**values), [platform.platform_id for platform in base_platforms])
    start_minutes = int(window.get("pickup_start_hour", 0)) * 60
    end_minutes = start_minutes + int(window.get("pickup_duration_s", 86400)) // 60
    run_name = datetime.now().strftime(
        f"fa2c_{start_minutes // 60:02d}{start_minutes % 60:02d}to{end_minutes // 60:02d}{end_minutes % 60:02d}_%Y%m%d_%H%M%S"
    )
    tensorboard_run_path = tensorboard_path / run_name
    writer = SummaryWriter(str(tensorboard_run_path), flush_secs=5)
    raw_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    raw_metrics_fields = ["episode", "total_utility", "completed_tasks", "economic_utility", "public_welfare", "overall_bid_rate"]
    for platform_id in (f"P{index}" for index in range(1, dataset["platforms"] + 1)):
        raw_metrics_fields.extend(
            f"{platform_id}_{name}" for name in ("actor_loss", "critic_loss", "reward", "total_reward", "bid_rate", "bids", "decisions")
        )
    history = []
    with raw_metrics_path.open("w", encoding="utf-8", newline="") as raw_metrics_file:
        raw_metrics_writer = csv.DictWriter(raw_metrics_file, fieldnames=raw_metrics_fields)
        raw_metrics_writer.writeheader()
        with tqdm(total=episodes, desc="training episodes", unit="episode", dynamic_ncols=True) as episode_progress:
            for episode in range(episodes):
                batch_progress = tqdm(total=0, desc=f"episode {episode + 1} batches", unit="batch", leave=False, dynamic_ncols=True)

                def update_batch_progress(completed: int, total: int) -> None:
                    batch_progress.total = total
                    batch_progress.update(completed - batch_progress.n)

                try:
                    stats = train_episode(
                        policy, {platform.platform_id: platform for platform in copy.deepcopy(base_platforms)}, router,
                        simulation["ev_max_speed_km_per_s"], simulation["cost_per_km"], simulation["batch_size_s"],
                        auction["basic_fare"], auction["revenue_sharing_ratio"], auction["platform_preferences"], max_tasks,
                        update_batch_progress, top_k_ev=acceleration["top_k_ev"], candidate_pool_size=acceleration["candidate_ev_pool_size"],
                    )
                finally:
                    batch_progress.close()
                stats["episode"] = episode + 1
                total_bids = sum(metrics["bids"] for metrics in stats["platforms"].values())
                total_decisions = sum(metrics["decisions"] for metrics in stats["platforms"].values())
                stats["overall_bid_rate"] = total_bids / max(1, total_decisions)
                history.append(stats)
                raw_metrics_row = {name: stats[name] for name in ("episode", "total_utility", "completed_tasks", "economic_utility", "public_welfare", "overall_bid_rate")}
                for platform_id, metrics in stats["platforms"].items():
                    raw_metrics_row.update({
                        f"{platform_id}_actor_loss": metrics["mean_actor_loss"], f"{platform_id}_critic_loss": metrics["mean_critic_loss"],
                    f"{platform_id}_reward": metrics["mean_reward"], f"{platform_id}_total_reward": metrics["total_reward"],
                    f"{platform_id}_bid_rate": metrics["bid_rate"], f"{platform_id}_bids": metrics["bids"], f"{platform_id}_decisions": metrics["decisions"],
                    })
                raw_metrics_writer.writerow(raw_metrics_row); raw_metrics_file.flush()
                writer.add_scalar("federation/total_utility", stats["total_utility"], episode + 1)
                writer.add_scalar("federation/public_welfare", stats["public_welfare"], episode + 1)
                writer.add_scalar("federation/overall_bid_rate", stats["overall_bid_rate"], episode + 1)
                for platform_id, metrics in stats["platforms"].items():
                    writer.add_scalar(f"platform/{platform_id}/actor_loss", metrics["mean_actor_loss"], episode + 1)
                    writer.add_scalar(f"platform/{platform_id}/critic_loss", metrics["mean_critic_loss"], episode + 1)
                    writer.add_scalar(f"platform/{platform_id}/reward", metrics["mean_reward"], episode + 1)
                    writer.add_scalar(f"platform/{platform_id}/total_reward", metrics["total_reward"], episode + 1)
                    writer.add_scalar(f"platform/{platform_id}/bid_rate", metrics["bid_rate"], episode + 1)
                report = " ".join(
                    f"{platform_id}:loss=({metrics['mean_actor_loss']:.4f},{metrics['mean_critic_loss']:.4f}) reward={metrics['mean_reward']:.3f} bid_rate={metrics['bid_rate']:.3f}"
                    for platform_id, metrics in stats["platforms"].items()
                )
                print(f"episode={episode + 1} total_utility={stats['total_utility']:.3f} overall_bid_rate={stats['overall_bid_rate']:.3f} {report}", flush=True)
                episode_progress.update(1)
    policy.save(model_path)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    for platform_id in sorted(history[0]["platforms"]):
        axes[0].plot([row["episode"] for row in history], [row["platforms"][platform_id]["mean_actor_loss"] for row in history], label=f"{platform_id} actor")
        axes[0].plot([row["episode"] for row in history], [row["platforms"][platform_id]["mean_critic_loss"] for row in history], linestyle="--", label=f"{platform_id} critic")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    for platform_id in sorted(history[0]["platforms"]):
        axes[1].plot([row["episode"] for row in history], [row["platforms"][platform_id]["mean_reward"] for row in history], label=f"{platform_id} reward")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[2].plot([row["episode"] for row in history], [row["total_utility"] for row in history], label="total utility")
    axes[2].legend(); axes[2].grid(alpha=0.3)
    for platform_id in sorted(history[0]["platforms"]):
        axes[3].plot([row["episode"] for row in history], [row["platforms"][platform_id]["bid_rate"] for row in history], label=f"{platform_id} bid rate")
    axes[3].plot([row["episode"] for row in history], [row["overall_bid_rate"] for row in history], color="black", linewidth=2, label="overall bid rate")
    axes[3].legend(); axes[3].grid(alpha=0.3); axes[3].set_xlabel("episode")
    figure.tight_layout(); figure.savefig(figure_path, dpi=160); plt.close(figure)
    writer.add_hparams(values, {"hparam/final_total_utility": history[-1]["total_utility"]})
    writer.close()
    print("model:", model_path)
    print("figure:", figure_path)
    print("raw metrics:", raw_metrics_path)
    print("tensorboard:", tensorboard_run_path)


if __name__ == "__main__":
    main()
