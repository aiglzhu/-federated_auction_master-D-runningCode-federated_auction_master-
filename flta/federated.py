"""Federated Actor-Critic (FA2C) bid-or-not policy for public-parcel batches."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import exp
from pathlib import Path
from typing import Callable, Dict, Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .matching import RegionEVIndex, advance_vehicle, assign_parcels, best_insertion
from .models import Parcel, Platform
from .router import RoadRouter


@dataclass(frozen=True)
class FA2CConfig:
    state_dim: int = 10
    hidden_dim: int = 64
    latent_dim: int = 16
    actor_learning_rate: float = 0.001
    critic_learning_rate: float = 0.001
    discount: float = 0.95
    entropy_coefficient: float = 0.01
    gradient_clip_norm: float = 5.0
    federation_interval: int = 10
    fusion_sensitivity_threshold: float = 2.0
    fusion_temperature: float = 1.0
    fare_normalizer: float = 20.0
    deadline_normalizer_s: int = 900
    seed: int = 23


class ActorCriticNetwork(nn.Module):
    def __init__(self, config: FA2CConfig) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(config.state_dim, config.hidden_dim), nn.ReLU(),
            nn.Linear(config.hidden_dim, config.latent_dim), nn.ReLU(),
        )
        self.actor = nn.Linear(config.latent_dim, 1)
        self.critic = nn.Sequential(nn.Linear(config.latent_dim, config.hidden_dim), nn.ReLU(), nn.Linear(config.hidden_dim, 1))

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(states)
        return self.actor(latent).squeeze(-1), self.critic(latent.mean(dim=0, keepdim=True)).squeeze()


class LocalFA2CAgent:
    def __init__(self, config: FA2CConfig, seed: int, device: torch.device) -> None:
        self.config, self.device = config, device
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.model = ActorCriticNetwork(config).to(device)
        self.policy_optimizer = torch.optim.Adam(
            list(self.model.encoder.parameters()) + list(self.model.actor.parameters()), lr=config.actor_learning_rate,
        )
        self.critic_optimizer = torch.optim.Adam(self.model.critic.parameters(), lr=config.critic_learning_rate)
        self.local_examples = 0

    def actions(self, states: np.ndarray, training: bool) -> np.ndarray:
        if not len(states):
            return np.empty(0, dtype=np.int64)
        with torch.no_grad():
            logits, _ = self.model(torch.as_tensor(states, dtype=torch.float32, device=self.device))
            probabilities = torch.sigmoid(logits).cpu().numpy()
        return (self.rng.random(len(probabilities)) < probabilities).astype(np.int64) if training else (probabilities >= 0.5).astype(np.int64)

    def learn(self, states: np.ndarray, actions: np.ndarray, reward: float, next_states: np.ndarray, done: bool) -> tuple[float, float] | None:
        if not len(states):
            return None
        current = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        following = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        selected = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        logits, value = self.model(current)
        with torch.no_grad():
            _, next_value = self.model(following)
            target = torch.tensor(reward, dtype=torch.float32, device=self.device) + (0.0 if done else self.config.discount * next_value)
        advantage = target - value
        distribution = torch.distributions.Bernoulli(logits=logits)
        actor_loss = -(distribution.log_prob(selected).sum() * advantage.detach()) - self.config.entropy_coefficient * distribution.entropy().sum()
        critic_value = self.model.critic(self.model.encoder(current).detach().mean(dim=0, keepdim=True)).squeeze()
        critic_loss = F.mse_loss(critic_value, target)
        self.policy_optimizer.zero_grad(); actor_loss.backward(); torch.nn.utils.clip_grad_norm_(list(self.model.encoder.parameters()) + list(self.model.actor.parameters()), self.config.gradient_clip_norm); self.policy_optimizer.step()
        self.critic_optimizer.zero_grad(); critic_loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.critic.parameters(), self.config.gradient_clip_norm); self.critic_optimizer.step()
        self.local_examples += 1
        return float(actor_loss.item()), float(critic_loss.item())

    def actor_vector(self) -> torch.Tensor:
        return torch.cat([parameter.detach().cpu().flatten() for parameter in self.model.actor.parameters()])

    def set_actor(self, vector: torch.Tensor) -> None:
        offset = 0
        with torch.no_grad():
            for parameter in self.model.actor.parameters():
                size = parameter.numel()
                parameter.copy_(vector[offset:offset + size].view_as(parameter).to(self.device))
                offset += size


class FederatedBidPolicy:
    def __init__(self, config: FA2CConfig, platform_ids: Iterable[str], seed: int | None = None, device: str | None = None) -> None:
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        initial_seed = config.seed if seed is None else seed
        self.agents = {platform_id: LocalFA2CAgent(config, initial_seed + index, self.device) for index, platform_id in enumerate(sorted(platform_ids))}
        self.global_actor = torch.stack([agent.actor_vector() for agent in self.agents.values()]).mean(0)
        for agent in self.agents.values():
            agent.set_actor(self.global_actor)
        self.round_bases = {platform_id: self.global_actor.clone() for platform_id in self.agents}
        self.round_index = 0

    def state_batch(self, platform: Platform, parcels: list[Parcel], now: int) -> np.ndarray:
        vehicles = platform.vehicles
        maximum_capacity = max(1, sum(vehicle.max_capacity for vehicle in vehicles))
        available = sum(vehicle.remaining_capacity > 0 for vehicle in vehicles)
        remaining_capacity = sum(vehicle.remaining_capacity for vehicle in vehicles)
        arrived = [item for item in platform.local_parcels if item.arrival_time <= now]
        local_count = len(arrived)
        region_counts: dict[str, int] = {}
        deadline_sum = 0.0; local_revenue_proxy = 0.0
        for item in arrived:
            region_counts[item.node_id] = region_counts.get(item.node_id, 0) + 1
            deadline_sum += max(0, item.deadline - now)
            local_revenue_proxy += item.fare
        average_deadline = deadline_sum / local_count if local_count else self.config.deadline_normalizer_s
        rows = []
        for parcel in parcels:
            region_vehicles = sum(vehicle.current_node == parcel.node_id and vehicle.remaining_capacity > 0 for vehicle in vehicles)
            slack = max(0, parcel.deadline - now)
            rows.append((
                min(1.0, local_count / 500.0), min(1.0, region_counts.get(parcel.node_id, 0) / max(1, local_count)),
                available / max(1, len(vehicles)), region_vehicles / max(1, len(vehicles)),
                remaining_capacity / maximum_capacity, min(1.0, average_deadline / self.config.deadline_normalizer_s),
                min(1.0, slack / self.config.deadline_normalizer_s), min(1.0, parcel.fare / self.config.fare_normalizer),
                min(1.0, local_revenue_proxy / (self.config.fare_normalizer * max(1, len(vehicles)))),
                (now % 86400) / 86400,
            ))
        return np.asarray(rows, dtype=np.float32).reshape((-1, self.config.state_dim)) if rows else np.empty((0, self.config.state_dim), dtype=np.float32)

    def should_bid_batch(self, platform: Platform, parcels: list[Parcel], now: int) -> dict[str, bool]:
        actions = self.agents[platform.platform_id].actions(self.state_batch(platform, parcels, now), training=False)
        return {parcel.parcel_id: bool(action) for parcel, action in zip(parcels, actions)}

    def should_bid(self, platform: Platform, parcel: Parcel, now: int) -> bool:
        return self.should_bid_batch(platform, [parcel], now)[parcel.parcel_id]

    @staticmethod
    def _mask(size: int, left: str, right: str, round_index: int) -> torch.Tensor:
        seed = int.from_bytes(sha256(f"{min(left, right)}:{max(left, right)}:{round_index}".encode()).digest()[:8], "little")
        return torch.randn(size, generator=torch.Generator().manual_seed(seed)) * 0.01

    def federate(self) -> None:
        participants = {key: agent for key, agent in self.agents.items() if agent.local_examples}
        if not participants:
            return
        self.round_index += 1
        total_examples = sum(agent.local_examples for agent in participants.values())
        updates = {key: agent.local_examples * (agent.actor_vector() - self.round_bases[key]) for key, agent in participants.items()}
        masked = {key: value.clone() for key, value in updates.items()}
        platform_ids = sorted(masked)
        for index, left in enumerate(platform_ids):
            for right in platform_ids[index + 1:]:
                mask = self._mask(self.global_actor.numel(), left, right, self.round_index)
                masked[left] += mask; masked[right] -= mask
        self.global_actor += torch.stack(list(masked.values())).sum(0) / total_examples
        for platform_id, agent in participants.items():
            local_actor = agent.actor_vector()
            divergence = float(torch.linalg.vector_norm(local_actor - self.global_actor))
            coefficient = 1.0 / (1.0 + exp(min(30.0, self.config.fusion_temperature * (divergence - self.config.fusion_sensitivity_threshold))))
            fused = (1.0 - coefficient) * local_actor + coefficient * self.global_actor
            agent.set_actor(fused)
            self.round_bases[platform_id] = fused.clone()
            agent.local_examples = 0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.config), "platform_ids": list(self.agents), "models": {key: agent.model.state_dict() for key, agent in self.agents.items()}}, path)

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> "FederatedBidPolicy":
        saved = torch.load(path, map_location=device or ("cuda" if torch.cuda.is_available() else "cpu"))
        policy = cls(FA2CConfig(**saved["config"]), saved["platform_ids"], device=device)
        for key, state in saved["models"].items():
            policy.agents[key].model.load_state_dict(state)
        return policy


def clone_platforms_for_episode(platforms: Iterable[Platform]) -> Dict[str, Platform]:
    """Clone mutable platform/EV state while sharing immutable parcel values."""
    cloned: Dict[str, Platform] = {}
    for platform in platforms:
        vehicles = [
            replace(
                vehicle,
                schedule=list(vehicle.schedule),
                active_path=list(vehicle.active_path),
                reload_dropoff_templates=list(vehicle.reload_dropoff_templates),
            )
            for vehicle in platform.vehicles
        ]
        cloned[platform.platform_id] = replace(
            platform,
            vehicles=vehicles,
            local_parcels=list(platform.local_parcels),
        )
    return cloned


def _batch_tasks(platforms: Dict[str, Platform], batch_size_s: int, max_tasks: int | None) -> list[tuple[int, dict[str, list[Parcel]]]]:
    tasks = sorted((parcel for platform in platforms.values() for parcel in platform.local_parcels), key=lambda parcel: parcel.arrival_time)
    if max_tasks is not None and len(tasks) > max_tasks:
        indices = np.linspace(0, len(tasks) - 1, num=max_tasks, dtype=int)
        tasks = [tasks[index] for index in indices]
    batches: dict[int, dict[str, list[Parcel]]] = {}
    for parcel in tasks:
        batch_start = parcel.arrival_time - (parcel.arrival_time % batch_size_s)
        batches.setdefault(batch_start, {platform_id: [] for platform_id in platforms})[parcel.source_platform_id].append(parcel)
    return sorted(batches.items())


def train_episode(policy: FederatedBidPolicy, platforms: Dict[str, Platform], router: RoadRouter, speed_km_per_s: float,
                  cost_per_km: float, batch_size_s: int, basic_fare: float, revenue_sharing_ratio: float,
                  platform_preferences: dict, max_tasks: int | None = None,
                  progress_callback: Callable[[int, int], None] | None = None, top_k_ev: int | None = None,
                  candidate_pool_size: int | None = None) -> dict:
    platform_metrics = {key: {"actor_losses": [], "critic_losses": [], "rewards": [], "bids": 0, "decisions": 0,
                              "completed_tasks": 0, "economic_utility": 0.0}
                        for key in platforms}
    public_welfare = 0.0; batches_seen = 0
    region_indexes = {platform_id: RegionEVIndex(platform.vehicles, router) for platform_id, platform in platforms.items()}
    batches = _batch_tasks(platforms, batch_size_s, max_tasks)
    for now, arrivals in batches:
        batches_seen += 1
        for platform in platforms.values():
            for vehicle in platform.vehicles:
                if vehicle.schedule:
                    advance_vehicle(vehicle, now, router, speed_km_per_s)
                else:
                    vehicle.last_update_time = now
        for platform_id, platform in platforms.items():
            region_indexes[platform_id].refresh(platform.vehicles)
        local_rewards = {platform_id: 0.0 for platform_id in platforms}
        public: list[Parcel] = []
        for platform_id, platform in platforms.items():
            assignments, residuals = assign_parcels(platform, arrivals[platform_id], now, router, speed_km_per_s, cost_per_km, top_k_ev=top_k_ev, candidate_index=region_indexes[platform_id], candidate_pool_size=candidate_pool_size)
            local_rewards[platform_id] = sum(assignment.utility for assignment in assignments)
            platform_metrics[platform_id]["completed_tasks"] += len(assignments)
            platform_metrics[platform_id]["economic_utility"] += local_rewards[platform_id]
            public.extend(residuals)
        if not public:
            for platform_id, reward in local_rewards.items():
                platform_metrics[platform_id]["rewards"].append(reward)
            if progress_callback:
                progress_callback(batches_seen, len(batches))
            continue
        states = {key: policy.state_batch(platform, public, now) for key, platform in platforms.items()}
        actions = {key: policy.agents[key].actions(value, training=True) for key, value in states.items()}
        cross_rewards = {key: 0.0 for key in platforms}
        for parcel_index, parcel in enumerate(public):
            candidates = []
            for platform_id, platform in platforms.items():
                if platform_id == parcel.source_platform_id or not actions[platform_id][parcel_index]:
                    continue
                pool = region_indexes[platform_id].nearest(parcel.location, candidate_pool_size)
                ranked = [
                    (router.lower_bound_distance(vehicle.current_node, parcel.node_id), vehicle)
                    for vehicle in pool
                    if vehicle.remaining_capacity > 0
                ]
                ranked.sort(key=lambda item: item[0])
                feasible = []
                for lower_bound, vehicle in ranked[:top_k_ev]:
                    if not vehicle.active_path and now + lower_bound / speed_km_per_s > parcel.deadline:
                        continue
                    candidate = best_insertion(vehicle, parcel, now, router, speed_km_per_s)
                    if candidate is not None:
                        feasible.append((*candidate, platform, vehicle))
                if not feasible:
                    continue
                distance, insertion_index, _, vehicle = min(feasible, key=lambda item: item[0])
                preference = platform_preferences[platform_id]
                potential = sum(vehicle.remaining_capacity > 0 for vehicle in platform.vehicles) / max(1, len(platform.vehicles))
                bid = basic_fare + (float(preference["alpha_potential_quality"]) * potential + float(preference["beta_historical_quality"]) * float(preference["historical_service_quality"])) * revenue_sharing_ratio * parcel.fare
                candidates.append((bid, distance, insertion_index, platform, vehicle))
            if candidates:
                candidates.sort(key=lambda item: item[0])
                bid, distance, insertion_index, winner, vehicle = candidates[0]
                payment = candidates[1][0] if len(candidates) > 1 else bid
                travel_cost = cost_per_km * distance
                if parcel.fare - travel_cost <= 0:
                    continue
                vehicle.schedule.insert(insertion_index, parcel)
                source_utility = parcel.fare - payment
                winner_utility = payment - travel_cost
                cross_rewards[parcel.source_platform_id] += source_utility
                cross_rewards[winner.platform_id] += winner_utility
                platform_metrics[winner.platform_id]["completed_tasks"] += 1
                platform_metrics[parcel.source_platform_id]["economic_utility"] += source_utility
                platform_metrics[winner.platform_id]["economic_utility"] += winner_utility
                public_welfare += parcel.fare - travel_cost
        for platform_id, agent in policy.agents.items():
            reward = local_rewards[platform_id] + cross_rewards[platform_id]
            platform_metrics[platform_id]["rewards"].append(reward)
            result = agent.learn(states[platform_id], actions[platform_id], reward, states[platform_id], False)
            if result is not None:
                actor_loss, critic_loss = result
                platform_metrics[platform_id]["actor_losses"].append(actor_loss)
                platform_metrics[platform_id]["critic_losses"].append(critic_loss)
            platform_metrics[platform_id]["decisions"] += len(actions[platform_id])
            platform_metrics[platform_id]["bids"] += int(actions[platform_id].sum())
        if batches_seen % policy.config.federation_interval == 0:
            policy.federate()
        if progress_callback:
            progress_callback(batches_seen, len(batches))
    policy.federate()
    summaries = {
        platform_id: {
            "mean_actor_loss": float(np.mean(values["actor_losses"])) if values["actor_losses"] else 0.0,
            "mean_critic_loss": float(np.mean(values["critic_losses"])) if values["critic_losses"] else 0.0,
            "mean_reward": float(np.mean(values["rewards"])) if values["rewards"] else 0.0,
            "total_reward": float(sum(values["rewards"])),
            "completed_tasks": int(values["completed_tasks"]),
            "economic_utility": float(values["economic_utility"]),
            "bids": int(values["bids"]),
            "decisions": int(values["decisions"]),
            "bid_rate": values["bids"] / max(1, values["decisions"]),
        }
        for platform_id, values in platform_metrics.items()
    }
    return {"batches": batches_seen, "platforms": summaries,
            "total_utility": sum(values["total_reward"] for values in summaries.values()),
            "completed_tasks": sum(values["completed_tasks"] for values in summaries.values()),
            "economic_utility": sum(values["economic_utility"] for values in summaries.values()),
            "public_welfare": public_welfare, "device": str(policy.device)}
