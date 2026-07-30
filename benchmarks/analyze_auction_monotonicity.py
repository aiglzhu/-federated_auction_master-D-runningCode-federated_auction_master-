"""Paired-noise contribution-aware auction monotonicity analysis."""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))

from config import AuctionConfig  # noqa: E402
from utility import contribution_aware_cost_v1  # noqa: E402


def analyze(
    *,
    seed: int,
    draws: int,
    contribution_levels: tuple[float, ...],
) -> dict[str, object]:
    if draws <= 0:
        raise ValueError("draws must be positive")
    if (
        not contribution_levels
        or tuple(sorted(contribution_levels)) != contribution_levels
        or any(not 0.0 <= value <= 1.0 for value in contribution_levels)
    ):
        raise ValueError(
            "contribution levels must be sorted probabilities"
        )
    rng = np.random.default_rng(seed)
    config = AuctionConfig()
    origin_budget = 20.0
    shared_noise = rng.laplace(0.0, 0.75, size=draws)
    competitor_noise = rng.laplace(0.0, 0.75, size=draws)
    competitor_costs = tuple(
        contribution_aware_cost_v1(
            origin_budget_amount=origin_budget,
            noisy_candidate_cost_amount=10.0 + float(noise),
            potential_quality=0.5,
            service_reliability=0.9,
            bounded_contribution=0.5,
            potential_quality_weight=(
                origin_budget
                * config.contribution_aware_quality_weight
            ),
            reliability_weight=(
                origin_budget
                * config.contribution_aware_reliability_weight
            ),
            contribution_weight=(
                origin_budget
                * config.contribution_aware_contribution_weight
            ),
        )[1]
        for noise in competitor_noise
    )
    buckets: list[dict[str, object]] = []
    previous_costs: tuple[float, ...] | None = None
    previous_wins: tuple[bool, ...] | None = None
    for contribution in contribution_levels:
        candidate_costs = tuple(
            contribution_aware_cost_v1(
                origin_budget_amount=origin_budget,
                noisy_candidate_cost_amount=10.0 + float(noise),
                potential_quality=0.5,
                service_reliability=0.9,
                bounded_contribution=contribution,
                potential_quality_weight=(
                    origin_budget
                    * config.contribution_aware_quality_weight
                ),
                reliability_weight=(
                    origin_budget
                    * config.contribution_aware_reliability_weight
                ),
                contribution_weight=(
                    origin_budget
                    * config.contribution_aware_contribution_weight
                ),
            )[1]
            for noise in shared_noise
        )
        wins = tuple(
            candidate <= competitor
            for candidate, competitor in zip(
                candidate_costs,
                competitor_costs,
                strict=True,
            )
        )
        if previous_costs is not None and any(
            current > previous + 1e-12
            for current, previous in zip(
                candidate_costs,
                previous_costs,
                strict=True,
            )
        ):
            raise AssertionError(
                "paired contribution increase raised effective cost"
            )
        if previous_wins is not None and any(
            was_winner and not is_winner
            for was_winner, is_winner in zip(
                previous_wins,
                wins,
                strict=True,
            )
        ):
            raise AssertionError(
                "paired contribution increase lost a prior win"
            )
        win_count = sum(wins)
        lower, upper = _wilson_interval(win_count, draws)
        buckets.append(
            {
                "bounded_contribution": contribution,
                "win_count": win_count,
                "draw_count": draws,
                "win_probability": win_count / draws,
                "wilson_95_ci": [lower, upper],
            }
        )
        previous_costs = candidate_costs
        previous_wins = wins
    return {
        "schema_version": 1,
        "method": "paired_laplace_common_random_numbers",
        "seed": seed,
        "draws": draws,
        "monotonic": True,
        "buckets": buckets,
    }


def _wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    z = 1.959963984540054
    estimate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (estimate + z * z / (2.0 * trials)) / denominator
    radius = (
        z
        * sqrt(
            estimate * (1.0 - estimate) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument(
        "--levels",
        type=float,
        nargs="+",
        default=(0.0, 0.25, 0.5, 0.75, 1.0),
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = analyze(
        seed=args.seed,
        draws=args.draws,
        contribution_levels=tuple(args.levels),
    )
    serialized = json.dumps(
        report,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
