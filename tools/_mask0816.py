"""Mask-conditional action analysis for the release-penalty ablation.

Answers: when LOCAL is legally feasible, does the greedy policy actually
prefer it, or does it still release?  Records (action_mask, action) for
every evaluation decision under each penalty level.
"""

from __future__ import annotations

import json
from pathlib import Path

from env.Domain import ParcelAction
from flta.DDQN import PrivateDDQNAgent
from training.Experiment import ExperimentMethod, build_experiment_runtime

from tools._ablation0816 import EPISODES, EVAL_SEED_OFFSET, build_config

LOCAL = int(ParcelAction.LOCAL)
WAIT = int(ParcelAction.WAIT)
RELEASE = int(ParcelAction.RELEASE)

_RECORDS: list[tuple[tuple[bool, bool, bool], int]] = []
_ORIGINAL_SELECT_ACTION = PrivateDDQNAgent.select_action


def _spy_select_action(
    self,
    *,
    local_observation,
    own_release_history,
    federated_embedding,
    action_mask,
    explore,
):
    action = _ORIGINAL_SELECT_ACTION(
        self,
        local_observation=local_observation,
        own_release_history=own_release_history,
        federated_embedding=federated_embedding,
        action_mask=action_mask,
        explore=explore,
    )
    _RECORDS.append((tuple(action_mask), int(action)))
    return action


PrivateDDQNAgent.select_action = _spy_select_action  # type: ignore[method-assign]


def analyze(penalty: float) -> dict:
    global _RECORDS
    cfg = build_config(penalty, Path("output") / "_ablation0816" / "probe")
    runtime = build_experiment_runtime(
        config=cfg,
        method=ExperimentMethod.FLTA,
    )
    trainer = runtime.trainer
    assert trainer is not None
    try:
        for episode in range(EPISODES):
            trainer.run_episode(
                seed=cfg.master_seed + episode,
                explore=True,
                learning=True,
            )
        _RECORDS = []
        trainer.run_episode(
            seed=cfg.master_seed + EVAL_SEED_OFFSET,
            explore=False,
            learning=False,
        )
        records = _RECORDS
    finally:
        _RECORDS = []
        runtime.close()

    total = len(records)
    legal_local = [record for record in records if record[0][LOCAL]]
    illegal_local = [record for record in records if not record[0][LOCAL]]

    def conditional(records_subset, action_index):
        if not records_subset:
            return 0.0
        return sum(
            record[1] == action_index for record in records_subset
        ) / len(records_subset)

    return {
        "penalty": penalty,
        "total_decisions": total,
        "local_legal_fraction": len(legal_local) / max(1, total),
        "given_local_legal": {
            "local": conditional(legal_local, LOCAL),
            "wait": conditional(legal_local, WAIT),
            "release": conditional(legal_local, RELEASE),
        },
        "given_local_illegal": {
            "wait": conditional(illegal_local, WAIT),
            "release": conditional(illegal_local, RELEASE),
        },
    }


def main() -> None:
    out = []
    for penalty in (0.0, -2.0, -4.0, -6.0):
        row = analyze(penalty)
        out.append(row)
        print(row, flush=True)
    Path("output/_ablation0816/mask_analysis.json").write_text(
        json.dumps(out, indent=2, sort_keys=True),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
