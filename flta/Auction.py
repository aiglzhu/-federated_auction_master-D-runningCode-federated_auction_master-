"""Versioned DP auction and immutable server serving-quality ledger."""

from __future__ import annotations

from dataclasses import replace
from hashlib import blake2b
from math import isfinite, log1p
from types import MappingProxyType
from typing import Iterable, Mapping

from config import AuctionConfig, AuctionMechanism
from env.Domain import (
    Assignment,
    OpaqueAuctionAward,
    OpaqueAuctionLot,
    ParcelLifecycleEvent,
    ParcelStatus,
    ParcelType,
    SealedBidIntent,
    ServingQualityAwardState,
    ServingQualityLedgerState,
    ServingQualityPlatformState,
    ServingQualitySnapshot,
    VerifiedSealedIntent,
)
from utility import (
    clear_cooperation_fee,
    contribution_aware_cost_v1,
    contribution_aware_threshold_payment_v1,
    paper_dp_bid,
    reverse_vickrey_payment,
)


class PaperAuctioneer:
    """Run the configured auction over already-verified opaque intents."""

    __slots__ = ("_config", "_tie_seed")

    def __init__(self, *, config: AuctionConfig, tie_seed: int = 0) -> None:
        config.validate()
        if not isinstance(tie_seed, int):
            raise ValueError("tie_seed must be an integer")
        self._config = config
        self._tie_seed = tie_seed

    def settle(
        self,
        lots: tuple[OpaqueAuctionLot, ...],
        verified_opaque_intents: tuple[VerifiedSealedIntent, ...],
        serving_quality: ServingQualitySnapshot,
    ) -> tuple[OpaqueAuctionAward, ...]:
        if not isinstance(serving_quality, ServingQualitySnapshot):
            raise TypeError(
                "serving_quality must be a ServingQualitySnapshot"
            )
        lots_by_token = self._validate_lots(lots)
        copied_intents = tuple(verified_opaque_intents)
        if any(
            type(intent) is not VerifiedSealedIntent
            or type(intent.server_payload) is not SealedBidIntent
            for intent in copied_intents
        ):
            raise TypeError(
                "auction accepts only VerifiedSealedIntent records with "
                "exactly SealedBidIntent payloads"
            )
        has_quality_offer = tuple(
            intent.server_payload.frozen_offer_amount is not None
            for intent in copied_intents
        )
        if any(has_quality_offer) and not all(has_quality_offer):
            raise ValueError(
                "cannot mix staged quality offers with legacy DP intents"
            )
        quality_offer_mode = all(has_quality_offer)
        if quality_offer_mode:
            return self._settle_frozen_quality_offers(
                lots_by_token=lots_by_token,
                verified_opaque_intents=copied_intents,
            )
        if (
            self._config.mechanism
            is AuctionMechanism.CONTRIBUTION_AWARE_V1
        ):
            return self._settle_contribution_aware_v1(
                lots=lots,
                verified_opaque_intents=copied_intents,
                serving_quality=serving_quality,
            )
        intents_by_lot = self._validate_and_group_intents(
            verified_opaque_intents,
            lots_by_token=lots_by_token,
            serving_quality=serving_quality,
        )
        awards: list[OpaqueAuctionAward] = []
        for parcel_token in sorted(lots_by_token):
            lot = lots_by_token[parcel_token]
            intents = intents_by_lot.get(parcel_token, ())
            if not intents:
                continue
            ranked = sorted(
                (
                    (
                        paper_dp_bid(
                            self._config.basic_fare_amount,
                            self._config.revenue_sharing_ratio,
                            lot.fare_amount,
                            intent.server_payload
                            .noisy_potential_component,
                            intent.server_payload.noisy_beta,
                            serving_quality.scores_by_platform_id[
                                intent.server_payload
                                .bidder_platform_id
                            ],
                        ),
                        intent.server_payload.bidder_platform_id,
                        intent.server_payload.intent_token,
                        intent,
                    )
                    for intent in intents
                ),
                key=lambda item: (item[0], item[1], item[2]),
            )
            winner = ranked[0][3].server_payload
            payment = reverse_vickrey_payment(
                tuple(item[0] for item in ranked)
            )
            awards.append(
                OpaqueAuctionAward(
                    parcel_token=parcel_token,
                    winner_intent_token=winner.intent_token,
                    winner_platform_id=winner.bidder_platform_id,
                    noisy_payment_amount=payment,
                    valid_bidder_count=len(ranked),
                    decision_frame_id=lot.decision_frame_id,
                )
            )
        return tuple(awards)

    def _settle_frozen_quality_offers(
        self,
        *,
        lots_by_token: Mapping[str, OpaqueAuctionLot],
        verified_opaque_intents: tuple[VerifiedSealedIntent, ...],
    ) -> tuple[OpaqueAuctionAward, ...]:
        """Rank frozen quality offers without consulting private state.

        The single reserve and multi-runner-up clearing semantics are frozen
        here.  Exact route feasibility remains a private validation concern;
        neither it nor the obfuscated Region enters the offer or ranking.
        """

        intents_by_lot = self._validate_and_group_intents(
            verified_opaque_intents,
            lots_by_token=lots_by_token,
            serving_quality=None,
        )
        awards: list[OpaqueAuctionAward] = []
        for parcel_token in sorted(lots_by_token):
            lot = lots_by_token[parcel_token]
            intents = intents_by_lot.get(parcel_token, ())
            if not intents:
                continue
            ranked = sorted(
                intents,
                key=lambda item: item.server_payload.frozen_offer_amount,
                reverse=True,
            )
            winner_intent = self._seeded_tie_winner(lot=lot, ranked=ranked)
            winner = winner_intent.server_payload
            offer_amount = winner.frozen_offer_amount
            assert offer_amount is not None
            reserve_amount = (
                lot.fare_amount * self._config.offer_base_ratio
            )
            # P1.1 validates the positive-margin endpoints; this defensive
            # check only rejects incompatible staged inputs rather than
            # synthesising a fallback price.
            if reserve_amount <= 0.0:
                raise ValueError("quality-offer reserve must be positive")
            clearing_amount = clear_cooperation_fee(
                tuple(
                    item.server_payload.frozen_offer_amount
                    for item in ranked
                    if item.server_payload.frozen_offer_amount is not None
                ),
                reserve_amount,
            )
            awards.append(
                OpaqueAuctionAward(
                    parcel_token=parcel_token,
                    winner_intent_token=winner.intent_token,
                    winner_platform_id=winner.bidder_platform_id,
                    # Retained only as an assignment-free P1.2 compatibility
                    # bridge. P1.3 consumes the explicit frozen fields.
                    noisy_payment_amount=clearing_amount,
                    valid_bidder_count=len(ranked),
                    decision_frame_id=lot.decision_frame_id,
                    frozen_winner_offer_amount=offer_amount,
                    clearing_cooperation_fee_amount=clearing_amount,
                )
            )
        return tuple(awards)

    def _seeded_tie_winner(
        self,
        *,
        lot: OpaqueAuctionLot,
        ranked: list[VerifiedSealedIntent],
    ) -> VerifiedSealedIntent:
        """Select equal top offers by a seeded rotation over intent tokens."""

        top_offer = ranked[0].server_payload.frozen_offer_amount
        tied = tuple(
            item
            for item in ranked
            if item.server_payload.frozen_offer_amount == top_offer
        )
        if len(tied) == 1:
            return tied[0]
        ordered_tied = tuple(
            sorted(tied, key=lambda item: item.server_payload.intent_token)
        )
        candidate_set = ",".join(
            sorted(item.server_payload.intent_token for item in ranked)
        )
        rotation_context = (
            "quality-offer-tie-v1|"
            f"{self._tie_seed}|{lot.decision_frame_id}|"
            f"{lot.parcel_token}|{candidate_set}"
        )
        rotation = int.from_bytes(
            blake2b(
                rotation_context.encode("utf-8"), digest_size=8
            ).digest(),
            "big",
        )
        return ordered_tied[rotation % len(ordered_tied)]

    def _settle_contribution_aware_v1(
        self,
        *,
        lots: tuple[OpaqueAuctionLot, ...],
        verified_opaque_intents: tuple[VerifiedSealedIntent, ...],
        serving_quality: ServingQualitySnapshot,
    ) -> tuple[OpaqueAuctionAward, ...]:
        if not isinstance(serving_quality, ServingQualitySnapshot):
            raise TypeError(
                "serving_quality must be a ServingQualitySnapshot"
            )
        lots_by_token = self._validate_lots(lots)
        intents_by_lot = self._validate_and_group_intents(
            verified_opaque_intents,
            lots_by_token=lots_by_token,
            serving_quality=serving_quality,
        )
        awards: list[OpaqueAuctionAward] = []
        for parcel_token in sorted(lots_by_token):
            lot = lots_by_token[parcel_token]
            ranked: list[
                tuple[
                    float,
                    str,
                    str,
                    float,
                    float,
                    VerifiedSealedIntent,
                ]
            ] = []
            for intent in intents_by_lot.get(parcel_token, ()):
                payload = intent.server_payload
                platform_id = payload.bidder_platform_id
                reliability = (
                    serving_quality
                    .service_reliability_by_platform_id[platform_id]
                )
                if reliability < self._config.min_service_reliability:
                    continue
                noisy_cost_proxy = paper_dp_bid(
                    self._config.basic_fare_amount,
                    self._config.revenue_sharing_ratio,
                    lot.fare_amount,
                    payload.noisy_potential_component,
                    payload.noisy_beta,
                    serving_quality.scores_by_platform_id[platform_id],
                )
                if (
                    not isfinite(noisy_cost_proxy)
                    or noisy_cost_proxy < 0.0
                    or noisy_cost_proxy > lot.fare_amount
                ):
                    continue
                bounded_candidate_quality = min(
                    1.0,
                    max(0.0, payload.noisy_potential_component),
                )
                bonus, effective_cost = contribution_aware_cost_v1(
                    origin_budget_amount=lot.fare_amount,
                    noisy_candidate_cost_amount=noisy_cost_proxy,
                    potential_quality=bounded_candidate_quality,
                    service_reliability=reliability,
                    bounded_contribution=(
                        serving_quality
                        .bounded_contributions_by_platform_id[
                            platform_id
                        ]
                    ),
                    potential_quality_weight=(
                        lot.fare_amount
                        * self._config
                        .contribution_aware_quality_weight
                    ),
                    reliability_weight=(
                        lot.fare_amount
                        * self._config
                        .contribution_aware_reliability_weight
                    ),
                    contribution_weight=(
                        lot.fare_amount
                        * self._config
                        .contribution_aware_contribution_weight
                    ),
                )
                ranked.append(
                    (
                        effective_cost,
                        platform_id,
                        payload.intent_token,
                        noisy_cost_proxy,
                        bonus,
                        intent,
                    )
                )
            ranked.sort(key=lambda item: item[:3])
            if not ranked:
                continue
            winner = ranked[0][5].server_payload
            payment = contribution_aware_threshold_payment_v1(
                winner_raw_cost_amount=ranked[0][3],
                winner_bonus_amount=ranked[0][4],
                runner_up_effective_cost_amount=(
                    None if len(ranked) == 1 else ranked[1][0]
                ),
                origin_budget_amount=lot.fare_amount,
            )
            awards.append(
                OpaqueAuctionAward(
                    parcel_token=parcel_token,
                    winner_intent_token=winner.intent_token,
                    winner_platform_id=winner.bidder_platform_id,
                    noisy_payment_amount=payment,
                    valid_bidder_count=len(ranked),
                    decision_frame_id=lot.decision_frame_id,
                )
            )
        return tuple(awards)

    @staticmethod
    def _validate_lots(
        lots: tuple[OpaqueAuctionLot, ...],
    ) -> Mapping[str, OpaqueAuctionLot]:
        copied = tuple(lots)
        if any(not isinstance(lot, OpaqueAuctionLot) for lot in copied):
            raise TypeError("auction lots must be OpaqueAuctionLot records")
        lots_by_token = {lot.parcel_token: lot for lot in copied}
        if len(lots_by_token) != len(copied):
            raise ValueError("auction contains a duplicate lot token")
        if len(
            {
                lot.decision_frame_id
                for lot in copied
            }
        ) > 1:
            raise ValueError("auction lots must share one decision frame")
        return MappingProxyType(lots_by_token)

    @staticmethod
    def _validate_and_group_intents(
        intents: tuple[VerifiedSealedIntent, ...],
        *,
        lots_by_token: Mapping[str, OpaqueAuctionLot],
        serving_quality: ServingQualitySnapshot | None,
    ) -> Mapping[str, tuple[VerifiedSealedIntent, ...]]:
        copied = tuple(intents)
        if any(
            not isinstance(intent, VerifiedSealedIntent)
            for intent in copied
        ):
            raise TypeError(
                "auction accepts only VerifiedSealedIntent records"
            )
        intent_tokens: set[str] = set()
        privacy_query_ids: set[str] = set()
        eligibility_tokens: set[str] = set()
        bidder_lot_pairs: set[tuple[str, str]] = set()
        grouped: dict[str, list[VerifiedSealedIntent]] = {}
        for intent in copied:
            payload = intent.server_payload
            if type(payload) is not SealedBidIntent:
                raise TypeError(
                    "verified intent payload must be exactly SealedBidIntent"
                )
            try:
                lot = lots_by_token[payload.parcel_token]
            except KeyError as error:
                raise ValueError(
                    "verified intent references an unknown auction lot"
                ) from error
            if payload.decision_frame_id != lot.decision_frame_id:
                raise ValueError(
                    "verified intent and lot use different decision frames"
                )
            if (
                serving_quality is not None
                and payload.bidder_platform_id
                not in serving_quality.scores_by_platform_id
            ):
                raise ValueError(
                    "serving-quality ledger lacks a bidder score"
                )
            bidder_lot = (
                payload.parcel_token,
                payload.bidder_platform_id,
            )
            if bidder_lot in bidder_lot_pairs:
                raise ValueError(
                    "one platform submitted duplicate bids for a lot"
                )
            if payload.intent_token in intent_tokens:
                raise ValueError("duplicate sealed intent token")
            if payload.privacy_query_id in privacy_query_ids:
                raise ValueError("duplicate privacy query ID")
            if intent.opaque_eligibility_token in eligibility_tokens:
                raise ValueError("duplicate opaque eligibility token")
            bidder_lot_pairs.add(bidder_lot)
            intent_tokens.add(payload.intent_token)
            privacy_query_ids.add(payload.privacy_query_id)
            eligibility_tokens.add(intent.opaque_eligibility_token)
            grouped.setdefault(payload.parcel_token, []).append(intent)
        return MappingProxyType(
            {
                token: tuple(values)
                for token, values in grouped.items()
            }
        )


_SERVING_QUALITY_LEDGER_STATE_SCHEMA_VERSION = 1


class ServingQualityLedger:
    """Immutable campaign facts and rolling cross-service reliability.

    A service opportunity is counted only after a cross assignment commits.
    It does not represent every eligible or losing auction invitation.
    """

    __slots__ = (
        "_active_assignment_id_by_parcel_id",
        "_assignments_by_id",
        "_awards_by_platform_id",
        "_cold_start_score",
        "_completed_assignment_ids",
        "_contribution_cap",
        "_platform_ids",
        "_service_opportunity_counts_by_platform_id",
        "_served_for_others_awarded_counts_by_platform_id",
        "_served_for_others_completed_counts_by_platform_id",
        "_shared_out_committed_counts_by_platform_id",
        "_version",
        "_window_size",
    )

    def __init__(
        self,
        *,
        platform_ids: Iterable[str],
        window_size: int,
        cold_start_score: float,
        contribution_cap: int = 100,
        _version: int = 0,
        _awards_by_platform_id: (
            Mapping[
                str,
                tuple[ServingQualityAwardState, ...],
            ]
            | None
        ) = None,
        _assignments_by_id: Mapping[str, Assignment] | None = None,
        _active_assignment_id_by_parcel_id: (
            Mapping[str, str] | None
        ) = None,
        _completed_assignment_ids: frozenset[str] = frozenset(),
        _shared_out_committed_counts_by_platform_id: (
            Mapping[str, int] | None
        ) = None,
        _served_for_others_awarded_counts_by_platform_id: (
            Mapping[str, int] | None
        ) = None,
        _served_for_others_completed_counts_by_platform_id: (
            Mapping[str, int] | None
        ) = None,
        _service_opportunity_counts_by_platform_id: (
            Mapping[str, int] | None
        ) = None,
    ) -> None:
        ordered_platform_ids = tuple(sorted(platform_ids))
        if (
            not ordered_platform_ids
            or len(set(ordered_platform_ids))
            != len(ordered_platform_ids)
            or any(
                not isinstance(platform_id, str) or not platform_id
                for platform_id in ordered_platform_ids
            )
        ):
            raise ValueError(
                "serving-quality platform IDs must be unique and non-empty"
            )
        if (
            not isinstance(window_size, int)
            or isinstance(window_size, bool)
            or window_size <= 0
        ):
            raise ValueError("serving-quality window_size must be positive")
        if not 0 <= float(cold_start_score) <= 1:
            raise ValueError("cold_start_score must be in [0, 1]")
        if (
            not isinstance(contribution_cap, int)
            or isinstance(contribution_cap, bool)
            or contribution_cap <= 0
        ):
            raise ValueError(
                "serving-quality contribution_cap must be positive"
            )
        if (
            not isinstance(_version, int)
            or isinstance(_version, bool)
            or _version < 0
        ):
            raise ValueError("serving-quality version must be non-negative")
        awards_by_platform = (
            {
                platform_id: ()
                for platform_id in ordered_platform_ids
            }
            if _awards_by_platform_id is None
            else {
                platform_id: tuple(
                    _awards_by_platform_id[platform_id]
                )
                for platform_id in ordered_platform_ids
            }
        )
        if set(awards_by_platform) != set(ordered_platform_ids):
            raise ValueError(
                "serving-quality state differs from participant set"
            )
        if any(
            len(awards) > window_size
            or any(
                not isinstance(
                    award,
                    ServingQualityAwardState,
                )
                for award in awards
            )
            for awards in awards_by_platform.values()
        ):
            raise ValueError("invalid serving-quality award state")
        assignments_by_id = (
            {}
            if _assignments_by_id is None
            else dict(_assignments_by_id)
        )
        if any(
            assignment_id != assignment.assignment_id
            or assignment.origin_platform_id
            == assignment.serving_platform_id
            or assignment.origin_platform_id
            not in ordered_platform_ids
            or assignment.serving_platform_id
            not in ordered_platform_ids
            for assignment_id, assignment in assignments_by_id.items()
        ):
            raise ValueError(
                "invalid serving-quality assignment state"
            )
        active_assignment_ids = (
            {}
            if _active_assignment_id_by_parcel_id is None
            else dict(_active_assignment_id_by_parcel_id)
        )
        assigned_parcel_ids = {
            assignment.parcel_id
            for assignment in assignments_by_id.values()
        }
        if set(active_assignment_ids) != assigned_parcel_ids:
            raise ValueError(
                "active quality assignments must cover assigned parcels"
            )
        for parcel_id, assignment_id in active_assignment_ids.items():
            assignment = assignments_by_id.get(assignment_id)
            if (
                assignment is None
                or assignment.parcel_id != parcel_id
            ):
                raise ValueError(
                    "active quality assignment contradicts parcel state"
                )
        completed_assignment_ids = frozenset(
            _completed_assignment_ids
        )
        if not completed_assignment_ids.issubset(assignments_by_id):
            raise ValueError(
                "completed assignment is absent from quality state"
            )
        rolling_assignment_ids: set[str] = set()
        for platform_id, awards in awards_by_platform.items():
            for award in awards:
                assignment = assignments_by_id.get(
                    award.assignment_id
                )
                if (
                    assignment is None
                    or assignment.parcel_id != award.parcel_id
                    or assignment.serving_platform_id
                    != platform_id
                    or award.completed
                    != (
                        award.assignment_id
                        in completed_assignment_ids
                    )
                    or award.assignment_id
                    in rolling_assignment_ids
                ):
                    raise ValueError(
                        "invalid rolling serving-quality award"
                    )
                rolling_assignment_ids.add(award.assignment_id)

        def copy_counts(
            source: Mapping[str, int] | None,
            *,
            name: str,
        ) -> dict[str, int]:
            counts = (
                {
                    platform_id: 0
                    for platform_id in ordered_platform_ids
                }
                if source is None
                else {
                    platform_id: source[platform_id]
                    for platform_id in ordered_platform_ids
                }
            )
            if set(counts) != set(ordered_platform_ids) or any(
                not isinstance(count, int)
                or isinstance(count, bool)
                or count < 0
                for count in counts.values()
            ):
                raise ValueError(f"invalid {name} count state")
            return counts

        shared_out_counts = copy_counts(
            _shared_out_committed_counts_by_platform_id,
            name="shared-out committed",
        )
        awarded_counts = copy_counts(
            _served_for_others_awarded_counts_by_platform_id,
            name="served-for-others awarded",
        )
        completed_counts = copy_counts(
            _served_for_others_completed_counts_by_platform_id,
            name="served-for-others completed",
        )
        opportunity_counts = copy_counts(
            _service_opportunity_counts_by_platform_id,
            name="committed service opportunity",
        )
        expected_shared_out = {
            platform_id: 0 for platform_id in ordered_platform_ids
        }
        expected_awarded = dict(expected_shared_out)
        expected_completed = dict(expected_shared_out)
        for assignment in assignments_by_id.values():
            expected_shared_out[assignment.origin_platform_id] += 1
            expected_awarded[assignment.serving_platform_id] += 1
        for assignment_id in completed_assignment_ids:
            assignment = assignments_by_id[assignment_id]
            expected_completed[assignment.serving_platform_id] += 1
        if (
            shared_out_counts != expected_shared_out
            or awarded_counts != expected_awarded
            or opportunity_counts != expected_awarded
            or completed_counts != expected_completed
        ):
            raise ValueError(
                "serving-quality counters contradict assignment state"
            )
        object.__setattr__(self, "_platform_ids", ordered_platform_ids)
        object.__setattr__(self, "_window_size", window_size)
        object.__setattr__(
            self,
            "_contribution_cap",
            contribution_cap,
        )
        object.__setattr__(
            self,
            "_cold_start_score",
            float(cold_start_score),
        )
        object.__setattr__(self, "_version", _version)
        object.__setattr__(
            self,
            "_awards_by_platform_id",
            MappingProxyType(awards_by_platform),
        )
        object.__setattr__(
            self,
            "_assignments_by_id",
            MappingProxyType(assignments_by_id),
        )
        object.__setattr__(
            self,
            "_active_assignment_id_by_parcel_id",
            MappingProxyType(active_assignment_ids),
        )
        object.__setattr__(
            self,
            "_completed_assignment_ids",
            completed_assignment_ids,
        )
        for name, counts in (
            (
                "_shared_out_committed_counts_by_platform_id",
                shared_out_counts,
            ),
            (
                "_served_for_others_awarded_counts_by_platform_id",
                awarded_counts,
            ),
            (
                "_served_for_others_completed_counts_by_platform_id",
                completed_counts,
            ),
            (
                "_service_opportunity_counts_by_platform_id",
                opportunity_counts,
            ),
        ):
            object.__setattr__(
                self,
                name,
                MappingProxyType(counts),
            )

    @classmethod
    def from_config(
        cls,
        *,
        platform_ids: Iterable[str],
        config: AuctionConfig,
    ) -> ServingQualityLedger:
        config.validate()
        return cls(
            platform_ids=platform_ids,
            window_size=config.serving_quality_window_size,
            cold_start_score=config.serving_quality_cold_start,
            contribution_cap=config.serving_quality_window_size,
        )

    def reset(self) -> ServingQualityLedger:
        return ServingQualityLedger(
            platform_ids=self._platform_ids,
            window_size=self._window_size,
            cold_start_score=self._cold_start_score,
            contribution_cap=self._contribution_cap,
        )

    def snapshot(self) -> ServingQualitySnapshot:
        scores: dict[str, float] = {}
        normalized_contributions: dict[str, float] = {}
        bounded_contributions: dict[str, float] = {}
        for platform_id in self._platform_ids:
            awards = self._awards_by_platform_id[platform_id]
            scores[platform_id] = (
                self._cold_start_score
                if not awards
                else (
                    sum(award.completed for award in awards)
                    / len(awards)
                )
            )
            completed_count = (
                self
                ._served_for_others_completed_counts_by_platform_id[
                    platform_id
                ]
            )
            opportunity_count = (
                self._service_opportunity_counts_by_platform_id[
                    platform_id
                ]
            )
            normalized_contributions[platform_id] = (
                0.0
                if opportunity_count == 0
                else completed_count / opportunity_count
            )
            bounded_volume = min(
                1.0,
                log1p(completed_count)
                / log1p(self._contribution_cap),
            )
            bounded_contributions[platform_id] = (
                scores[platform_id] * bounded_volume
            )
        return ServingQualitySnapshot(
            ledger_version=self._version,
            scores_by_platform_id=scores,
            shared_out_committed_counts_by_platform_id=(
                self
                ._shared_out_committed_counts_by_platform_id
            ),
            served_for_others_awarded_counts_by_platform_id=(
                self
                ._served_for_others_awarded_counts_by_platform_id
            ),
            served_for_others_completed_counts_by_platform_id=(
                self
                ._served_for_others_completed_counts_by_platform_id
            ),
            service_opportunity_counts_by_platform_id=(
                self._service_opportunity_counts_by_platform_id
            ),
            service_reliability_by_platform_id=scores,
            normalized_contributions_by_platform_id=(
                normalized_contributions
            ),
            bounded_contributions_by_platform_id=(
                bounded_contributions
            ),
        )

    def export_state(self) -> ServingQualityLedgerState:
        return ServingQualityLedgerState(
            schema_version=(
                _SERVING_QUALITY_LEDGER_STATE_SCHEMA_VERSION
            ),
            ledger_version=self._version,
            window_size=self._window_size,
            cold_start_score=self._cold_start_score,
            contribution_cap=self._contribution_cap,
            platform_states=tuple(
                ServingQualityPlatformState(
                    platform_id=platform_id,
                    rolling_awards=(
                        self._awards_by_platform_id[platform_id]
                    ),
                    shared_out_committed_count=(
                        self
                        ._shared_out_committed_counts_by_platform_id[
                            platform_id
                        ]
                    ),
                    served_for_others_awarded_count=(
                        self
                        ._served_for_others_awarded_counts_by_platform_id[
                            platform_id
                        ]
                    ),
                    served_for_others_completed_count=(
                        self
                        ._served_for_others_completed_counts_by_platform_id[
                            platform_id
                        ]
                    ),
                    service_opportunity_count=(
                        self
                        ._service_opportunity_counts_by_platform_id[
                            platform_id
                        ]
                    ),
                )
                for platform_id in self._platform_ids
            ),
            assignments=tuple(
                self._assignments_by_id[assignment_id]
                for assignment_id in sorted(
                    self._assignments_by_id
                )
            ),
            active_assignment_id_by_parcel_id=tuple(
                sorted(
                    self
                    ._active_assignment_id_by_parcel_id.items()
                )
            ),
            completed_assignment_ids=tuple(
                sorted(self._completed_assignment_ids)
            ),
        )

    def checkpoint_state(self) -> ServingQualityLedgerState:
        return self.export_state()

    def restore_checkpoint_state(
        self,
        state: ServingQualityLedgerState,
    ) -> ServingQualityLedger:
        return self.from_state(state)

    @classmethod
    def from_state(
        cls,
        state: ServingQualityLedgerState,
    ) -> ServingQualityLedger:
        if not isinstance(state, ServingQualityLedgerState):
            raise TypeError(
                "state must be a ServingQualityLedgerState"
            )
        if (
            type(state.schema_version) is not int
            or state.schema_version
            != _SERVING_QUALITY_LEDGER_STATE_SCHEMA_VERSION
        ):
            raise ValueError(
                "unsupported serving-quality ledger state schema"
            )
        platform_states = tuple(state.platform_states)
        if (
            not platform_states
            or any(
                not isinstance(
                    item,
                    ServingQualityPlatformState,
                )
                for item in platform_states
            )
            or len(
                {item.platform_id for item in platform_states}
            )
            != len(platform_states)
        ):
            raise ValueError(
                "invalid serving-quality platform state"
            )
        assignments = tuple(state.assignments)
        if any(
            not isinstance(assignment, Assignment)
            for assignment in assignments
        ):
            raise ValueError(
                "invalid serving-quality assignment state"
            )
        assignments_by_id = {
            assignment.assignment_id: assignment
            for assignment in assignments
        }
        if len(assignments_by_id) != len(assignments):
            raise ValueError(
                "duplicate serving-quality assignment identity"
            )
        active_pairs = tuple(
            state.active_assignment_id_by_parcel_id
        )
        if any(
            type(item) is not tuple
            or len(item) != 2
            or not all(
                isinstance(value, str) and value
                for value in item
            )
            for item in active_pairs
        ):
            raise ValueError(
                "invalid active serving-quality assignment state"
            )
        active_assignment_ids = dict(active_pairs)
        if len(active_assignment_ids) != len(active_pairs):
            raise ValueError(
                "duplicate active serving-quality parcel identity"
            )
        return cls(
            platform_ids=tuple(
                item.platform_id for item in platform_states
            ),
            window_size=state.window_size,
            cold_start_score=state.cold_start_score,
            contribution_cap=state.contribution_cap,
            _version=state.ledger_version,
            _awards_by_platform_id={
                item.platform_id: tuple(item.rolling_awards)
                for item in platform_states
            },
            _assignments_by_id=assignments_by_id,
            _active_assignment_id_by_parcel_id=(
                active_assignment_ids
            ),
            _completed_assignment_ids=frozenset(
                state.completed_assignment_ids
            ),
            _shared_out_committed_counts_by_platform_id={
                item.platform_id: (
                    item.shared_out_committed_count
                )
                for item in platform_states
            },
            _served_for_others_awarded_counts_by_platform_id={
                item.platform_id: (
                    item.served_for_others_awarded_count
                )
                for item in platform_states
            },
            _served_for_others_completed_counts_by_platform_id={
                item.platform_id: (
                    item.served_for_others_completed_count
                )
                for item in platform_states
            },
            _service_opportunity_counts_by_platform_id={
                item.platform_id: item.service_opportunity_count
                for item in platform_states
            },
        )

    def advance(
        self,
        *,
        assignments: tuple[Assignment, ...],
        lifecycle_events: tuple[ParcelLifecycleEvent, ...],
    ) -> ServingQualityLedger:
        copied_assignments = tuple(assignments)
        copied_events = tuple(lifecycle_events)
        if any(
            not isinstance(assignment, Assignment)
            for assignment in copied_assignments
        ):
            raise TypeError("quality ledger assignments have invalid type")
        if any(
            not isinstance(event, ParcelLifecycleEvent)
            for event in copied_events
        ):
            raise TypeError("quality ledger events have invalid type")

        awards_by_platform = dict(self._awards_by_platform_id)
        assignments_by_id = dict(self._assignments_by_id)
        active_assignment_ids = dict(
            self._active_assignment_id_by_parcel_id
        )
        completed_assignment_ids = set(
            self._completed_assignment_ids
        )
        shared_out_counts = dict(
            self._shared_out_committed_counts_by_platform_id
        )
        awarded_counts = dict(
            self._served_for_others_awarded_counts_by_platform_id
        )
        completed_counts = dict(
            self._served_for_others_completed_counts_by_platform_id
        )
        opportunity_counts = dict(
            self._service_opportunity_counts_by_platform_id
        )
        changed = False
        for assignment in copied_assignments:
            previous = assignments_by_id.get(
                assignment.assignment_id
            )
            if previous is not None:
                if previous != assignment:
                    raise ValueError(
                        "conflicting assignment facts for one identity"
                    )
                continue
            if (
                assignment.origin_platform_id
                == assignment.serving_platform_id
            ):
                continue
            if assignment.origin_platform_id not in awards_by_platform:
                raise ValueError(
                    "cross assignment names an unknown origin platform"
                )
            if assignment.serving_platform_id not in awards_by_platform:
                raise ValueError(
                    "cross assignment names an unknown serving platform"
                )
            assignments_by_id[
                assignment.assignment_id
            ] = assignment
            active_assignment_ids[
                assignment.parcel_id
            ] = assignment.assignment_id
            shared_out_counts[
                assignment.origin_platform_id
            ] += 1
            awarded_counts[
                assignment.serving_platform_id
            ] += 1
            opportunity_counts[
                assignment.serving_platform_id
            ] += 1
            awards = (
                *awards_by_platform[
                    assignment.serving_platform_id
                ],
                ServingQualityAwardState(
                    assignment_id=assignment.assignment_id,
                    parcel_id=assignment.parcel_id,
                ),
            )
            awards_by_platform[assignment.serving_platform_id] = tuple(
                awards[-self._window_size :]
            )
            changed = True

        for event in copied_events:
            if not _is_cross_pickup_collection(event):
                continue
            active_assignment_id = active_assignment_ids.get(
                event.parcel_id
            )
            if active_assignment_id is None:
                continue
            assignment = assignments_by_id[
                active_assignment_id
            ]
            if (
                event.origin_platform_id
                != assignment.origin_platform_id
                or event.serving_platform_id
                != assignment.serving_platform_id
                or event.vehicle_id != assignment.vehicle_id
            ):
                raise ValueError(
                    "collection facts contradict quality assignment"
                )
            if (
                assignment.assignment_id
                in completed_assignment_ids
            ):
                continue
            completed_assignment_ids.add(
                assignment.assignment_id
            )
            completed_counts[
                assignment.serving_platform_id
            ] += 1
            awards = awards_by_platform[
                assignment.serving_platform_id
            ]
            for index, award in enumerate(awards):
                if (
                    award.assignment_id
                    == assignment.assignment_id
                ):
                    awards_by_platform[
                        assignment.serving_platform_id
                    ] = (
                        *awards[:index],
                        replace(award, completed=True),
                        *awards[index + 1 :],
                    )
                    break
            changed = True
        if not changed:
            return self
        return ServingQualityLedger(
            platform_ids=self._platform_ids,
            window_size=self._window_size,
            cold_start_score=self._cold_start_score,
            contribution_cap=self._contribution_cap,
            _version=self._version + 1,
            _awards_by_platform_id=awards_by_platform,
            _assignments_by_id=assignments_by_id,
            _active_assignment_id_by_parcel_id=(
                active_assignment_ids
            ),
            _completed_assignment_ids=frozenset(
                completed_assignment_ids
            ),
            _shared_out_committed_counts_by_platform_id=(
                shared_out_counts
            ),
            _served_for_others_awarded_counts_by_platform_id=(
                awarded_counts
            ),
            _served_for_others_completed_counts_by_platform_id=(
                completed_counts
            ),
            _service_opportunity_counts_by_platform_id=(
                opportunity_counts
            ),
        )

    def __setattr__(self, name: str, value: object) -> None:
        del name, value
        raise AttributeError("serving-quality ledger is immutable")


def _is_cross_pickup_collection(
    event: ParcelLifecycleEvent,
) -> bool:
    return (
        event.parcel_type is ParcelType.PICKUP
        and event.from_status is ParcelStatus.CROSS_ASSIGNED
        and event.to_status is ParcelStatus.COLLECTED
    )
