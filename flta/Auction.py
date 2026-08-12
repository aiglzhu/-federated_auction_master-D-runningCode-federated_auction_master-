"""Versioned DP auction and immutable server serving-quality ledger."""

from __future__ import annotations

from hashlib import blake2b
from math import isfinite
from types import MappingProxyType
from typing import Iterable, Mapping

from config import AuctionConfig, AuctionMechanism
from env.Domain import (
    Assignment,
    OpaqueAuctionAward,
    OpaqueAuctionLot,
    SealedBidIntent,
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
                    cooperation_fee_amount=payment,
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
                    cooperation_fee_amount=clearing_amount,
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
                    cooperation_fee_amount=payment,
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


class StaticServingQualityProvider:
    """One immutable public quality input for the whole experiment.

    The production mechanism deliberately has no reputation update loop:
    quality is a configuration coefficient, not an assignment/completion
    history.  This keeps the public bid input independent of private routing
    and makes every frame observe the same snapshot.
    """

    __slots__ = ("_snapshot",)

    def __init__(
        self,
        *,
        platform_ids: Iterable[str],
        static_service_quality: float,
    ) -> None:
        ordered_platform_ids = tuple(sorted(platform_ids))
        if (
            not ordered_platform_ids
            or len(set(ordered_platform_ids)) != len(ordered_platform_ids)
            or any(
                not isinstance(platform_id, str) or not platform_id
                for platform_id in ordered_platform_ids
            )
        ):
            raise ValueError(
                "serving-quality platform IDs must be unique and non-empty"
            )
        if not 0 <= float(static_service_quality) <= 1:
            raise ValueError("static_service_quality must be in [0, 1]")
        score = float(static_service_quality)
        self._snapshot = ServingQualitySnapshot(
            ledger_version=0,
            scores_by_platform_id={
                platform_id: score
                for platform_id in ordered_platform_ids
            },
            service_reliability_by_platform_id={
                platform_id: score
                for platform_id in ordered_platform_ids
            },
        )

    @classmethod
    def from_config(
        cls,
        *,
        platform_ids: Iterable[str],
        config: AuctionConfig,
    ) -> StaticServingQualityProvider:
        config.validate()
        return cls(
            platform_ids=platform_ids,
            static_service_quality=config.static_service_quality,
        )

    def snapshot(self) -> ServingQualitySnapshot:
        return self._snapshot
