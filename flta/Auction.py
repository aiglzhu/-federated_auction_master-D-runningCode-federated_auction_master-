"""Pure paper DP auction and immutable server serving-quality ledger."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Iterable, Mapping

from config import AuctionConfig
from env.Domain import (
    Assignment,
    OpaqueAuctionAward,
    OpaqueAuctionLot,
    ParcelLifecycleEvent,
    ParcelStatus,
    ParcelType,
    SealedBidIntent,
    ServingQualitySnapshot,
    VerifiedSealedIntent,
)
from utility import paper_dp_bid, reverse_vickrey_payment


class PaperAuctioneer:
    """Eq. (17) reverse Vickrey auction over already-verified intents."""

    __slots__ = ("_config",)

    def __init__(self, *, config: AuctionConfig) -> None:
        config.validate()
        self._config = config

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
        serving_quality: ServingQualitySnapshot,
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
                payload.bidder_platform_id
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


@dataclass(frozen=True, slots=True, kw_only=True)
class _QualityAward:
    assignment_id: str
    parcel_id: str
    completed: bool = False


class ServingQualityLedger:
    """Immutable rolling completion score from committed cross assignments."""

    __slots__ = (
        "_awards_by_platform_id",
        "_cold_start_score",
        "_platform_ids",
        "_seen_assignment_ids",
        "_version",
        "_window_size",
    )

    def __init__(
        self,
        *,
        platform_ids: Iterable[str],
        window_size: int,
        cold_start_score: float,
        _version: int = 0,
        _awards_by_platform_id: (
            Mapping[str, tuple[_QualityAward, ...]] | None
        ) = None,
        _seen_assignment_ids: frozenset[str] = frozenset(),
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
            not isinstance(_version, int)
            or isinstance(_version, bool)
            or _version < 0
        ):
            raise ValueError("serving-quality version must be non-negative")
        source = (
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
        if set(source) != set(ordered_platform_ids):
            raise ValueError(
                "serving-quality state differs from participant set"
            )
        if any(
            len(awards) > window_size
            or any(
                not isinstance(award, _QualityAward)
                for award in awards
            )
            for awards in source.values()
        ):
            raise ValueError("invalid serving-quality award state")
        object.__setattr__(self, "_platform_ids", ordered_platform_ids)
        object.__setattr__(self, "_window_size", window_size)
        object.__setattr__(
            self,
            "_cold_start_score",
            float(cold_start_score),
        )
        object.__setattr__(self, "_version", _version)
        object.__setattr__(
            self,
            "_awards_by_platform_id",
            MappingProxyType(source),
        )
        object.__setattr__(
            self,
            "_seen_assignment_ids",
            frozenset(_seen_assignment_ids),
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
        )

    def reset(self) -> ServingQualityLedger:
        return ServingQualityLedger(
            platform_ids=self._platform_ids,
            window_size=self._window_size,
            cold_start_score=self._cold_start_score,
        )

    def snapshot(self) -> ServingQualitySnapshot:
        scores: dict[str, float] = {}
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
        return ServingQualitySnapshot(
            ledger_version=self._version,
            scores_by_platform_id=scores,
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
        seen_assignment_ids = set(self._seen_assignment_ids)
        changed = False
        for assignment in copied_assignments:
            if (
                assignment.origin_platform_id
                == assignment.serving_platform_id
            ):
                continue
            if (
                assignment.serving_platform_id
                not in awards_by_platform
            ):
                raise ValueError(
                    "cross assignment names an unknown serving platform"
                )
            if assignment.assignment_id in seen_assignment_ids:
                raise ValueError(
                    "serving-quality ledger received duplicate assignment"
                )
            seen_assignment_ids.add(assignment.assignment_id)
            awards = (
                *awards_by_platform[
                    assignment.serving_platform_id
                ],
                _QualityAward(
                    assignment_id=assignment.assignment_id,
                    parcel_id=assignment.parcel_id,
                ),
            )
            awards_by_platform[assignment.serving_platform_id] = tuple(
                awards[-self._window_size :]
            )
            changed = True

        active_by_parcel_id = {
            award.parcel_id: (platform_id, index)
            for platform_id, awards in awards_by_platform.items()
            for index, award in enumerate(awards)
        }
        for event in copied_events:
            if not _is_cross_pickup_collection(event):
                continue
            active = active_by_parcel_id.get(event.parcel_id)
            if active is None:
                continue
            platform_id, index = active
            if event.serving_platform_id != platform_id:
                raise ValueError(
                    "collection platform contradicts quality award"
                )
            awards = awards_by_platform[platform_id]
            award = awards[index]
            if award.completed:
                raise ValueError(
                    "quality award received duplicate completion"
                )
            awards_by_platform[platform_id] = (
                *awards[:index],
                replace(award, completed=True),
                *awards[index + 1 :],
            )
            changed = True
        if not changed:
            return self
        return ServingQualityLedger(
            platform_ids=self._platform_ids,
            window_size=self._window_size,
            cold_start_score=self._cold_start_score,
            _version=self._version + 1,
            _awards_by_platform_id=awards_by_platform,
            _seen_assignment_ids=frozenset(seen_assignment_ids),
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
