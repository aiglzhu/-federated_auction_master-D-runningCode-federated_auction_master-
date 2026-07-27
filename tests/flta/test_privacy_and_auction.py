from __future__ import annotations

from dataclasses import asdict, replace
import json
import pickle

import networkx as nx
import numpy as np
import pytest

from config import (
    AuctionConfig,
    ExperimentConfig,
    PrivacyConfig,
    RegionConfig,
    StationConfig,
)
from env.Domain import (
    CandidateIntentBundle,
    CandidatePrivateReceipt,
    DecisionFrameRef,
    GeoPoint,
    OwnReleaseTruthView,
    Parcel,
    ParcelStatus,
    ParcelType,
    PlatformPlanningSnapshot,
    SanitizedPublicSnapshot,
    SealedBidIntent,
    Station,
    VehicleSnapshot,
    VehicleStatus,
)
from env.utils.GraphUtils import (
    Region,
    RegionIndex,
    RoadNetwork,
    StationIndex,
)
from flta.Privacy import (
    DeadlineAwareLocationObfuscator,
    HMACPrivateRandomProvider,
    L2LSH,
    LaplaceBidMechanism,
    ObfuscatedRegionSubmission,
    PaperCrossBidder,
    PaperReleaseSanitizer,
    PrivacyAccountant,
    PrivacyQueryNonce,
    PrivateParcelTokenRegistry,
    RegionLandmark,
    RegionSignatureIndex,
    RegionSignatureVerifier,
    secure_region_signature,
)


def _frame(
    *,
    frame_id: str = "frame-1",
    time_s: int = 100,
) -> DecisionFrameRef:
    return DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id=frame_id,
        current_time_s=time_s,
    )


def _pickup(
    *,
    parcel_id: str = "secret-parcel-id",
    longitude: float = 104.123456,
    latitude: float = 30.654321,
    deadline_s: int = 220,
    fare_amount: float = 12.0,
) -> Parcel:
    return Parcel(
        parcel_id=parcel_id,
        parcel_type=ParcelType.PICKUP,
        origin_platform_id="P1",
        road_node_id="secret-road-node",
        location=GeoPoint(
            longitude_deg=longitude,
            latitude_deg=latitude,
        ),
        region_id="R-secret",
        arrival_time_s=100,
        deadline_s=deadline_s,
        fare_amount=fare_amount,
        dispatch_station_id=None,
    )


def _vehicle(
    *,
    vehicle_id: str,
    platform_id: str,
    road_node_id: str,
    load_count: int = 0,
) -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id=vehicle_id,
        platform_id=platform_id,
        current_road_node_id=road_node_id,
        current_location=GeoPoint(
            longitude_deg=104.0,
            latitude_deg=30.0,
        ),
        status=VehicleStatus.IDLE,
        max_capacity=3,
        speed_km_per_s=0.02,
        service_radius_km=10.0,
        load_count=load_count,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _lsh() -> L2LSH:
    return L2LSH(
        projections=np.asarray(
            (
                (1.0, 0.0),
                (0.0, 1.0),
                (-1.0, 1.0),
            ),
            dtype=np.float64,
        ),
        offsets=np.asarray((0.1, 0.2, 0.3), dtype=np.float64),
        bucket_width=0.5,
    )


def _collision_index() -> RegionSignatureIndex:
    lsh = L2LSH(
        projections=np.asarray(((1.0, 0.0),), dtype=np.float64),
        offsets=np.asarray((0.0,), dtype=np.float64),
        bucket_width=1.0,
    )
    return RegionSignatureIndex(
        lsh=lsh,
        landmarks=(
            RegionLandmark(
                region_id="R1",
                location=GeoPoint(
                    longitude_deg=104.0000,
                    latitude_deg=30.0,
                ),
            ),
            RegionLandmark(
                region_id="R2",
                location=GeoPoint(
                    longitude_deg=104.0001,
                    latitude_deg=30.0,
                ),
            ),
            RegionLandmark(
                region_id="R-far",
                location=GeoPoint(
                    longitude_deg=105.0,
                    latitude_deg=30.0,
                ),
            ),
        ),
    )


def _privacy_config(**changes: object) -> PrivacyConfig:
    return replace(
        PrivacyConfig(
            epsilon_a=1.0,
            potential_component_sensitivity=1.0,
            historical_component_sensitivity=1.0,
            paper_reproduction_mode=True,
            lsh_hash_count=3,
            lsh_bucket_width=0.5,
            location_landmark_count=2,
            location_obfuscation_time_threshold_s=120,
            dp_rng_provider_name="runtime-private",
        ),
        **changes,
    )


def _sanitizer_components(
    *,
    secret: bytes = b"x" * 32,
) -> tuple[
    PaperReleaseSanitizer,
    PrivateParcelTokenRegistry,
    HMACPrivateRandomProvider,
]:
    provider = HMACPrivateRandomProvider(secret)
    registry = PrivateParcelTokenRegistry(platform_id="P1")
    signature_index = _collision_index()
    obfuscator = DeadlineAwareLocationObfuscator(
        signature_index=signature_index,
        random_provider=provider,
        time_threshold_s=120,
        max_travel_speed_km_per_s=1.0,
    )
    sanitizer = PaperReleaseSanitizer(
        platform_id="P1",
        obfuscator=obfuscator,
        submission_verifier=RegionSignatureVerifier(signature_index),
        token_registry=registry,
        random_provider=provider,
    )
    return sanitizer, registry, provider


def test_l2lsh_and_md5_have_frozen_golden_vectors() -> None:
    signature = _lsh().signature(
        GeoPoint(longitude_deg=1.2, latitude_deg=-0.4)
    )

    assert signature == (2, -1, -3)
    assert (
        secure_region_signature(signature)
        == "3d54b27d9ebb61dc2fe7cbd7453fead2"
    )


def test_l2lsh_generation_is_seeded_and_seed_domains_differ() -> None:
    first = L2LSH.from_seed(
        hash_count=4,
        bucket_width=0.2,
        seed=91,
    )
    second = L2LSH.from_seed(
        hash_count=4,
        bucket_width=0.2,
        seed=91,
    )
    other = L2LSH.from_seed(
        hash_count=4,
        bucket_width=0.2,
        seed=92,
    )
    point = GeoPoint(longitude_deg=104.1, latitude_deg=30.1)

    assert first.signature(point) == second.signature(point)
    assert first.signature(point) != other.signature(point)


def test_signature_index_factory_uses_one_global_station_per_region() -> None:
    graph = nx.DiGraph()
    graph.add_node("n1", x=104.0, y=30.0)
    graph.add_node("n2", x=104.1, y=30.1)
    graph.add_edge("n1", "n2", length_m=1_000.0)
    graph.add_edge("n2", "n1", length_m=1_000.0)
    road_network = RoadNetwork(graph, source_cache_size=2)
    stations = StationIndex(
        stations=(
            Station(
                station_id="S1",
                region_id="R1",
                road_node_id="n1",
                location=road_network.location("n1"),
            ),
            Station(
                station_id="S2",
                region_id="R2",
                road_node_id="n2",
                location=road_network.location("n2"),
            ),
        ),
        road_network=road_network,
    )
    config = replace(
        ExperimentConfig(),
        regions=RegionConfig(region_count=2),
        stations=StationConfig(station_count=2),
        privacy=_privacy_config(location_landmark_count=2),
    )

    index = RegionSignatureIndex.from_experiment_config(
        station_index=stations,
        experiment_config=config,
    )

    assert tuple(
        landmark.region_id for landmark in index.landmarks
    ) == ("R1", "R2")
    assert index.lsh.hash_count == config.privacy.lsh_hash_count


def test_multi_region_collision_sampling_is_uniform_not_first_item() -> None:
    provider = HMACPrivateRandomProvider(b"m" * 32)
    obfuscator = DeadlineAwareLocationObfuscator(
        signature_index=_collision_index(),
        random_provider=provider,
        time_threshold_s=120,
        max_travel_speed_km_per_s=0.02,
    )
    parcel = _pickup(longitude=104.00005, latitude=30.0)

    selected = {
        obfuscator.obfuscate(
            parcel=parcel,
            frame=_frame(),
            query_index=index,
        ).obfuscated_region_id
        for index in range(64)
    }

    assert selected == {"R1", "R2"}


def test_empty_collision_falls_back_to_minimum_l1_hash_distance() -> None:
    lsh = L2LSH(
        projections=np.asarray(((1.0, 0.0),), dtype=np.float64),
        offsets=np.asarray((0.0,), dtype=np.float64),
        bucket_width=0.01,
    )
    index = RegionSignatureIndex(
        lsh=lsh,
        landmarks=(
            RegionLandmark(
                region_id="near-hash",
                location=GeoPoint(
                    longitude_deg=0.014,
                    latitude_deg=0.0,
                ),
            ),
            RegionLandmark(
                region_id="far-hash",
                location=GeoPoint(
                    longitude_deg=0.026,
                    latitude_deg=0.0,
                ),
            ),
        ),
    )
    obfuscator = DeadlineAwareLocationObfuscator(
        signature_index=index,
        random_provider=HMACPrivateRandomProvider(b"f" * 32),
        time_threshold_s=120,
        max_travel_speed_km_per_s=0.1,
    )
    parcel = _pickup(
        longitude=0.001,
        latitude=0.0,
        deadline_s=220,
    )

    submission = obfuscator.obfuscate(
        parcel=parcel,
        frame=_frame(),
        query_index=0,
    )

    assert submission is not None
    assert submission.obfuscated_region_id == "near-hash"


def test_obfuscation_fails_closed_when_expired_or_no_landmark_in_radius() -> None:
    obfuscator = DeadlineAwareLocationObfuscator(
        signature_index=_collision_index(),
        random_provider=HMACPrivateRandomProvider(b"z" * 32),
        time_threshold_s=120,
        max_travel_speed_km_per_s=0.02,
    )

    assert (
        obfuscator.obfuscate(
            parcel=_pickup(deadline_s=100),
            frame=_frame(time_s=101),
            query_index=0,
        )
        is None
    )
    assert (
        obfuscator.obfuscate(
            parcel=_pickup(
                longitude=103.0,
                latitude=29.0,
                deadline_s=101,
            ),
            frame=_frame(time_s=100),
            query_index=1,
        )
        is None
    )


def test_deadline_equal_to_current_time_can_encode_exact_landmark() -> None:
    obfuscator = DeadlineAwareLocationObfuscator(
        signature_index=_collision_index(),
        random_provider=HMACPrivateRandomProvider(b"e" * 32),
        time_threshold_s=120,
        max_travel_speed_km_per_s=0.02,
    )

    submission = obfuscator.obfuscate(
        parcel=_pickup(
            longitude=104.0,
            latitude=30.0,
            deadline_s=100,
        ),
        frame=_frame(time_s=100),
        query_index=0,
    )

    assert submission is not None
    assert submission.obfuscated_region_id == "R1"


def test_server_verifies_submitted_region_within_signature_collision_set() -> None:
    index = _collision_index()
    verifier = RegionSignatureVerifier(index)
    signature = index.secure_signature_for_region("R1")

    assert verifier.verify(
        ObfuscatedRegionSubmission(
            obfuscated_region_id="R1",
            secure_signature=signature,
        )
    )
    assert verifier.verify(
        ObfuscatedRegionSubmission(
            obfuscated_region_id="R2",
            secure_signature=signature,
        )
    )
    assert not verifier.verify(
        ObfuscatedRegionSubmission(
            obfuscated_region_id="R-far",
            secure_signature=signature,
        )
    )
    assert not verifier.verify(
        ObfuscatedRegionSubmission(
            obfuscated_region_id="R1",
            secure_signature="0" * 32,
        )
    )


def test_sanitizer_fails_closed_before_publication_when_server_rejects() -> None:
    class _RejectingVerifier:
        def __init__(self) -> None:
            self.received: list[ObfuscatedRegionSubmission] = []

        def verify(
            self,
            submission: ObfuscatedRegionSubmission,
        ) -> bool:
            self.received.append(submission)
            return False

    provider = HMACPrivateRandomProvider(b"v" * 32)
    signature_index = _collision_index()
    verifier = _RejectingVerifier()
    sanitizer = PaperReleaseSanitizer(
        platform_id="P1",
        obfuscator=DeadlineAwareLocationObfuscator(
            signature_index=signature_index,
            random_provider=provider,
            time_threshold_s=120,
            max_travel_speed_km_per_s=1.0,
        ),
        submission_verifier=verifier,
        token_registry=PrivateParcelTokenRegistry(platform_id="P1"),
        random_provider=provider,
    )

    result = sanitizer.sanitize(
        OwnReleaseTruthView(
            frame=_frame(),
            platform_id="P1",
            parcels=(_pickup(),),
        )
    )

    assert result == ()
    assert len(verifier.received) == 1
    assert not hasattr(verifier.received[0], "location")
    assert not hasattr(verifier.received[0], "road_node_id")
    assert not hasattr(verifier.received[0], "deadline_s")


def test_public_descriptor_never_serializes_exact_location_or_identity() -> None:
    sanitizer, registry, _ = _sanitizer_components()
    (descriptor,) = sanitizer.sanitize(
        OwnReleaseTruthView(
            frame=_frame(),
            platform_id="P1",
            parcels=(_pickup(),),
        )
    )
    serialized = json.dumps(asdict(descriptor), sort_keys=True)

    assert "104.123456" not in serialized
    assert "30.654321" not in serialized
    assert "secret-road-node" not in serialized
    assert "secret-parcel-id" not in serialized
    assert set(asdict(descriptor)) == {
        "parcel_token",
        "obfuscated_region_id",
        "fare_amount",
        "decision_frame_id",
    }
    assert registry.owns(descriptor.parcel_token)


def test_fixed_private_key_reproduces_tokens_and_obfuscation() -> None:
    first, _, _ = _sanitizer_components(secret=b"k" * 32)
    second, _, _ = _sanitizer_components(secret=b"k" * 32)
    view = OwnReleaseTruthView(
        frame=_frame(),
        platform_id="P1",
        parcels=(_pickup(),),
    )

    assert first.sanitize(view) == second.sanitize(view)


def test_repeated_release_uses_fresh_opaque_parcel_token() -> None:
    sanitizer, registry, _ = _sanitizer_components()
    view = OwnReleaseTruthView(
        frame=_frame(),
        platform_id="P1",
        parcels=(_pickup(),),
    )

    (first,) = sanitizer.sanitize(view)
    (second,) = sanitizer.sanitize(view)

    assert first.parcel_token != second.parcel_token
    assert registry.owns(first.parcel_token)
    assert registry.owns(second.parcel_token)


def test_private_rng_domains_produce_independent_streams_and_do_not_pickle() -> None:
    provider = HMACPrivateRandomProvider(b"q" * 32)
    context = ("episode-1", "frame-1", "parcel-token", "P2", "0")
    first_a = provider.generator(
        domain="auction-dp-component-a",
        context=context,
    ).standard_normal(4)
    first_b = provider.generator(
        domain="auction-dp-component-b",
        context=context,
    ).standard_normal(4)
    replay_a = provider.generator(
        domain="auction-dp-component-a",
        context=context,
    ).standard_normal(4)

    assert np.array_equal(first_a, replay_a)
    assert not np.array_equal(first_a, first_b)
    assert "qqqq" not in repr(provider)
    with pytest.raises(TypeError):
        pickle.dumps(provider)


def test_dp_rng_provider_name_must_match_configuration() -> None:
    with pytest.raises(ValueError, match="provider name"):
        LaplaceBidMechanism(
            platform_id="P2",
            config=_privacy_config(
                dp_rng_provider_name="expected-provider"
            ),
            random_provider=HMACPrivateRandomProvider(b"p" * 32),
            accountant=PrivacyAccountant(platform_id="P2"),
        )


def test_laplace_mechanism_uses_configured_scale_and_conservative_accounting() -> None:
    accountant = PrivacyAccountant(platform_id="P2")
    mechanism = LaplaceBidMechanism(
        platform_id="P2",
        config=_privacy_config(epsilon_a=0.5),
        random_provider=HMACPrivateRandomProvider(b"d" * 32),
        accountant=accountant,
    )
    nonce = PrivacyQueryNonce(
        episode_id="episode-1",
        decision_frame_id="frame-1",
        parcel_token="opaque-parcel",
        platform_id="P2",
        query_index=0,
    )

    result = mechanism.perturb(
        true_potential_component=0.25,
        true_beta=0.4,
        nonce=nonce,
    )
    budget = accountant.snapshot()

    assert result.potential_scale == pytest.approx(2.0)
    assert result.beta_scale == pytest.approx(2.0)
    assert result.noisy_potential_component != result.noisy_beta
    assert budget.intent_count == 1
    assert budget.component_query_count == 2
    assert budget.composed_epsilon == pytest.approx(1.0)


def test_paper_laplace_noise_is_not_silently_clipped() -> None:
    mechanism = LaplaceBidMechanism(
        platform_id="P2",
        config=_privacy_config(),
        random_provider=HMACPrivateRandomProvider(b"w" * 32),
        accountant=PrivacyAccountant(platform_id="P2"),
    )

    result = mechanism.perturb(
        true_potential_component=0.0,
        true_beta=0.0,
        nonce=PrivacyQueryNonce(
            episode_id="e",
            decision_frame_id="f",
            parcel_token="p",
            platform_id="P2",
            query_index=0,
        ),
    )

    assert result.noisy_beta < 0.0


@pytest.mark.parametrize(
    ("potential", "beta"),
    ((-0.01, 0.5), (1.01, 0.5), (0.5, -0.01), (0.5, 1.01)),
)
def test_paper_mode_rejects_sensitive_components_outside_unit_interval(
    potential: float,
    beta: float,
) -> None:
    mechanism = LaplaceBidMechanism(
        platform_id="P2",
        config=_privacy_config(),
        random_provider=HMACPrivateRandomProvider(b"r" * 32),
        accountant=PrivacyAccountant(platform_id="P2"),
    )

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        mechanism.perturb(
            true_potential_component=potential,
            true_beta=beta,
            nonce=PrivacyQueryNonce(
                episode_id="episode-1",
                decision_frame_id="frame-1",
                parcel_token="opaque",
                platform_id="P2",
                query_index=0,
            ),
        )


def test_same_parcel_released_again_gets_fresh_noise_and_query_id() -> None:
    mechanism = LaplaceBidMechanism(
        platform_id="P2",
        config=_privacy_config(),
        random_provider=HMACPrivateRandomProvider(b"n" * 32),
        accountant=PrivacyAccountant(platform_id="P2"),
    )

    first = mechanism.perturb(
        true_potential_component=0.25,
        true_beta=0.4,
        nonce=PrivacyQueryNonce(
            episode_id="episode-1",
            decision_frame_id="frame-1",
            parcel_token="same-parcel-token",
            platform_id="P2",
            query_index=0,
        ),
    )
    second = mechanism.perturb(
        true_potential_component=0.25,
        true_beta=0.4,
        nonce=PrivacyQueryNonce(
            episode_id="episode-1",
            decision_frame_id="frame-2",
            parcel_token="same-parcel-token",
            platform_id="P2",
            query_index=1,
        ),
    )

    assert first.privacy_query_id != second.privacy_query_id
    assert (
        first.noisy_potential_component,
        first.noisy_beta,
    ) != (
        second.noisy_potential_component,
        second.noisy_beta,
    )


def test_candidate_private_receipt_is_not_generically_serializable() -> None:
    receipt = CandidatePrivateReceipt(
        intent_token="intent-1",
        bidder_platform_id="P2",
        true_potential_component=0.2,
        true_beta=0.3,
        private_candidate_vehicle_ids=("P2-EV1",),
    )

    with pytest.raises(TypeError):
        pickle.dumps(receipt)
    with pytest.raises(TypeError):
        json.dumps(receipt)
    with pytest.raises(TypeError):
        asdict(
            CandidateIntentBundle(
                server_payload=SealedBidIntent(
                    intent_token="intent-1",
                    parcel_token="parcel-token",
                    bidder_platform_id="P2",
                    noisy_potential_component=0.1,
                    noisy_beta=0.2,
                    privacy_query_id="query-1",
                    decision_frame_id="frame-1",
                ),
                private_receipt=receipt,
            )
        )


def test_paper_cross_bidder_uses_only_own_snapshot_and_skips_own_token() -> None:
    provider = HMACPrivateRandomProvider(b"b" * 32)
    accountant = PrivacyAccountant(platform_id="P2")
    mechanism = LaplaceBidMechanism(
        platform_id="P2",
        config=_privacy_config(),
        random_provider=provider,
        accountant=accountant,
    )
    registry = PrivateParcelTokenRegistry(platform_id="P2")
    registry.register("own-token")
    regions = RegionIndex(
        regions=(
            Region(region_id="R1", node_ids=frozenset(("n1",))),
            Region(region_id="R2", node_ids=frozenset(("n2",))),
        ),
        graph_node_ids=("n1", "n2"),
    )
    bidder = PaperCrossBidder(
        platform_id="P2",
        supported_region_ids=frozenset(("R1",)),
        region_index=regions,
        auction_config=AuctionConfig(
            potential_quality_weight=0.5,
            historical_quality_weight=0.5,
        ),
        laplace_mechanism=mechanism,
        own_token_registry=registry,
    )
    snapshot = SanitizedPublicSnapshot(
        frame=_frame(),
        descriptors=(
            PaperReleaseSanitizer.public_descriptor(
                parcel_token="foreign-token",
                obfuscated_region_id="R1",
                fare_amount=10.0,
                decision_frame_id="frame-1",
            ),
            PaperReleaseSanitizer.public_descriptor(
                parcel_token="own-token",
                obfuscated_region_id="R1",
                fare_amount=10.0,
                decision_frame_id="frame-1",
            ),
            PaperReleaseSanitizer.public_descriptor(
                parcel_token="unsupported-token",
                obfuscated_region_id="R2",
                fare_amount=10.0,
                decision_frame_id="frame-1",
            ),
        ),
    )
    planning = PlatformPlanningSnapshot(
        frame=_frame(),
        platform_id="P2",
        vehicles=(
            _vehicle(
                vehicle_id="P2-EV1",
                platform_id="P2",
                road_node_id="n1",
            ),
            _vehicle(
                vehicle_id="P2-EV2",
                platform_id="P2",
                road_node_id="n2",
            ),
            _vehicle(
                vehicle_id="P2-full",
                platform_id="P2",
                road_node_id="n1",
                load_count=3,
            ),
        ),
    )

    (bundle,) = bidder.build_intents(snapshot, planning)

    assert bundle.server_payload.parcel_token == "foreign-token"
    assert bundle.server_payload.bidder_platform_id == "P2"
    assert not hasattr(
        bundle.server_payload,
        "true_potential_component",
    )
    assert bundle.private_receipt.true_potential_component == pytest.approx(
        0.25
    )
    assert bundle.private_receipt.true_beta == pytest.approx(0.5)
    assert bundle.private_receipt.private_candidate_vehicle_ids == (
        "P2-EV1",
        "P2-EV2",
    )
    assert accountant.snapshot().intent_count == 1


def test_intent_accounting_survives_later_truth_filtering() -> None:
    accountant = PrivacyAccountant(platform_id="P2")
    mechanism = LaplaceBidMechanism(
        platform_id="P2",
        config=_privacy_config(),
        random_provider=HMACPrivateRandomProvider(b"a" * 32),
        accountant=accountant,
    )
    mechanism.perturb(
        true_potential_component=0.0,
        true_beta=0.5,
        nonce=PrivacyQueryNonce(
            episode_id="episode-1",
            decision_frame_id="frame-1",
            parcel_token="later-truth-filtered",
            platform_id="P2",
            query_index=0,
        ),
    )

    # Truth filtering occurs after this client-side operation. There is no
    # rollback API because producing noise already consumed privacy budget.
    assert accountant.snapshot().intent_count == 1
    assert not hasattr(accountant, "refund")


def test_zero_regional_supply_still_builds_wide_candidate_intent() -> None:
    provider = HMACPrivateRandomProvider(b"0" * 32)
    regions = RegionIndex(
        regions=(
            Region(region_id="R1", node_ids=frozenset(("n1",))),
            Region(region_id="R2", node_ids=frozenset(("n2",))),
        ),
        graph_node_ids=("n1", "n2"),
    )
    bidder = PaperCrossBidder(
        platform_id="P2",
        supported_region_ids=frozenset(("R1",)),
        region_index=regions,
        auction_config=AuctionConfig(),
        laplace_mechanism=LaplaceBidMechanism(
            platform_id="P2",
            config=_privacy_config(),
            random_provider=provider,
            accountant=PrivacyAccountant(platform_id="P2"),
        ),
        own_token_registry=PrivateParcelTokenRegistry(
            platform_id="P2"
        ),
    )

    (bundle,) = bidder.build_intents(
        SanitizedPublicSnapshot(
            frame=_frame(),
            descriptors=(
                PaperReleaseSanitizer.public_descriptor(
                    parcel_token="foreign",
                    obfuscated_region_id="R1",
                    fare_amount=10.0,
                    decision_frame_id="frame-1",
                ),
            ),
        ),
        PlatformPlanningSnapshot(
            frame=_frame(),
            platform_id="P2",
            vehicles=(
                _vehicle(
                    vehicle_id="P2-EV2",
                    platform_id="P2",
                    road_node_id="n2",
                ),
            ),
        ),
    )

    assert bundle.private_receipt.true_potential_component == 0.0
    assert bundle.private_receipt.private_candidate_vehicle_ids == (
        "P2-EV2",
    )


def test_duplicate_privacy_query_cannot_be_counted_or_reused() -> None:
    accountant = PrivacyAccountant(platform_id="P2")
    mechanism = LaplaceBidMechanism(
        platform_id="P2",
        config=_privacy_config(),
        random_provider=HMACPrivateRandomProvider(b"u" * 32),
        accountant=accountant,
    )
    nonce = PrivacyQueryNonce(
        episode_id="episode-1",
        decision_frame_id="frame-1",
        parcel_token="opaque",
        platform_id="P2",
        query_index=0,
    )
    mechanism.perturb(
        true_potential_component=0.1,
        true_beta=0.2,
        nonce=nonce,
    )

    with pytest.raises(ValueError, match="duplicate"):
        mechanism.perturb(
            true_potential_component=0.1,
            true_beta=0.2,
            nonce=nonce,
        )
    assert accountant.snapshot().intent_count == 1


def test_dropoff_cannot_enter_release_sanitizer() -> None:
    sanitizer, _, _ = _sanitizer_components()
    dropoff = replace(
        _pickup(),
        parcel_type=ParcelType.DROPOFF,
        deadline_s=None,
        dispatch_station_id="S1",
    )

    with pytest.raises(ValueError, match="pickup"):
        OwnReleaseTruthView(
            frame=_frame(),
            platform_id="P1",
            parcels=(dropoff,),
        )


def test_privacy_payloads_contain_no_status_or_other_platform_state() -> None:
    sanitizer, _, _ = _sanitizer_components()
    (descriptor,) = sanitizer.sanitize(
        OwnReleaseTruthView(
            frame=_frame(),
            platform_id="P1",
            parcels=(_pickup(),),
        )
    )
    payload = asdict(descriptor)

    assert ParcelStatus.WAITING.value not in json.dumps(payload)
    assert all(
        forbidden not in payload
        for forbidden in (
            "vehicle",
            "route",
            "deadline",
            "location",
            "road_node_id",
            "origin_platform_id",
        )
    )
