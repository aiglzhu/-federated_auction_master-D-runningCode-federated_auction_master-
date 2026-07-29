from __future__ import annotations

from dataclasses import asdict, replace

import pytest
import torch

from config import (
    AuctionConfig,
    ExperimentConfig,
    PrivacyConfig,
    RandomMode,
)
from env.Domain import (
    DecisionFrameRef,
    GeoPoint,
    OwnReleaseTruthView,
    Parcel,
    ParcelType,
    PlatformPlanningSnapshot,
    SanitizedPublicSnapshot,
    VehicleSnapshot,
    VehicleStatus,
)
from env.utils.GraphUtils import Region, RegionIndex
from flta import Privacy as privacy
from flta.Privacy import (
    HMACPrivateRandomProvider,
    PaperCrossBidder,
    PaperReleaseSanitizer,
    LaplaceBidMechanism,
    PrivacyAccountant,
    PrivacyQueryNonce,
    PrivateParcelTokenRegistry,
)
from training.Experiment import _build_runtime_randomness


def _frame() -> DecisionFrameRef:
    return DecisionFrameRef(
        environment_id="env-1",
        episode_id="episode-1",
        decision_frame_id="frame-1",
        current_time_s=100,
    )


def _pickup() -> Parcel:
    return Parcel(
        parcel_id="private-parcel-id",
        parcel_type=ParcelType.PICKUP,
        origin_platform_id="P1",
        road_node_id="private-node-id",
        location=GeoPoint(
            longitude_deg=104.123456,
            latitude_deg=30.654321,
        ),
        region_id="R1",
        arrival_time_s=100,
        deadline_s=220,
        fare_amount=12.0,
        dispatch_station_id=None,
    )


def _vehicle() -> VehicleSnapshot:
    return VehicleSnapshot(
        vehicle_id="P2-EV1",
        platform_id="P2",
        current_road_node_id="n1",
        current_location=GeoPoint(
            longitude_deg=104.0,
            latitude_deg=30.0,
        ),
        status=VehicleStatus.IDLE,
        max_capacity=3,
        speed_km_per_s=0.02,
        service_radius_km=10.0,
        load_count=0,
        route_version=0,
        route_stops=(),
        onboard_parcel_ids=(),
        active_leg_target_stop_id=None,
        active_leg_remaining_distance_km=0.0,
    )


def _identity_mechanism() -> object:
    return privacy.IdentityBidMechanism(
        platform_id="P2",
        random_provider=HMACPrivateRandomProvider(b"i" * 32),
    )


def _runtime_dp_sample(runtime_randomness: object) -> tuple[object, ...]:
    provider = runtime_randomness.private_random_providers["P1"]
    mechanism = LaplaceBidMechanism(
        platform_id="P1",
        config=PrivacyConfig(),
        random_provider=provider,
        accountant=PrivacyAccountant(platform_id="P1"),
    )
    nonce = PrivacyQueryNonce(
        episode_id="episode-1",
        decision_frame_id="frame-1",
        parcel_token="opaque-parcel",
        platform_id="P1",
        query_index=0,
    )
    noisy = mechanism.perturb(
        true_potential_component=0.25,
        true_beta=0.5,
        nonce=nonce,
    )
    pairwise_mask = runtime_randomness.pairwise_key_providers[
        "P1"
    ].derive_mask(
        peer_platform_id="P2",
        round_id=1,
        base_model_version=0,
        round_nonce="fixed-round",
        quantization_scale=1_000,
        tensor_name="weight",
        shape=(2, 2),
        dtype="torch.int64",
    )
    return (
        noisy.privacy_query_id,
        noisy.noisy_potential_component,
        noisy.noisy_beta,
        mechanism.intent_token(nonce),
        pairwise_mask,
    )


def test_research_randomness_reproduces_dp_stream_and_pairwise_masks() -> None:
    config = replace(
        ExperimentConfig(),
        random_mode=RandomMode.RESEARCH_REPRODUCIBLE,
    )

    first = _build_runtime_randomness(config)
    second = _build_runtime_randomness(config)
    first_sample = _runtime_dp_sample(first)
    second_sample = _runtime_dp_sample(second)

    assert first_sample[:-1] == second_sample[:-1]
    assert torch.equal(first_sample[-1], second_sample[-1])
    assert first.audit == second.audit


def test_research_randomness_changes_with_master_seed() -> None:
    config = replace(
        ExperimentConfig(),
        random_mode=RandomMode.RESEARCH_REPRODUCIBLE,
    )

    first = _build_runtime_randomness(config)
    changed = _build_runtime_randomness(
        replace(config, master_seed=config.master_seed + 1)
    )
    first_sample = _runtime_dp_sample(first)
    changed_sample = _runtime_dp_sample(changed)

    assert first_sample[:-1] != changed_sample[:-1]
    assert not torch.equal(first_sample[-1], changed_sample[-1])
    assert first.audit.material_fingerprint != (
        changed.audit.material_fingerprint
    )


def test_secure_runtime_randomness_uses_fresh_os_entropy() -> None:
    config = ExperimentConfig()

    first = _build_runtime_randomness(config)
    second = _build_runtime_randomness(config)

    assert first.audit.mode is RandomMode.SECURE_RUNTIME
    assert first.audit.material_fingerprint != (
        second.audit.material_fingerprint
    )
    assert _runtime_dp_sample(first)[:-1] != _runtime_dp_sample(second)[:-1]


def test_region_only_sanitizer_publishes_exact_region_through_whitelist() -> None:
    registry = PrivateParcelTokenRegistry(platform_id="P1")
    sanitizer = privacy.RegionOnlySanitizer(
        platform_id="P1",
        global_region_ids=frozenset(("R1",)),
        token_registry=registry,
        random_provider=HMACPrivateRandomProvider(b"r" * 32),
    )

    (descriptor,) = sanitizer.sanitize(
        OwnReleaseTruthView(
            frame=_frame(),
            platform_id="P1",
            parcels=(_pickup(),),
        )
    )

    assert descriptor.obfuscated_region_id == "R1"
    assert set(asdict(descriptor)) == {
        "parcel_token",
        "obfuscated_region_id",
        "fare_amount",
        "decision_frame_id",
    }
    assert registry.owns(descriptor.parcel_token)
    assert sanitizer.location_privacy_mode == "region_only"
    assert sanitizer.token_registry is registry
    assert sanitizer.global_region_ids == frozenset(("R1",))
    assert not hasattr(descriptor, "location")
    assert not hasattr(descriptor, "road_node_id")
    assert not hasattr(descriptor, "deadline_s")


def test_region_only_sanitizer_rejects_foreign_truth_view() -> None:
    sanitizer = privacy.RegionOnlySanitizer(
        platform_id="P1",
        global_region_ids=frozenset(("R1",)),
        token_registry=PrivateParcelTokenRegistry(platform_id="P1"),
        random_provider=HMACPrivateRandomProvider(b"r" * 32),
    )

    with pytest.raises(ValueError, match="another platform"):
        sanitizer.sanitize(
            OwnReleaseTruthView(
                frame=_frame(),
                platform_id="P2",
                parcels=(),
            )
        )


def test_region_only_repeated_release_uses_fresh_registered_tokens() -> None:
    registry = PrivateParcelTokenRegistry(platform_id="P1")
    sanitizer = privacy.RegionOnlySanitizer(
        platform_id="P1",
        global_region_ids=frozenset(("R1",)),
        token_registry=registry,
        random_provider=HMACPrivateRandomProvider(b"r" * 32),
    )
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


def test_identity_bid_mechanism_preserves_components_with_zero_scale() -> None:
    mechanism = _identity_mechanism()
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

    assert result.noisy_potential_component == 0.25
    assert result.noisy_beta == 0.4
    assert result.potential_scale == 0.0
    assert result.beta_scale == 0.0
    assert result.privacy_query_id
    assert mechanism.intent_token(nonce)
    assert mechanism.bid_privacy_mode == "identity"


def test_paper_components_expose_read_only_privacy_metadata() -> None:
    registry = PrivateParcelTokenRegistry(platform_id="P1")
    sanitizer = PaperReleaseSanitizer(
        platform_id="P1",
        obfuscator=object(),
        submission_verifier=object(),
        token_registry=registry,
        random_provider=HMACPrivateRandomProvider(b"p" * 32),
    )
    mechanism = LaplaceBidMechanism(
        platform_id="P2",
        config=PrivacyConfig(),
        random_provider=HMACPrivateRandomProvider(b"d" * 32),
        accountant=PrivacyAccountant(platform_id="P2"),
    )

    assert sanitizer.location_privacy_mode == "obfuscated"
    assert sanitizer.token_registry is registry
    assert mechanism.bid_privacy_mode == "dp"
    with pytest.raises(AttributeError):
        setattr(sanitizer, "location_privacy_mode", "region_only")
    with pytest.raises(AttributeError):
        setattr(mechanism, "bid_privacy_mode", "identity")


def test_bid_component_scales_are_nonnegative() -> None:
    privacy.NoisyBidComponents(
        privacy_query_id="identity-query",
        noisy_potential_component=0.2,
        noisy_beta=0.3,
        potential_scale=0.0,
        beta_scale=0.0,
    )

    with pytest.raises(ValueError, match="non-negative"):
        privacy.NoisyBidComponents(
            privacy_query_id="invalid-query",
            noisy_potential_component=0.2,
            noisy_beta=0.3,
            potential_scale=-0.1,
            beta_scale=0.0,
        )


def test_paper_cross_bidder_uses_generic_identity_mechanism() -> None:
    registry = PrivateParcelTokenRegistry(platform_id="P2")
    regions = RegionIndex(
        regions=(
            Region(
                region_id="R1",
                node_ids=frozenset(("n1",)),
            ),
        ),
        graph_node_ids=("n1",),
    )
    bidder = PaperCrossBidder(
        platform_id="P2",
        supported_region_ids=frozenset(("R1",)),
        region_index=regions,
        auction_config=AuctionConfig(
            potential_quality_weight=0.5,
            historical_quality_weight=0.5,
        ),
        bid_mechanism=_identity_mechanism(),
        own_token_registry=registry,
    )
    descriptor = PaperReleaseSanitizer.public_descriptor(
        parcel_token="foreign-token",
        obfuscated_region_id="R1",
        fare_amount=10.0,
        decision_frame_id="frame-1",
    )

    (bundle,) = bidder.build_intents(
        SanitizedPublicSnapshot(
            frame=_frame(),
            descriptors=(descriptor,),
        ),
        PlatformPlanningSnapshot(
            frame=_frame(),
            platform_id="P2",
            vehicles=(_vehicle(),),
        ),
    )

    assert bundle.server_payload.noisy_potential_component == (
        bundle.private_receipt.true_potential_component
    )
    assert bundle.server_payload.noisy_beta == (
        bundle.private_receipt.true_beta
    )
    assert bidder.bid_privacy_mode == "identity"
    assert bidder.enabled
    assert bidder.token_registry is registry
    assert bidder.supported_region_ids == frozenset(("R1",))


def test_paper_cross_bidder_rejects_ambiguous_mechanism_configuration() -> None:
    mechanism = _identity_mechanism()
    registry = PrivateParcelTokenRegistry(platform_id="P2")
    regions = RegionIndex(
        regions=(
            Region(
                region_id="R1",
                node_ids=frozenset(("n1",)),
            ),
        ),
        graph_node_ids=("n1",),
    )

    with pytest.raises(ValueError, match="exactly one"):
        PaperCrossBidder(
            platform_id="P2",
            supported_region_ids=frozenset(("R1",)),
            region_index=regions,
            auction_config=AuctionConfig(),
            bid_mechanism=mechanism,
            laplace_mechanism=mechanism,
            own_token_registry=registry,
        )
    with pytest.raises(ValueError, match="supported Region"):
        PaperCrossBidder(
            platform_id="P2",
            supported_region_ids=frozenset(),
            region_index=regions,
            auction_config=AuctionConfig(),
            bid_mechanism=mechanism,
            own_token_registry=registry,
        )
