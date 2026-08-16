"""Location-publication and client-side bid mechanisms.

Exact parcel truth enters only origin release sanitizers. Candidate platforms
receive the frozen public descriptor and combine it with their own planning
snapshot. Runtime secret material is injected and deliberately has no
serialization path.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import md5
import hmac
from math import asin, cos, fsum, isfinite, radians, sin, sqrt
import secrets
from types import MappingProxyType
from typing import Iterable, Mapping, Protocol, Sequence

import numpy as np
import torch

from config import (
    AuctionConfig,
    ExperimentConfig,
    PrivacyConfig,
    SeedDomain,
)
from env.Domain import (
    CandidateAction,
    CandidateIntentBundle,
    CandidateParticipationDecision,
    CandidateParticipationObservation,
    CandidateParticipationPolicy,
    CandidateParticipationRecord,
    CandidatePrivateReceipt,
    DecisionFrameRef,
    GeoPoint,
    OwnReleaseTruthView,
    Parcel,
    ParcelType,
    PlatformPlanningSnapshot,
    PublicParcelDescriptor,
    QualityOfferInput,
    SanitizedPublicSnapshot,
    SealedBidIntent,
    VehicleSnapshot,
)
from env.utils.GraphUtils import RegionIndex, StationIndex
from utility import (
    laplace_scale,
    potential_service_quality,
    quality_discounted_bid,
)


_EARTH_RADIUS_KM = 6_371.0088
_DISTANCE_TOLERANCE_KM = 1e-12
_SECURE_SIGNATURE_HEX_LENGTH = 32
_RNG_CONTEXT_VERSION = "privacy-v1"
_PAIRWISE_MASK_CONTEXT_VERSION = "fl-pairwise-mask-v1"


class PrivateRandomProvider(Protocol):
    """Client-only, domain-separated deterministic random source."""

    @property
    def provider_name(self) -> str: ...

    def generator(
        self,
        *,
        domain: str,
        context: Sequence[str],
    ) -> np.random.Generator: ...

    def opaque_token(
        self,
        *,
        domain: str,
        context: Sequence[str],
        byte_count: int = 16,
    ) -> str: ...


class PairwiseKeyProvider(Protocol):
    """Client-only full-ring PRG interface; raw shared keys never leave it."""

    @property
    def platform_id(self) -> str: ...

    @property
    def provider_name(self) -> str: ...

    def derive_mask(
        self,
        *,
        peer_platform_id: str,
        round_id: int,
        base_model_version: int,
        round_nonce: str,
        quantization_scale: int,
        tensor_name: str,
        shape: tuple[int, ...],
        dtype: str,
    ) -> torch.Tensor: ...


class RegionSubmissionVerifier(Protocol):
    """Server-side verifier that cannot receive parcel truth."""

    def verify(self, submission: ObfuscatedRegionSubmission) -> bool: ...


class HMACPrivateRandomProvider:
    """HMAC-SHA256 KDF backed by runtime-only secret key material."""

    __slots__ = ("__key", "_provider_name")

    def __init__(
        self,
        secret_key: bytes,
        *,
        provider_name: str = "runtime-private",
    ) -> None:
        if (
            not isinstance(secret_key, bytes)
            or len(secret_key) < 32
        ):
            raise ValueError(
                "private RNG secret key must contain at least 32 bytes"
            )
        _require_id("provider_name", provider_name)
        self.__key = secret_key
        self._provider_name = provider_name

    @classmethod
    def generate(cls) -> HMACPrivateRandomProvider:
        """Create a provider from operating-system entropy."""
        return cls(secrets.token_bytes(32))

    @property
    def provider_name(self) -> str:
        return self._provider_name

    def generator(
        self,
        *,
        domain: str,
        context: Sequence[str],
    ) -> np.random.Generator:
        digest = self._digest(domain=domain, context=context)
        seed = int.from_bytes(digest[:16], "big")
        return np.random.Generator(np.random.PCG64(seed))

    def opaque_token(
        self,
        *,
        domain: str,
        context: Sequence[str],
        byte_count: int = 16,
    ) -> str:
        if not isinstance(byte_count, int) or not 1 <= byte_count <= 32:
            raise ValueError("token byte_count must be in [1, 32]")
        return self._digest(
            domain=domain,
            context=context,
        )[:byte_count].hex()

    def __repr__(self) -> str:
        return (
            "HMACPrivateRandomProvider("
            f"provider_name={self.provider_name!r}, <runtime-secret>)"
        )

    def __reduce_ex__(self, protocol: int) -> object:
        del protocol
        raise TypeError("runtime private RNG providers cannot be serialized")

    def _digest(
        self,
        *,
        domain: str,
        context: Sequence[str],
    ) -> bytes:
        encoded = _encode_rng_context(domain=domain, context=context)
        return hmac.digest(self.__key, encoded, "sha256")


class HMACPairwiseKeyProvider:
    """Runtime-only HMAC-KDF/PRG over pre-established pairwise secrets."""

    __slots__ = (
        "__shared_secrets_by_peer_id",
        "_platform_id",
        "_provider_name",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        shared_secrets_by_peer_id: Mapping[str, bytes],
        provider_name: str = "runtime-client-private",
    ) -> None:
        _require_id("platform_id", platform_id)
        _require_id("provider_name", provider_name)
        copied: dict[str, bytes] = {}
        for peer_platform_id, shared_secret in (
            shared_secrets_by_peer_id.items()
        ):
            _require_id("peer_platform_id", peer_platform_id)
            if peer_platform_id == platform_id:
                raise ValueError(
                    "pairwise provider cannot contain a self secret"
                )
            if (
                not isinstance(shared_secret, bytes)
                or len(shared_secret) < 32
            ):
                raise ValueError(
                    "pairwise shared secrets must contain at least 32 bytes"
                )
            copied[peer_platform_id] = bytes(shared_secret)
        if not copied:
            raise ValueError(
                "pairwise provider requires at least one peer secret"
            )
        self._platform_id = platform_id
        self._provider_name = provider_name
        self.__shared_secrets_by_peer_id = MappingProxyType(copied)

    @property
    def platform_id(self) -> str:
        return self._platform_id

    @property
    def provider_name(self) -> str:
        return self._provider_name

    def derive_mask(
        self,
        *,
        peer_platform_id: str,
        round_id: int,
        base_model_version: int,
        round_nonce: str,
        quantization_scale: int,
        tensor_name: str,
        shape: tuple[int, ...],
        dtype: str,
    ) -> torch.Tensor:
        _require_id("peer_platform_id", peer_platform_id)
        _require_id("round_nonce", round_nonce)
        _require_id("tensor_name", tensor_name)
        if (
            not isinstance(round_id, int)
            or isinstance(round_id, bool)
            or round_id <= 0
        ):
            raise ValueError("pairwise mask round_id must be positive")
        if (
            not isinstance(base_model_version, int)
            or isinstance(base_model_version, bool)
            or base_model_version < 0
        ):
            raise ValueError(
                "pairwise mask base_model_version must be non-negative"
            )
        if (
            type(quantization_scale) is not int
            or quantization_scale <= 0
        ):
            raise ValueError(
                "pairwise mask quantization_scale must be positive"
            )
        copied_shape = tuple(shape)
        if (
            not copied_shape
            or any(
                not isinstance(size, int)
                or isinstance(size, bool)
                or size <= 0
                for size in copied_shape
            )
        ):
            raise ValueError(
                "pairwise mask shape must contain positive dimensions"
            )
        _require_pairwise_ring_dtype(dtype)
        try:
            shared_secret = self.__shared_secrets_by_peer_id[
                peer_platform_id
            ]
        except KeyError as error:
            raise ValueError(
                "pairwise provider has no secret for this peer"
            ) from error
        left, right = sorted(
            (self.platform_id, peer_platform_id)
        )
        encoded_context = _encode_pairwise_mask_context(
            left_platform_id=left,
            right_platform_id=right,
            round_id=round_id,
            base_model_version=base_model_version,
            round_nonce=round_nonce,
            quantization_scale=quantization_scale,
            tensor_name=tensor_name,
            shape=copied_shape,
            dtype=dtype,
        )
        element_count = int(np.prod(copied_shape))
        block_count = (element_count + 3) // 4
        stream = b"".join(
            hmac.digest(
                shared_secret,
                encoded_context
                + counter.to_bytes(8, "big"),
                "sha256",
            )
            for counter in range(block_count)
        )
        words = np.frombuffer(
            stream[: element_count * 8],
            dtype=">u8",
        ).astype(np.uint64)
        signed_words = words.view(np.int64)
        return torch.from_numpy(
            signed_words.copy(),
        ).reshape(copied_shape)

    def __repr__(self) -> str:
        return (
            "HMACPairwiseKeyProvider("
            f"platform_id={self.platform_id!r}, "
            f"provider_name={self.provider_name!r}, "
            "<runtime-pairwise-keys>)"
        )

    def __reduce_ex__(self, protocol: int) -> object:
        del protocol
        raise TypeError(
            "runtime pairwise key providers cannot be serialized"
        )

    def __getstate__(self) -> object:
        raise TypeError(
            "runtime pairwise key providers cannot be serialized"
        )


class L2LSH:
    """The paper's κ two-dimensional L2LSH projections."""

    __slots__ = ("_bucket_width", "_offsets", "_projections")

    def __init__(
        self,
        *,
        projections: np.ndarray,
        offsets: np.ndarray,
        bucket_width: float,
    ) -> None:
        projections_array = np.asarray(
            projections,
            dtype=np.float64,
        )
        offsets_array = np.asarray(offsets, dtype=np.float64)
        if (
            projections_array.ndim != 2
            or projections_array.shape[0] == 0
            or projections_array.shape[1] != 2
        ):
            raise ValueError("L2LSH projections must have shape [k, 2]")
        if offsets_array.shape != (projections_array.shape[0],):
            raise ValueError("L2LSH offsets must have shape [k]")
        if (
            not np.isfinite(projections_array).all()
            or not np.isfinite(offsets_array).all()
        ):
            raise ValueError("L2LSH parameters must be finite")
        if not isfinite(float(bucket_width)) or bucket_width <= 0:
            raise ValueError("L2LSH bucket_width must be positive")
        if bool(
            (
                (offsets_array < 0)
                | (offsets_array >= float(bucket_width))
            ).any()
        ):
            raise ValueError(
                "L2LSH offsets must lie in [0, bucket_width)"
            )
        projections_array = projections_array.copy()
        offsets_array = offsets_array.copy()
        projections_array.setflags(write=False)
        offsets_array.setflags(write=False)
        self._projections = projections_array
        self._offsets = offsets_array
        self._bucket_width = float(bucket_width)

    @classmethod
    def from_seed(
        cls,
        *,
        hash_count: int,
        bucket_width: float,
        seed: int,
    ) -> L2LSH:
        if (
            not isinstance(hash_count, int)
            or isinstance(hash_count, bool)
            or hash_count <= 0
        ):
            raise ValueError("L2LSH hash_count must be positive")
        if (
            not isinstance(seed, int)
            or isinstance(seed, bool)
            or seed < 0
        ):
            raise ValueError("L2LSH seed must be non-negative")
        if not isfinite(float(bucket_width)) or bucket_width <= 0:
            raise ValueError("L2LSH bucket_width must be positive")
        rng = np.random.default_rng(seed)
        return cls(
            projections=rng.normal(size=(hash_count, 2)),
            offsets=rng.uniform(
                0.0,
                float(bucket_width),
                size=hash_count,
            ),
            bucket_width=bucket_width,
        )

    @property
    def hash_count(self) -> int:
        return int(self._projections.shape[0])

    def signature(self, point: GeoPoint) -> tuple[int, ...]:
        coordinates = np.asarray(
            (point.longitude_deg, point.latitude_deg),
            dtype=np.float64,
        )
        buckets = np.floor(
            (
                self._projections @ coordinates
                + self._offsets
            )
            / self._bucket_width
        )
        return tuple(int(value) for value in buckets)

    @staticmethod
    def hash_distance(
        left: Sequence[int],
        right: Sequence[int],
    ) -> int:
        left_values = tuple(left)
        right_values = tuple(right)
        if (
            not left_values
            or len(left_values) != len(right_values)
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                for value in left_values + right_values
            )
        ):
            raise ValueError(
                "LSH signatures must be equal-length integer tuples"
            )
        return sum(
            abs(left_value - right_value)
            for left_value, right_value in zip(
                left_values,
                right_values,
                strict=True,
            )
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class RegionLandmark:
    region_id: str
    location: GeoPoint

    def __post_init__(self) -> None:
        _require_id("region_id", self.region_id)


@dataclass(frozen=True, slots=True, kw_only=True)
class ObfuscatedRegionSubmission:
    """Origin-to-server submission with no exact location."""

    obfuscated_region_id: str
    secure_signature: str

    def __post_init__(self) -> None:
        _require_id(
            "obfuscated_region_id",
            self.obfuscated_region_id,
        )
        if (
            len(self.secure_signature)
            != _SECURE_SIGNATURE_HEX_LENGTH
            or any(
                character not in "0123456789abcdef"
                for character in self.secure_signature
            )
        ):
            raise ValueError(
                "secure_signature must be a lowercase MD5 hex digest"
            )


def secure_region_signature(signature: Sequence[int]) -> str:
    """Paper Eq. (15) with a frozen comma-delimited integer encoding."""
    values = tuple(signature)
    if not values or any(
        not isinstance(value, int) or isinstance(value, bool)
        for value in values
    ):
        raise ValueError("region signature must contain integers")
    canonical = ",".join(str(value) for value in values).encode(
        "ascii"
    )
    return md5(canonical, usedforsecurity=False).hexdigest()


class RegionSignatureIndex:
    """Server lookup supporting the paper's signature-collision ambiguity."""

    __slots__ = (
        "_landmarks",
        "_landmarks_by_region_id",
        "_lsh",
        "_raw_signatures_by_region_id",
        "_region_ids_by_secure_signature",
    )

    def __init__(
        self,
        *,
        lsh: L2LSH,
        landmarks: Iterable[RegionLandmark],
    ) -> None:
        ordered = tuple(
            sorted(landmarks, key=lambda item: item.region_id)
        )
        if not ordered:
            raise ValueError(
                "RegionSignatureIndex requires at least one landmark"
            )
        landmarks_by_id: dict[str, RegionLandmark] = {}
        raw_by_id: dict[str, tuple[int, ...]] = {}
        region_ids_by_secure: dict[str, list[str]] = {}
        for landmark in ordered:
            if landmark.region_id in landmarks_by_id:
                raise ValueError(
                    f"duplicate Region landmark: {landmark.region_id}"
                )
            raw_signature = lsh.signature(landmark.location)
            secure_signature = secure_region_signature(raw_signature)
            landmarks_by_id[landmark.region_id] = landmark
            raw_by_id[landmark.region_id] = raw_signature
            region_ids_by_secure.setdefault(
                secure_signature,
                [],
            ).append(landmark.region_id)
        self._lsh = lsh
        self._landmarks = ordered
        self._landmarks_by_region_id = MappingProxyType(
            landmarks_by_id
        )
        self._raw_signatures_by_region_id = MappingProxyType(
            raw_by_id
        )
        self._region_ids_by_secure_signature = MappingProxyType(
            {
                signature: tuple(region_ids)
                for signature, region_ids
                in region_ids_by_secure.items()
            }
        )

    @classmethod
    def from_experiment_config(
        cls,
        *,
        station_index: StationIndex,
        experiment_config: ExperimentConfig,
    ) -> RegionSignatureIndex:
        """Use every global station center as its Region's landmark."""
        experiment_config.privacy.validate()
        stations = station_index.stations
        expected_count = (
            experiment_config.privacy.location_landmark_count
        )
        if len(stations) != expected_count:
            raise ValueError(
                "global Station count differs from privacy landmark count"
            )
        return cls(
            lsh=L2LSH.from_seed(
                hash_count=experiment_config.privacy.lsh_hash_count,
                bucket_width=(
                    experiment_config.privacy.lsh_bucket_width
                ),
                seed=experiment_config.derive_seed(
                    SeedDomain.LOCATION_LSH
                ),
            ),
            landmarks=(
                RegionLandmark(
                    region_id=station.region_id,
                    location=station.location,
                )
                for station in stations
            ),
        )

    @property
    def landmarks(self) -> tuple[RegionLandmark, ...]:
        return self._landmarks

    @property
    def lsh(self) -> L2LSH:
        return self._lsh

    def raw_signature_for_region(
        self,
        region_id: str,
    ) -> tuple[int, ...]:
        try:
            return self._raw_signatures_by_region_id[region_id]
        except KeyError as error:
            raise KeyError(f"unknown Region landmark: {region_id}") from error

    def secure_signature_for_region(self, region_id: str) -> str:
        return secure_region_signature(
            self.raw_signature_for_region(region_id)
        )

    def region_ids_for_secure_signature(
        self,
        secure_signature: str,
    ) -> tuple[str, ...]:
        return self._region_ids_by_secure_signature.get(
            secure_signature,
            (),
        )

    def verify_submission(
        self,
        *,
        obfuscated_region_id: str,
        secure_signature: str,
    ) -> bool:
        return obfuscated_region_id in (
            self.region_ids_for_secure_signature(secure_signature)
        )


class RegionSignatureVerifier:
    """Server-safe Algorithm 2 adapter over a signature lookup table."""

    __slots__ = ("_signature_index",)

    def __init__(self, signature_index: RegionSignatureIndex) -> None:
        self._signature_index = signature_index

    def verify(self, submission: ObfuscatedRegionSubmission) -> bool:
        if not isinstance(submission, ObfuscatedRegionSubmission):
            raise TypeError(
                "verifier accepts only ObfuscatedRegionSubmission"
            )
        return self._signature_index.verify_submission(
            obfuscated_region_id=submission.obfuscated_region_id,
            secure_signature=submission.secure_signature,
        )


class DeadlineAwareLocationObfuscator:
    """Algorithms 1–2 with the project's explicit radius/fallback rules."""

    __slots__ = (
        "_max_travel_speed_km_per_s",
        "_random_provider",
        "_signature_index",
        "_time_threshold_s",
    )

    def __init__(
        self,
        *,
        signature_index: RegionSignatureIndex,
        random_provider: PrivateRandomProvider,
        time_threshold_s: int,
        max_travel_speed_km_per_s: float,
    ) -> None:
        if (
            not isinstance(time_threshold_s, int)
            or isinstance(time_threshold_s, bool)
            or time_threshold_s <= 0
        ):
            raise ValueError("location time threshold must be positive")
        if (
            not isfinite(float(max_travel_speed_km_per_s))
            or max_travel_speed_km_per_s <= 0
        ):
            raise ValueError("maximum travel speed must be positive")
        self._signature_index = signature_index
        self._random_provider = random_provider
        self._time_threshold_s = time_threshold_s
        self._max_travel_speed_km_per_s = float(
            max_travel_speed_km_per_s
        )

    @classmethod
    def from_experiment_config(
        cls,
        *,
        signature_index: RegionSignatureIndex,
        random_provider: PrivateRandomProvider,
        experiment_config: ExperimentConfig,
    ) -> DeadlineAwareLocationObfuscator:
        experiment_config.privacy.validate()
        experiment_config.ev.validate()
        return cls(
            signature_index=signature_index,
            random_provider=random_provider,
            time_threshold_s=(
                experiment_config.privacy
                .location_obfuscation_time_threshold_s
            ),
            max_travel_speed_km_per_s=(
                max(
                    experiment_config.ev.for_platform(
                        platform_id
                    ).speed_km_per_s
                    for platform_id
                    in experiment_config.platform_ids
                )
            ),
        )

    def obfuscate(
        self,
        *,
        parcel: Parcel,
        frame: DecisionFrameRef,
        query_index: int,
    ) -> ObfuscatedRegionSubmission | None:
        if not isinstance(frame, DecisionFrameRef):
            raise TypeError("frame must be a DecisionFrameRef")
        if parcel.parcel_type is not ParcelType.PICKUP:
            raise ValueError("only pickup parcels can be obfuscated")
        if (
            not isinstance(query_index, int)
            or isinstance(query_index, bool)
            or query_index < 0
        ):
            raise ValueError("location query_index must be non-negative")
        deadline_s = parcel.deadline_s
        if deadline_s is None or deadline_s < frame.current_time_s:
            return None
        radius_km = (
            min(
                self._time_threshold_s,
                deadline_s - frame.current_time_s,
            )
            * self._max_travel_speed_km_per_s
        )
        within_radius = tuple(
            landmark
            for landmark in self._signature_index.landmarks
            if (
                _great_circle_distance_km(
                    parcel.location,
                    landmark.location,
                )
                <= radius_km + _DISTANCE_TOLERANCE_KM
            )
        )
        if not within_radius:
            return None

        parcel_signature = self._signature_index.lsh.signature(
            parcel.location
        )
        collisions = tuple(
            landmark
            for landmark in within_radius
            if (
                self._signature_index.raw_signature_for_region(
                    landmark.region_id
                )
                == parcel_signature
            )
        )
        if collisions:
            selection_pool = collisions
        else:
            distances = {
                landmark.region_id: self._signature_index.lsh.hash_distance(
                    parcel_signature,
                    self._signature_index.raw_signature_for_region(
                        landmark.region_id
                    ),
                )
                for landmark in within_radius
            }
            minimum_distance = min(distances.values())
            selection_pool = tuple(
                landmark
                for landmark in within_radius
                if distances[landmark.region_id] == minimum_distance
            )
        context = (
            frame.episode_id,
            frame.decision_frame_id,
            parcel.parcel_id,
            parcel.origin_platform_id,
            str(query_index),
        )
        rng = self._random_provider.generator(
            domain="location-region-choice",
            context=context,
        )
        selected = selection_pool[
            int(rng.integers(0, len(selection_pool)))
        ]
        submission = ObfuscatedRegionSubmission(
            obfuscated_region_id=selected.region_id,
            secure_signature=(
                self._signature_index.secure_signature_for_region(
                    selected.region_id
                )
            ),
        )
        return submission


class PrivateParcelTokenRegistry:
    """Platform-private origin-token membership used to block self-bids."""

    __slots__ = ("_platform_id", "_tokens")

    def __init__(self, *, platform_id: str) -> None:
        _require_id("platform_id", platform_id)
        self._platform_id = platform_id
        self._tokens: set[str] = set()

    @property
    def platform_id(self) -> str:
        return self._platform_id

    @property
    def registered_token_count(self) -> int:
        return len(self._tokens)

    def register(self, parcel_token: str) -> None:
        _require_id("parcel_token", parcel_token)
        if parcel_token in self._tokens:
            raise ValueError("duplicate private parcel token")
        self._tokens.add(parcel_token)

    def owns(self, parcel_token: str) -> bool:
        return parcel_token in self._tokens

    def __repr__(self) -> str:
        return (
            "PrivateParcelTokenRegistry("
            f"platform_id={self._platform_id!r}, <private>)"
        )

    def __reduce_ex__(self, protocol: int) -> object:
        del protocol
        raise TypeError("private parcel token registries cannot be serialized")


class PaperReleaseSanitizer:
    """Origin-only adapter from exact truth to the public whitelist."""

    __slots__ = (
        "_obfuscator",
        "_query_counts",
        "_random_provider",
        "_submission_verifier",
        "_token_registry",
        "platform_id",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        obfuscator: DeadlineAwareLocationObfuscator,
        submission_verifier: RegionSubmissionVerifier,
        token_registry: PrivateParcelTokenRegistry,
        random_provider: PrivateRandomProvider,
    ) -> None:
        _require_id("platform_id", platform_id)
        if token_registry.platform_id != platform_id:
            raise ValueError("token registry belongs to another platform")
        self.platform_id = platform_id
        self._obfuscator = obfuscator
        self._submission_verifier = submission_verifier
        self._token_registry = token_registry
        self._random_provider = random_provider
        self._query_counts: dict[tuple[str, str], int] = {}

    @property
    def location_privacy_mode(self) -> str:
        return "obfuscated"

    @property
    def token_registry(self) -> PrivateParcelTokenRegistry:
        return self._token_registry

    def sanitize(
        self,
        own_release_view: OwnReleaseTruthView,
    ) -> tuple[PublicParcelDescriptor, ...]:
        if own_release_view.platform_id != self.platform_id:
            raise ValueError("release truth view belongs to another platform")
        descriptors: list[PublicParcelDescriptor] = []
        for parcel in sorted(
            own_release_view.parcels,
            key=lambda item: item.parcel_id,
        ):
            query_key = (
                own_release_view.frame.episode_id,
                parcel.parcel_id,
            )
            query_index = self._query_counts.get(query_key, 0)
            self._query_counts[query_key] = query_index + 1
            submission = self._obfuscator.obfuscate(
                parcel=parcel,
                frame=own_release_view.frame,
                query_index=query_index,
            )
            if submission is None:
                continue
            if not self._submission_verifier.verify(submission):
                continue
            context = (
                own_release_view.frame.episode_id,
                own_release_view.frame.decision_frame_id,
                parcel.parcel_id,
                self.platform_id,
                str(query_index),
            )
            parcel_token = self._random_provider.opaque_token(
                domain="public-parcel-token",
                context=context,
            )
            self._token_registry.register(parcel_token)
            descriptors.append(
                self.public_descriptor(
                    parcel_token=parcel_token,
                    obfuscated_region_id=(
                        submission.obfuscated_region_id
                    ),
                    fare_amount=parcel.fare_amount,
                    decision_frame_id=(
                        own_release_view.frame.decision_frame_id
                    ),
                )
            )
        return tuple(descriptors)

    @staticmethod
    def public_descriptor(
        *,
        parcel_token: str,
        obfuscated_region_id: str,
        fare_amount: float,
        decision_frame_id: str,
    ) -> PublicParcelDescriptor:
        return PublicParcelDescriptor(
            parcel_token=parcel_token,
            obfuscated_region_id=obfuscated_region_id,
            fare_amount=fare_amount,
            decision_frame_id=decision_frame_id,
        )


class RegionOnlySanitizer:
    """Controlled ablation that publishes only the exact region ID."""

    __slots__ = (
        "_global_region_ids",
        "_query_counts",
        "_random_provider",
        "_token_registry",
        "platform_id",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        global_region_ids: frozenset[str],
        token_registry: PrivateParcelTokenRegistry,
        random_provider: PrivateRandomProvider,
    ) -> None:
        _require_id("platform_id", platform_id)
        if token_registry.platform_id != platform_id:
            raise ValueError("token registry belongs to another platform")
        global_region_ids = frozenset(global_region_ids)
        if not global_region_ids or any(
            not isinstance(region_id, str) or not region_id
            for region_id in global_region_ids
        ):
            raise ValueError(
                "global Region IDs must be a non-empty set"
            )
        self.platform_id = platform_id
        self._global_region_ids = global_region_ids
        self._token_registry = token_registry
        self._random_provider = random_provider
        self._query_counts: dict[tuple[str, str], int] = {}

    @property
    def location_privacy_mode(self) -> str:
        return "region_only"

    @property
    def token_registry(self) -> PrivateParcelTokenRegistry:
        return self._token_registry

    @property
    def global_region_ids(self) -> frozenset[str]:
        return self._global_region_ids

    def sanitize(
        self,
        own_release_view: OwnReleaseTruthView,
    ) -> tuple[PublicParcelDescriptor, ...]:
        if own_release_view.platform_id != self.platform_id:
            raise ValueError("release truth view belongs to another platform")
        descriptors: list[PublicParcelDescriptor] = []
        for parcel in sorted(
            own_release_view.parcels,
            key=lambda item: item.parcel_id,
        ):
            if parcel.region_id not in self._global_region_ids:
                raise ValueError(
                    "released parcel has an unknown global Region"
                )
            query_key = (
                own_release_view.frame.episode_id,
                parcel.parcel_id,
            )
            query_index = self._query_counts.get(query_key, 0)
            self._query_counts[query_key] = query_index + 1
            context = (
                own_release_view.frame.episode_id,
                own_release_view.frame.decision_frame_id,
                parcel.parcel_id,
                self.platform_id,
                str(query_index),
            )
            parcel_token = self._random_provider.opaque_token(
                domain="public-parcel-token",
                context=context,
            )
            self._token_registry.register(parcel_token)
            descriptors.append(
                PaperReleaseSanitizer.public_descriptor(
                    parcel_token=parcel_token,
                    obfuscated_region_id=parcel.region_id,
                    fare_amount=parcel.fare_amount,
                    decision_frame_id=(
                        own_release_view.frame.decision_frame_id
                    ),
                )
            )
        return tuple(descriptors)


@dataclass(frozen=True, slots=True, kw_only=True)
class PrivacyQueryNonce:
    """Frozen domain-separation context for one candidate intent."""

    episode_id: str
    decision_frame_id: str
    parcel_token: str
    platform_id: str
    query_index: int

    def __post_init__(self) -> None:
        _require_id("episode_id", self.episode_id)
        _require_id("decision_frame_id", self.decision_frame_id)
        _require_id("parcel_token", self.parcel_token)
        _require_id("platform_id", self.platform_id)
        if (
            not isinstance(self.query_index, int)
            or isinstance(self.query_index, bool)
            or self.query_index < 0
        ):
            raise ValueError("privacy query_index must be non-negative")

    @property
    def context(self) -> tuple[str, str, str, str, str]:
        return (
            self.episode_id,
            self.decision_frame_id,
            self.parcel_token,
            self.platform_id,
            str(self.query_index),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class NoisyBidComponents:
    privacy_query_id: str
    noisy_potential_component: float
    noisy_beta: float
    potential_scale: float
    beta_scale: float

    def __post_init__(self) -> None:
        _require_id("privacy_query_id", self.privacy_query_id)
        for name in (
            "noisy_potential_component",
            "noisy_beta",
            "potential_scale",
            "beta_scale",
        ):
            if not isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if self.potential_scale < 0 or self.beta_scale < 0:
            raise ValueError("bid component scales must be non-negative")


class BidMechanism(Protocol):
    """Client-side transformation from true to sealed bid components."""

    platform_id: str

    @property
    def bid_privacy_mode(self) -> str: ...

    def perturb(
        self,
        *,
        true_potential_component: float,
        true_beta: float,
        nonce: PrivacyQueryNonce,
    ) -> NoisyBidComponents: ...

    def intent_token(self, nonce: PrivacyQueryNonce) -> str: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class PrivacyBudgetSnapshot:
    platform_id: str
    intent_count: int
    component_query_count: int
    composed_epsilon: float

    def __post_init__(self) -> None:
        _require_id("platform_id", self.platform_id)
        for name in ("intent_count", "component_query_count"):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise ValueError(f"{name} must be non-negative")
        if (
            not isfinite(float(self.composed_epsilon))
            or self.composed_epsilon < 0
        ):
            raise ValueError("composed_epsilon must be non-negative")


class PrivacyAccountant:
    """Conservative sequential composition for generated bid components."""

    __slots__ = (
        "_component_query_count",
        "_epsilon_charges",
        "_platform_id",
        "_query_ids",
    )

    def __init__(self, *, platform_id: str) -> None:
        _require_id("platform_id", platform_id)
        self._platform_id = platform_id
        self._query_ids: set[str] = set()
        self._component_query_count = 0
        self._epsilon_charges: list[float] = []

    @property
    def platform_id(self) -> str:
        return self._platform_id

    def consume(
        self,
        *,
        privacy_query_id: str,
        epsilon_per_component: float,
        component_count: int,
    ) -> None:
        _require_id("privacy_query_id", privacy_query_id)
        if privacy_query_id in self._query_ids:
            raise ValueError("duplicate privacy query")
        if (
            not isfinite(float(epsilon_per_component))
            or epsilon_per_component <= 0
        ):
            raise ValueError("epsilon_per_component must be positive")
        if (
            not isinstance(component_count, int)
            or isinstance(component_count, bool)
            or component_count <= 0
        ):
            raise ValueError("component_count must be positive")
        self._query_ids.add(privacy_query_id)
        self._component_query_count += component_count
        self._epsilon_charges.append(
            float(epsilon_per_component) * component_count
        )

    def snapshot(self) -> PrivacyBudgetSnapshot:
        return PrivacyBudgetSnapshot(
            platform_id=self._platform_id,
            intent_count=len(self._query_ids),
            component_query_count=self._component_query_count,
            composed_epsilon=fsum(self._epsilon_charges),
        )


class LaplaceBidMechanism:
    """Client-side Eq. (16), with independent A/B noise domains."""

    __slots__ = (
        "_accountant",
        "_config",
        "_random_provider",
        "platform_id",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        config: PrivacyConfig,
        random_provider: PrivateRandomProvider,
        accountant: PrivacyAccountant,
    ) -> None:
        _require_id("platform_id", platform_id)
        config.validate()
        if accountant.platform_id != platform_id:
            raise ValueError("privacy accountant belongs to another platform")
        if random_provider.provider_name != config.dp_rng_provider_name:
            raise ValueError(
                "runtime DP RNG provider name differs from configuration"
            )
        self.platform_id = platform_id
        self._config = config
        self._random_provider = random_provider
        self._accountant = accountant

    @property
    def bid_privacy_mode(self) -> str:
        return "dp"

    def perturb(
        self,
        *,
        true_potential_component: float,
        true_beta: float,
        nonce: PrivacyQueryNonce,
    ) -> NoisyBidComponents:
        if nonce.platform_id != self.platform_id:
            raise ValueError("privacy nonce belongs to another platform")
        for name, value in (
            ("true_potential_component", true_potential_component),
            ("true_beta", true_beta),
        ):
            if not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
            if self._config.paper_reproduction_mode and not 0 <= value <= 1:
                raise ValueError(
                    f"{name} must be in [0, 1] in paper mode"
                )
        potential_scale = laplace_scale(
            self._config.potential_component_sensitivity,
            self._config.epsilon_a,
        )
        beta_scale = laplace_scale(
            self._config.historical_component_sensitivity,
            self._config.epsilon_a,
        )
        privacy_query_id = self._random_provider.opaque_token(
            domain="auction-dp-query-id",
            context=nonce.context,
        )
        self._accountant.consume(
            privacy_query_id=privacy_query_id,
            epsilon_per_component=self._config.epsilon_a,
            component_count=2,
        )
        potential_rng = self._random_provider.generator(
            domain="auction-dp-component-a",
            context=nonce.context,
        )
        beta_rng = self._random_provider.generator(
            domain="auction-dp-component-b",
            context=nonce.context,
        )
        return NoisyBidComponents(
            privacy_query_id=privacy_query_id,
            noisy_potential_component=(
                float(true_potential_component)
                + float(potential_rng.laplace(0.0, potential_scale))
            ),
            noisy_beta=(
                float(true_beta)
                + float(beta_rng.laplace(0.0, beta_scale))
            ),
            potential_scale=potential_scale,
            beta_scale=beta_scale,
        )

    def intent_token(self, nonce: PrivacyQueryNonce) -> str:
        if nonce.platform_id != self.platform_id:
            raise ValueError("privacy nonce belongs to another platform")
        return self._random_provider.opaque_token(
            domain="sealed-intent-token",
            context=nonce.context,
        )


class IdentityBidMechanism:
    """Controlled non-DP ablation that preserves true bid components."""

    __slots__ = ("_random_provider", "platform_id")

    def __init__(
        self,
        *,
        platform_id: str,
        random_provider: PrivateRandomProvider,
    ) -> None:
        _require_id("platform_id", platform_id)
        self.platform_id = platform_id
        self._random_provider = random_provider

    @property
    def bid_privacy_mode(self) -> str:
        return "identity"

    def perturb(
        self,
        *,
        true_potential_component: float,
        true_beta: float,
        nonce: PrivacyQueryNonce,
    ) -> NoisyBidComponents:
        if nonce.platform_id != self.platform_id:
            raise ValueError("privacy nonce belongs to another platform")
        for name, value in (
            ("true_potential_component", true_potential_component),
            ("true_beta", true_beta),
        ):
            if not isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        return NoisyBidComponents(
            privacy_query_id=self._random_provider.opaque_token(
                domain="auction-identity-query-id",
                context=nonce.context,
            ),
            noisy_potential_component=float(true_potential_component),
            noisy_beta=float(true_beta),
            potential_scale=0.0,
            beta_scale=0.0,
        )

    def intent_token(self, nonce: PrivacyQueryNonce) -> str:
        if nonce.platform_id != self.platform_id:
            raise ValueError("privacy nonce belongs to another platform")
        return self._random_provider.opaque_token(
            domain="sealed-identity-intent-token",
            context=nonce.context,
        )


class PaperCrossBidder:
    """Policy-gated non-origin candidate intent builder for one platform."""

    __slots__ = (
        "_auction_config",
        "_bid_mechanism",
        "_enabled",
        "_frozen_lot_tokens",
        "_next_query_index",
        "_own_token_registry",
        "_participation_evidence",
        "_participation_evidence_frame",
        "_participation_policy",
        "_region_index",
        "_supported_region_ids",
        "platform_id",
    )

    def __init__(
        self,
        *,
        platform_id: str,
        supported_region_ids: frozenset[str],
        region_index: RegionIndex,
        auction_config: AuctionConfig,
        own_token_registry: PrivateParcelTokenRegistry,
        bid_mechanism: BidMechanism | None = None,
        laplace_mechanism: BidMechanism | None = None,
        participation_policy: CandidateParticipationPolicy | None = None,
        enabled: bool = True,
    ) -> None:
        _require_id("platform_id", platform_id)
        auction_config.validate()
        if (bid_mechanism is None) == (laplace_mechanism is None):
            raise ValueError(
                "provide exactly one bid_mechanism or laplace_mechanism"
            )
        resolved_mechanism = (
            bid_mechanism
            if bid_mechanism is not None
            else laplace_mechanism
        )
        assert resolved_mechanism is not None
        if resolved_mechanism.platform_id != platform_id:
            raise ValueError("bid mechanism belongs to another platform")
        if own_token_registry.platform_id != platform_id:
            raise ValueError("token registry belongs to another platform")
        if (
            participation_policy is not None
            and participation_policy.platform_id != platform_id
        ):
            raise ValueError(
                "participation policy belongs to another platform"
            )
        if not isinstance(supported_region_ids, frozenset):
            supported_region_ids = frozenset(supported_region_ids)
        if not supported_region_ids or any(
            not isinstance(region_id, str) or not region_id
            for region_id in supported_region_ids
        ):
            raise ValueError(
                "supported Region IDs must be a non-empty set"
            )
        for region_id in supported_region_ids:
            region_index.region(region_id)
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be bool")
        self.platform_id = platform_id
        self._supported_region_ids = supported_region_ids
        self._region_index = region_index
        self._auction_config = auction_config
        self._bid_mechanism = resolved_mechanism
        self._own_token_registry = own_token_registry
        self._participation_policy = participation_policy
        self._participation_evidence_frame: DecisionFrameRef | None = None
        self._participation_evidence: tuple[
            CandidateParticipationRecord, ...
        ] = ()
        self._enabled = enabled
        self._frozen_lot_tokens: set[str] = set()
        self._next_query_index = 0

    @property
    def bid_privacy_mode(self) -> str:
        return self._bid_mechanism.bid_privacy_mode

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def token_registry(self) -> PrivateParcelTokenRegistry:
        return self._own_token_registry

    @property
    def supported_region_ids(self) -> frozenset[str]:
        return self._supported_region_ids

    @property
    def generated_intent_count(self) -> int:
        return self._next_query_index

    def install_participation_policy(
        self,
        policy: CandidateParticipationPolicy,
    ) -> None:
        """Install one same-platform policy before the first decision frame."""
        if (
            self._next_query_index
            or self._participation_evidence_frame is not None
        ):
            raise RuntimeError(
                "cannot replace participation policy after bidding starts"
            )
        if policy.platform_id != self.platform_id:
            raise ValueError(
                "participation policy belongs to another platform"
            )
        self._participation_policy = policy

    def participation_evidence_for(
        self,
        frame: DecisionFrameRef,
    ) -> tuple[CandidateParticipationRecord, ...]:
        if self._participation_evidence_frame is None:
            raise ValueError(
                "no participation evidence has been recorded"
            )
        if frame != self._participation_evidence_frame:
            raise ValueError(
                "participation evidence belongs to another decision frame"
            )
        return self._participation_evidence

    def build_intents(
        self,
        public_snapshot: SanitizedPublicSnapshot,
        own_planning_state: PlatformPlanningSnapshot,
    ) -> tuple[CandidateIntentBundle, ...]:
        if own_planning_state.platform_id != self.platform_id:
            raise ValueError("planning state belongs to another platform")
        if own_planning_state.frame != public_snapshot.frame:
            raise ValueError("public and private snapshots use different frames")
        if not self._enabled:
            self._record_participation_evidence(
                frame=public_snapshot.frame,
                records=(),
            )
            return ()
        candidates = tuple(
            sorted(
                (
                    vehicle
                    for vehicle in own_planning_state.vehicles
                    if _is_cross_capable(vehicle)
                ),
                key=lambda vehicle: vehicle.vehicle_id,
            )
        )
        regional_counts: dict[str, int] = {}
        for vehicle in candidates:
            region_id = self._region_index.region_id_for_point(vehicle.current_location)
            if region_id is None:
                region_id = self._region_index.region_id_for_node_or_none(
                vehicle.current_road_node_id
            )
            if region_id is None:
                # Transit-only node outside the service grid cannot contribute
                # to a Region's available-EV count, but the EV is still a
                # private feasibility candidate elsewhere.
                continue
            regional_counts[region_id] = (
                regional_counts.get(region_id, 0) + 1
            )

        eligible_descriptors = tuple(
            descriptor
            for descriptor in sorted(
                public_snapshot.descriptors,
                key=lambda item: item.parcel_token,
            )
            if (
                candidates
                and not self._own_token_registry.owns(
                    descriptor.parcel_token
                )
                and descriptor.obfuscated_region_id
                in self._supported_region_ids
            )
        )
        observations = tuple(
            CandidateParticipationObservation(
                frame=public_snapshot.frame,
                platform_id=self.platform_id,
                public_descriptor=descriptor,
                total_available_vehicle_count=len(candidates),
                regional_available_vehicle_count=regional_counts.get(
                    descriptor.obfuscated_region_id,
                    0,
                ),
            )
            for descriptor in eligible_descriptors
        )
        decisions = self._participation_decisions(
            frame=public_snapshot.frame,
            observations=observations,
        )
        records = tuple(
            CandidateParticipationRecord(
                observation=observation,
                decision=decision,
            )
            for observation, decision in zip(
                observations,
                decisions,
                strict=True,
            )
        )

        bundles: list[CandidateIntentBundle] = []
        for record in records:
            if record.decision.action is CandidateAction.SKIP:
                continue
            observation = record.observation
            descriptor = observation.public_descriptor
            if descriptor.parcel_token in self._frozen_lot_tokens:
                raise RuntimeError(
                    "a candidate may submit only one frozen offer per lot"
                )
            potential_quality = potential_service_quality(
                available_evs_in_region=(
                    observation.regional_available_vehicle_count
                ),
                total_available_evs=(
                    observation.total_available_vehicle_count
                ),
            )
            true_potential_component = (
                self._auction_config.potential_quality_weight
                * potential_quality
            )
            true_beta = (
                self._auction_config.historical_quality_weight
            )
            weighted_quality = (
                true_potential_component
                + self._auction_config.historical_quality_weight
                * own_planning_state.historical_service_quality
            )
            nonce = PrivacyQueryNonce(
                episode_id=public_snapshot.frame.episode_id,
                decision_frame_id=(
                    public_snapshot.frame.decision_frame_id
                ),
                parcel_token=descriptor.parcel_token,
                platform_id=self.platform_id,
                query_index=self._next_query_index,
            )
            self._next_query_index += 1
            intent_token = self._bid_mechanism.intent_token(nonce)
            bundles.append(
                CandidateIntentBundle(
                    server_payload=SealedBidIntent(
                        intent_token=intent_token,
                        parcel_token=descriptor.parcel_token,
                        bidder_platform_id=self.platform_id,
                        privacy_query_id=(
                            f"quality-offer:{intent_token}"
                        ),
                        decision_frame_id=(
                            descriptor.decision_frame_id
                        ),
                        frozen_offer_amount=quality_discounted_bid(
                            fare_amount=descriptor.fare_amount,
                            basic_payment_amount=(
                                self._auction_config.basic_payment_amount
                            ),
                            sharing_rate=(
                                self._auction_config.sharing_rate
                            ),
                            weighted_quality=weighted_quality,
                        ),
                    ),
                    private_receipt=CandidatePrivateReceipt(
                        intent_token=intent_token,
                        bidder_platform_id=self.platform_id,
                        true_potential_component=(
                            true_potential_component
                        ),
                        true_beta=true_beta,
                        private_candidate_vehicle_ids=tuple(
                            vehicle.vehicle_id
                            for vehicle in candidates
                        ),
                    ),
                )
            )
            self._frozen_lot_tokens.add(descriptor.parcel_token)
        self._record_participation_evidence(
            frame=public_snapshot.frame,
            records=records,
        )
        return tuple(bundles)

    def _participation_decisions(
        self,
        *,
        frame: DecisionFrameRef,
        observations: tuple[
            CandidateParticipationObservation, ...
        ],
    ) -> tuple[CandidateParticipationDecision, ...]:
        if self._participation_policy is None:
            supplied = tuple(
                CandidateParticipationDecision(
                    frame=frame,
                    platform_id=self.platform_id,
                    parcel_token=(
                        observation.public_descriptor.parcel_token
                    ),
                    action=CandidateAction.BID,
                )
                for observation in observations
            )
        else:
            supplied = tuple(
                self._participation_policy.decide_batch(observations)
            )

        decisions_by_token: dict[
            str, CandidateParticipationDecision
        ] = {}
        for decision in supplied:
            if type(decision) is not CandidateParticipationDecision:
                raise TypeError(
                    "participation policy returned an invalid decision"
                )
            if decision.platform_id != self.platform_id:
                raise ValueError(
                    "participation decision belongs to another platform"
                )
            if decision.frame != frame:
                raise ValueError(
                    "participation decision belongs to another frame"
                )
            if decision.parcel_token in decisions_by_token:
                raise ValueError(
                    "duplicate participation decision for parcel token"
                )
            decisions_by_token[decision.parcel_token] = decision

        expected_tokens = tuple(
            observation.public_descriptor.parcel_token
            for observation in observations
        )
        if frozenset(decisions_by_token) != frozenset(expected_tokens):
            raise ValueError(
                "participation decisions must cover exactly the "
                "eligible observation batch"
            )
        return tuple(
            decisions_by_token[parcel_token]
            for parcel_token in expected_tokens
        )

    def _record_participation_evidence(
        self,
        *,
        frame: DecisionFrameRef,
        records: tuple[CandidateParticipationRecord, ...],
    ) -> None:
        self._participation_evidence_frame = frame
        self._participation_evidence = records


def _encode_rng_context(
    *,
    domain: str,
    context: Sequence[str],
) -> bytes:
    _require_id("RNG domain", domain)
    values = (_RNG_CONTEXT_VERSION, domain, *tuple(context))
    if any(
        not isinstance(value, str) or not value
        for value in values
    ):
        raise ValueError("RNG context values must be non-empty strings")
    encoded_parts: list[bytes] = []
    for value in values:
        encoded = value.encode("utf-8")
        encoded_parts.append(
            len(encoded).to_bytes(4, "big") + encoded
        )
    return b"".join(encoded_parts)


def _encode_pairwise_mask_context(
    *,
    left_platform_id: str,
    right_platform_id: str,
    round_id: int,
    base_model_version: int,
    round_nonce: str,
    quantization_scale: int,
    tensor_name: str,
    shape: tuple[int, ...],
    dtype: str,
) -> bytes:
    values = (
        _PAIRWISE_MASK_CONTEXT_VERSION,
        "pairwise-prg",
        left_platform_id,
        right_platform_id,
        str(round_id),
        str(base_model_version),
        round_nonce,
        str(quantization_scale),
        tensor_name,
        ",".join(str(size) for size in shape),
        dtype,
    )
    encoded_parts: list[bytes] = []
    for value in values:
        encoded = value.encode("utf-8")
        encoded_parts.append(
            len(encoded).to_bytes(4, "big") + encoded
        )
    return b"".join(encoded_parts)


def _require_pairwise_ring_dtype(dtype: str) -> None:
    if dtype != "torch.int64":
        raise ValueError(
            "pairwise mask dtype must be torch.int64 finite-ring encoding"
        )


def _great_circle_distance_km(
    left: GeoPoint,
    right: GeoPoint,
) -> float:
    latitude_delta = radians(
        right.latitude_deg - left.latitude_deg
    )
    longitude_delta = radians(
        right.longitude_deg - left.longitude_deg
    )
    left_latitude = radians(left.latitude_deg)
    right_latitude = radians(right.latitude_deg)
    haversine = (
        sin(latitude_delta / 2.0) ** 2
        + cos(left_latitude)
        * cos(right_latitude)
        * sin(longitude_delta / 2.0) ** 2
    )
    return (
        2.0
        * _EARTH_RADIUS_KM
        * asin(sqrt(min(1.0, max(0.0, haversine))))
    )


def _is_cross_capable(vehicle: VehicleSnapshot) -> bool:
    return vehicle.load_count < vehicle.max_capacity


def _require_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
