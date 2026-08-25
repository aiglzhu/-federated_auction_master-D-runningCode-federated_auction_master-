"""Exact, side-effect-free route projection and pickup insertion planning."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite

from env.Domain import (
    PickupPlanningRequest,
    PlatformPlanningSnapshot,
    RouteInsertionOption,
    RouteStop,
    StopType,
    VehicleSnapshot,
    VehicleStatus,
)
from env.utils.GraphUtils import RoadNetwork

_NUMERIC_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True, kw_only=True)
class RouteProjection:
    route_stops: tuple[RouteStop, ...]
    arrival_times_s: tuple[float, ...]
    load_counts: tuple[int, ...]
    total_distance_km: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "route_stops", tuple(self.route_stops))
        object.__setattr__(
            self,
            "arrival_times_s",
            tuple(self.arrival_times_s),
        )
        object.__setattr__(self, "load_counts", tuple(self.load_counts))
        route_length = len(self.route_stops)
        if (
            len(self.arrival_times_s) != route_length
            or len(self.load_counts) != route_length
        ):
            raise ValueError("projection evidence lengths do not match route")
        if not isfinite(self.total_distance_km) or self.total_distance_km < 0:
            raise ValueError("total_distance_km must be finite and non-negative")
        previous_arrival_s = -1.0
        for arrival_s in self.arrival_times_s:
            if (
                not isfinite(arrival_s)
                or arrival_s < 0
                or arrival_s < previous_arrival_s
            ):
                raise ValueError("arrival times must be finite and monotonic")
            previous_arrival_s = float(arrival_s)
        if any(
            not isinstance(load_count, int)
            or isinstance(load_count, bool)
            or load_count < 0
            for load_count in self.load_counts
        ):
            raise ValueError("load counts must be non-negative integers")


class RouteProjector:
    """Project exact directed distance, arrival time, and load evidence."""

    __slots__ = ("_road_network",)

    def __init__(self, road_network: RoadNetwork) -> None:
        self._road_network = road_network

    def current_to_node_distance_km(
        self,
        *,
        vehicle: VehicleSnapshot,
        target_node_id: str,
    ) -> float | None:
        distance_km, _ = self._current_to_node_facts(
            vehicle=vehicle,
            target_node_id=target_node_id,
            current_time_s=0,
        )
        return distance_km

    def _current_to_node_facts(
        self,
        *,
        vehicle: VehicleSnapshot,
        target_node_id: str,
        current_time_s: int,
    ) -> tuple[float | None, float | None]:
        if vehicle.active_leg_target_stop_id is None:
            distance_km = self._distance_km(
                vehicle.current_road_node_id,
                target_node_id,
            )
            if distance_km is None:
                return None, None
            return (
                distance_km,
                float(current_time_s) + distance_km / vehicle.speed_km_per_s,
            )
        locked_stop = vehicle.route_stops[0]
        suffix_distance_km = self._distance_km(
            locked_stop.road_node_id,
            target_node_id,
        )
        if suffix_distance_km is None:
            return None, None
        earliest_arrival_s = float(current_time_s)
        earliest_arrival_s += (
            vehicle.active_leg_remaining_distance_km
            / vehicle.speed_km_per_s
        )
        earliest_arrival_s += suffix_distance_km / vehicle.speed_km_per_s
        return (
            vehicle.active_leg_remaining_distance_km + suffix_distance_km,
            earliest_arrival_s,
        )

    def project(
        self,
        *,
        vehicle: VehicleSnapshot,
        route_stops: tuple[RouteStop, ...],
        current_time_s: int,
    ) -> RouteProjection | None:
        profiler = self._road_network.profiler
        if profiler is not None and profiler.enabled:
            profiler.count("route_projection_calls")
        if (
            not isinstance(current_time_s, int)
            or isinstance(current_time_s, bool)
            or current_time_s < 0
        ):
            raise ValueError("current_time_s must be a non-negative integer")
        route_stops = tuple(route_stops)
        if not route_stops:
            return RouteProjection(
                route_stops=(),
                arrival_times_s=(),
                load_counts=(),
                total_distance_km=0.0,
            )
        if (
            vehicle.active_leg_target_stop_id is not None
            and route_stops[0].stop_id
            != vehicle.active_leg_target_stop_id
        ):
            return None

        cursor_time_s = float(current_time_s)
        cursor_load = vehicle.load_count
        total_distance_km = 0.0
        arrivals: list[float] = []
        loads: list[int] = []
        previous_node_id = vehicle.current_road_node_id
        for stop_index, stop in enumerate(route_stops):
            if (
                stop_index == 0
                and vehicle.active_leg_target_stop_id is not None
            ):
                segment_distance_km = (
                    vehicle.active_leg_remaining_distance_km
                )
            else:
                segment_distance_km = self._distance_km(
                    previous_node_id,
                    stop.road_node_id,
                )
                if segment_distance_km is None:
                    return None
            total_distance_km += segment_distance_km
            cursor_time_s += segment_distance_km / vehicle.speed_km_per_s
            cursor_load += stop.load_delta
            if cursor_load < 0:
                return None
            arrivals.append(cursor_time_s)
            loads.append(cursor_load)
            previous_node_id = stop.road_node_id
        return RouteProjection(
            route_stops=route_stops,
            arrival_times_s=tuple(arrivals),
            load_counts=tuple(loads),
            total_distance_km=total_distance_km,
        )

    def _distance_km(
        self,
        source_node_id: str,
        target_node_id: str,
    ) -> float | None:
        distance_m = self._road_network.shortest_distance_m(
            source_node_id,
            target_node_id,
        )
        return None if not isfinite(distance_m) else distance_m / 1_000.0


class FeasibilityChecker:
    """Validate one exact insertion option with explicit evidence ownership."""

    __slots__ = ("_profiler", "_projector")

    def __init__(self, road_network: RoadNetwork) -> None:
        self._profiler = road_network.profiler
        self._projector = RouteProjector(road_network)

    def is_feasible(
        self,
        *,
        vehicle: VehicleSnapshot,
        parcel: PickupPlanningRequest,
        option: RouteInsertionOption,
        service_distance_km: float,
        current_time_s: int,
        proposed_projection: RouteProjection | None = None,
        base_projection: RouteProjection | None = None,
    ) -> bool:
        """Recompute all route evidence before accepting external input."""

        return self._is_feasible(
            vehicle=vehicle,
            parcel=parcel,
            option=option,
            service_distance_km=service_distance_km,
            current_time_s=current_time_s,
            proposed_projection=proposed_projection,
            base_projection=base_projection,
            recompute_service_distance=True,
            recompute_route_projections=True,
        )

    def _is_feasible_with_planner_evidence(
        self,
        *,
        vehicle: VehicleSnapshot,
        parcel: PickupPlanningRequest,
        option: RouteInsertionOption,
        service_distance_km: float,
        current_time_s: int,
        proposed_projection: RouteProjection,
        base_projection: RouteProjection | None,
    ) -> bool:
        """Validate exact facts just computed by this module's planner."""

        return self._is_feasible(
            vehicle=vehicle,
            parcel=parcel,
            option=option,
            service_distance_km=service_distance_km,
            current_time_s=current_time_s,
            proposed_projection=proposed_projection,
            base_projection=base_projection,
            recompute_service_distance=False,
            recompute_route_projections=False,
        )

    def _is_feasible(
        self,
        *,
        vehicle: VehicleSnapshot,
        parcel: PickupPlanningRequest,
        option: RouteInsertionOption,
        service_distance_km: float,
        current_time_s: int,
        proposed_projection: RouteProjection | None = None,
        base_projection: RouteProjection | None = None,
        recompute_service_distance: bool,
        recompute_route_projections: bool,
    ) -> bool:
        profiler = self._profiler
        if profiler is not None and profiler.enabled:
            profiler.count("feasibility_checker_calls")
        if (
            not isinstance(current_time_s, int)
            or isinstance(current_time_s, bool)
            or current_time_s < 0
            or option.vehicle_id != vehicle.vehicle_id
            or option.parcel_id != parcel.parcel_id
            or option.base_route_version != vehicle.route_version
            or parcel.arrival_time_s > current_time_s
        ):
            return False
        if not isfinite(service_distance_km) or service_distance_km < 0:
            return False
        recomputed_service_distance_km = service_distance_km
        if recompute_service_distance:
            recomputed_service_distance_km = (
                self._projector.current_to_node_distance_km(
                    vehicle=vehicle,
                    target_node_id=parcel.road_node_id,
                )
            )
        if (
            recomputed_service_distance_km is None
            or recomputed_service_distance_km
            > vehicle.service_radius_km + _NUMERIC_TOLERANCE
            or not isclose(
                service_distance_km,
                recomputed_service_distance_km,
                rel_tol=0.0,
                abs_tol=_NUMERIC_TOLERANCE,
            )
        ):
            return False
        if recompute_route_projections:
            projection = self._projector.project(
                vehicle=vehicle,
                route_stops=option.proposed_route_stops,
                current_time_s=current_time_s,
            )
            base_projection = self._projector.project(
                vehicle=vehicle,
                route_stops=vehicle.route_stops,
                current_time_s=current_time_s,
            )
        else:
            projection = proposed_projection
            if (
                projection is None
                or base_projection is None
                or projection.route_stops != option.proposed_route_stops
                or base_projection.route_stops != vehicle.route_stops
            ):
                return False
        if projection is None or base_projection is None:
            return False
        expected_extra_distance_km = max(
            0.0,
            projection.total_distance_km
            - base_projection.total_distance_km,
        )
        if (
            projection.load_counts != option.projected_load_counts
            or len(projection.arrival_times_s)
            != len(option.projected_arrival_times_s)
            or any(
                not isclose(
                    actual,
                    claimed,
                    rel_tol=0.0,
                    abs_tol=_NUMERIC_TOLERANCE,
                )
                for actual, claimed in zip(
                    projection.arrival_times_s,
                    option.projected_arrival_times_s,
                    strict=True,
                )
            )
            or not isclose(
                option.extra_distance_km,
                expected_extra_distance_km,
                rel_tol=0.0,
                abs_tol=_NUMERIC_TOLERANCE,
            )
        ):
            return False
        inserted_stop = option.proposed_route_stops[option.insertion_index]
        if (
            inserted_stop.stop_type is not StopType.PICKUP
            or inserted_stop.parcel_id != parcel.parcel_id
            or inserted_stop.road_node_id != parcel.road_node_id
            or inserted_stop.deadline_s != parcel.deadline_s
            or inserted_stop.load_delta != parcel.capacity_units
        ):
            return False
        route_without_insertion = (
            option.proposed_route_stops[:option.insertion_index]
            + option.proposed_route_stops[option.insertion_index + 1:]
        )
        if route_without_insertion != vehicle.route_stops:
            return False
        if (
            vehicle.active_leg_target_stop_id is not None
            and (
                option.insertion_index == 0
                or option.proposed_route_stops[0].stop_id
                != vehicle.active_leg_target_stop_id
            )
        ):
            return False
        if any(
            stop.stop_type is StopType.STATION_RETURN
            for stop in option.proposed_route_stops[
                :option.insertion_index
            ]
        ):
            return False

        previous_load = vehicle.load_count
        for stop, arrival_s, load_count in zip(
            option.proposed_route_stops,
            projection.arrival_times_s,
            projection.load_counts,
            strict=True,
        ):
            if load_count != previous_load + stop.load_delta:
                return False
            if load_count < 0 or load_count > vehicle.max_capacity:
                return False
            if (
                stop.stop_type is StopType.PICKUP
                and (
                    stop.deadline_s is None
                    or arrival_s
                    > stop.deadline_s + _NUMERIC_TOLERANCE
                )
            ):
                return False
            previous_load = load_count
        return True

    @staticmethod
    def is_current_evidence(
        *,
        vehicle: VehicleSnapshot,
        parcel: PickupPlanningRequest,
        option: RouteInsertionOption,
        current_time_s: int,
    ) -> bool:
        """Check whether immutable planner evidence still names this state.

        The expensive geometric validation happens when the option is built.
        A commit in the same frame only needs to reject evidence whose route
        version, decision time, or canonical route facts have changed.
        """

        if (
            option.planning_time_s != current_time_s
            or option.vehicle_id != vehicle.vehicle_id
            or option.parcel_id != parcel.parcel_id
            or option.base_route_version != vehicle.route_version
            or parcel.arrival_time_s > current_time_s
        ):
            return False
        if (
            option.proposed_route_stops[:option.insertion_index]
            + option.proposed_route_stops[option.insertion_index + 1:]
            != vehicle.route_stops
        ):
            return False
        if (
            vehicle.active_leg_target_stop_id is not None
            and (
                option.insertion_index == 0
                or option.proposed_route_stops[0].stop_id
                != vehicle.active_leg_target_stop_id
            )
        ):
            return False
        previous_load = vehicle.load_count
        for stop, load_count in zip(
            option.proposed_route_stops,
            option.projected_load_counts,
            strict=True,
        ):
            if (
                load_count != previous_load + stop.load_delta
                or load_count > vehicle.max_capacity
            ):
                return False
            previous_load = load_count
        return True


class InsertionPlanner:
    """Enumerate exact feasible insertions with an optional safe result cap.

    Every insertion position is still projected and checked.  When a cap is
    configured, only the exact best options are retained, so the limit bounds
    downstream candidate volume without bypassing feasibility.
    """

    __slots__ = (
        "_base_projection_by_key",
        "_base_projection_time_s",
        "_checker",
        "_insertion_candidate_limit",
        "_projector",
        "_reuse_checker_evidence",
    )

    def __init__(
        self,
        road_network: RoadNetwork,
        *,
        insertion_candidate_limit: int | None = None,
        _reuse_checker_evidence: bool = True,
    ) -> None:
        if (
            insertion_candidate_limit is not None
            and (
                not isinstance(insertion_candidate_limit, int)
                or isinstance(insertion_candidate_limit, bool)
                or insertion_candidate_limit <= 0
            )
        ):
            raise ValueError(
                "insertion candidate limit must be a positive integer"
            )
        if type(_reuse_checker_evidence) is not bool:
            raise ValueError("_reuse_checker_evidence must be a bool")
        self._projector = RouteProjector(road_network)
        self._checker = FeasibilityChecker(road_network)
        self._insertion_candidate_limit = insertion_candidate_limit
        # Internal benchmark seam: choose between public full recomputation
        # and same-frame planner evidence; callers cannot inject evidence.
        self._reuse_checker_evidence = _reuse_checker_evidence
        self._base_projection_by_key: dict[
            str,
            tuple[VehicleSnapshot, RouteProjection | None],
        ] = {}
        self._base_projection_time_s: int | None = None

    def enumerate_feasible(
        self,
        *,
        parcel: PickupPlanningRequest,
        vehicle: VehicleSnapshot,
        current_time_s: int,
    ) -> tuple[RouteInsertionOption, ...]:
        if (
            not isinstance(current_time_s, int)
            or isinstance(current_time_s, bool)
            or current_time_s < 0
        ):
            raise ValueError("current_time_s must be a non-negative integer")
        if self._base_projection_time_s != current_time_s:
            self._base_projection_by_key.clear()
            self._base_projection_time_s = current_time_s
        if (
            vehicle.status is VehicleStatus.RETURNING
            or parcel.arrival_time_s > current_time_s
            or any(
                stop.parcel_id == parcel.parcel_id
                for stop in vehicle.route_stops
            )
        ):
            return ()
        base_projection = self._base_projection(
            vehicle=vehicle,
            current_time_s=current_time_s,
        )
        if base_projection is None:
            raise ValueError("canonical vehicle route is unreachable")
        service_distance_km, earliest_pickup_time_s = (
            self._projector._current_to_node_facts(
                vehicle=vehicle,
                target_node_id=parcel.road_node_id,
                current_time_s=current_time_s,
            )
        )
        if (
            parcel.capacity_units > vehicle.max_capacity
            or service_distance_km is None
            or earliest_pickup_time_s is None
            or service_distance_km
            > vehicle.service_radius_km + _NUMERIC_TOLERANCE
        ):
            return ()
        if (
            earliest_pickup_time_s
            > parcel.deadline_s + _NUMERIC_TOLERANCE
        ):
            return ()

        first_insertion_index = (
            1 if vehicle.active_leg_target_stop_id is not None else 0
        )
        final_insertion_index = len(vehicle.route_stops)
        if (
            vehicle.route_stops
            and vehicle.route_stops[-1].stop_type
            is StopType.STATION_RETURN
        ):
            final_insertion_index -= 1
        if first_insertion_index > final_insertion_index:
            return ()

        pickup_stop = RouteStop(
            stop_id=f"pickup:{parcel.parcel_id}",
            stop_type=StopType.PICKUP,
            road_node_id=parcel.road_node_id,
            parcel_id=parcel.parcel_id,
            station_id=None,
            deadline_s=parcel.deadline_s,
            load_delta=parcel.capacity_units,
        )
        feasible: list[RouteInsertionOption] = []
        checker = (
            self._checker._is_feasible_with_planner_evidence
            if self._reuse_checker_evidence
            else self._checker.is_feasible
        )
        for insertion_index in range(
            first_insertion_index,
            final_insertion_index + 1,
        ):
            proposed_route = (
                vehicle.route_stops[:insertion_index]
                + (pickup_stop,)
                + vehicle.route_stops[insertion_index:]
            )
            projection = self._projector.project(
                vehicle=vehicle,
                route_stops=proposed_route,
                current_time_s=current_time_s,
            )
            if projection is None:
                continue
            extra_distance_km = (
                projection.total_distance_km
                - base_projection.total_distance_km
            )
            if extra_distance_km < -_NUMERIC_TOLERANCE:
                raise ValueError("insertion produced negative extra distance")
            option = RouteInsertionOption(
                parcel_id=parcel.parcel_id,
                vehicle_id=vehicle.vehicle_id,
                insertion_index=insertion_index,
                extra_distance_km=max(0.0, extra_distance_km),
                projected_pickup_time_s=projection.arrival_times_s[
                    insertion_index
                ],
                base_route_version=vehicle.route_version,
                proposed_route_stops=projection.route_stops,
                projected_arrival_times_s=projection.arrival_times_s,
                projected_load_counts=projection.load_counts,
                planning_time_s=current_time_s,
            )
            if checker(
                vehicle=vehicle,
                parcel=parcel,
                option=option,
                service_distance_km=service_distance_km,
                current_time_s=current_time_s,
                proposed_projection=projection,
                base_projection=base_projection,
            ):
                feasible.append(option)
        if self._insertion_candidate_limit is None:
            return tuple(feasible)
        return tuple(
            sorted(feasible, key=_insertion_priority)[
                : self._insertion_candidate_limit
            ]
        )

    def _base_projection(
        self,
        *,
        vehicle: VehicleSnapshot,
        current_time_s: int,
    ) -> RouteProjection | None:
        key = vehicle.vehicle_id
        cached = self._base_projection_by_key.get(key)
        if cached is not None and cached[0] == vehicle:
            return cached[1]
        projection = self._projector.project(
            vehicle=vehicle,
            route_stops=vehicle.route_stops,
            current_time_s=current_time_s,
        )
        self._base_projection_by_key[key] = (vehicle, projection)
        return projection


class RoutePlanningServiceImpl:
    """Platform boundary that aggregates exact options across own EVs."""

    __slots__ = (
        "_insertion_candidate_limit",
        "_planner",
        "platform_id",
    )

    def __init__(
        self,
        platform_id: str,
        road_network: RoadNetwork,
        *,
        insertion_candidate_limit: int | None = None,
    ) -> None:
        if not platform_id:
            raise ValueError("platform_id must be non-empty")
        self.platform_id = platform_id
        self._insertion_candidate_limit = insertion_candidate_limit
        self._planner = InsertionPlanner(
            road_network,
            insertion_candidate_limit=insertion_candidate_limit,
        )

    def feasible_insertions(
        self,
        parcel: PickupPlanningRequest,
        own_planning_state: PlatformPlanningSnapshot,
    ) -> tuple[RouteInsertionOption, ...]:
        if own_planning_state.platform_id != self.platform_id:
            raise ValueError("planning state belongs to another platform")
        options = [
            option
            for vehicle in sorted(
                own_planning_state.vehicles,
                key=lambda item: item.vehicle_id,
            )
            for option in self._planner.enumerate_feasible(
                parcel=parcel,
                vehicle=vehicle,
                current_time_s=own_planning_state.frame.current_time_s,
            )
        ]
        ordered = tuple(sorted(options, key=_insertion_priority))
        if self._insertion_candidate_limit is None:
            return tuple(
                sorted(
                    options,
                    key=lambda item: (
                        item.vehicle_id,
                        item.insertion_index,
                    ),
                )
            )
        return ordered[: self._insertion_candidate_limit]


def _insertion_priority(
    option: RouteInsertionOption,
) -> tuple[float, float, str, int]:
    return (
        option.extra_distance_km,
        option.projected_pickup_time_s,
        option.vehicle_id,
        option.insertion_index,
    )
