import unittest

from flta.matching import advance_vehicle, assign_parcels
from flta.models import ElectricVehicle, Parcel, Platform


class LinearRouter:
    points = {"station": (104.0, 30.0), "drop": (104.01, 30.0), "pickup": (104.02, 30.0)}

    def shortest_path(self, start, end):
        return (0.0, (start,)) if start == end else (1.0, (start, end))

    def shortest_distance(self, start, end):
        return self.shortest_path(start, end)[0]

    def lower_bound_distance(self, start, end):
        return self.shortest_distance(start, end)

    def point_on_path(self, path, progress):
        return self.points[path[-1]]


class DynamicCapacityTest(unittest.TestCase):
    def test_dropoff_releases_and_pickup_consumes_capacity(self):
        router = LinearRouter()
        dropoff = Parcel("d", "dropoff", router.points["drop"], "drop", 0, 1000, 0.0, "P1")
        pickup = Parcel("p", "pickup", router.points["pickup"], "pickup", 0, 1000, 10.0, "P1")
        vehicle = ElectricVehicle("v", router.points["station"], "station", 20, 15, 50.0, [dropoff], 0)
        platform = Platform("P1", [vehicle], "station", router.points["station"])
        completed = advance_vehicle(vehicle, 50, router, 0.02)
        self.assertEqual([dropoff], completed)
        self.assertEqual(14, vehicle.load)
        assignments, residuals = assign_parcels(platform, [pickup], 50, router, 0.02, 0.1)
        self.assertEqual([], residuals)
        self.assertEqual(1, len(assignments))
        advance_vehicle(vehicle, 100, router, 0.02)
        self.assertEqual(15, vehicle.load)
        self.assertEqual([], vehicle.schedule)

    def test_full_pickup_load_returns_to_home_station_and_reloads_dropoffs(self):
        router = LinearRouter()
        pickup = Parcel("p", "pickup", router.points["pickup"], "pickup", 0, 1000, 10.0, "P1")
        dropoff = Parcel("d", "dropoff", router.points["drop"], "drop", 0, 1000, 0.0, "P1")
        vehicle = ElectricVehicle(
            "v", router.points["station"], "station", 2, 1, 50.0, [pickup], 0,
            home_station_node="station", home_station_location=router.points["station"],
            reload_dropoff_load=1, reload_dropoff_templates=[dropoff],
        )
        advance_vehicle(vehicle, 1, router, 1.0)
        self.assertEqual(2, vehicle.load)
        self.assertEqual("return", vehicle.schedule[0].kind)
        advance_vehicle(vehicle, 2, router, 1.0)
        self.assertEqual("station", vehicle.current_node)
        self.assertEqual(1, vehicle.load)
        self.assertEqual(1, vehicle.reload_cycle)
        self.assertTrue(any(task.parcel_id.startswith("d-reload-1") for task in vehicle.schedule))


if __name__ == "__main__":
    unittest.main()
