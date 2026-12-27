"""Simulate many flights at once through the atmosphere of AthmosphereModel.

A flight glides at full bar from thermal to thermal. In a thermal the pilot decides every `thermal_time_step_s` to keep climbing or to
leave, so a thermal can be left at any height. A flight ends on the ground: there is no time limit.
"""

from dataclasses import dataclass

import numpy as np

from paraai.model.atmosphere_model import AthmosphereModel
from paraai.model.model import AircraftModel

THERMAL_COUNT_MAX = 400


@dataclass
class FlightDays:
    """Everything about a batch of flights that luck decides. Give two policies the same days to compare them fairly."""

    day_of_year: np.ndarray
    take_off_hour: np.ndarray
    take_off_fraction: np.ndarray  # take off altitude as fraction of the usable altitude
    day_strength_m_s: np.ndarray
    usable_altitude_m: np.ndarray
    thermal_distance_m: np.ndarray  # [flight, thermal]
    thermal_multiplier: np.ndarray  # [flight, thermal]
    thermal_luck: np.ndarray  # [flight, thermal] a thermal works while this is below the thermal probability

    @property
    def flight_count(self) -> int:
        return len(self.day_of_year)


def sample_flight_days(
    atmosphere: AthmosphereModel,
    rng: np.random.Generator,
    flight_count: int,
    day_of_year: float | None = None,
) -> FlightDays:
    if day_of_year is None:
        days = atmosphere.sample_day_of_year(rng, flight_count)
    else:
        days = np.full(flight_count, float(day_of_year))
    day_strength_m_s = atmosphere.sample_day_strength_m_s(rng, days)
    shape = (flight_count, THERMAL_COUNT_MAX)
    return FlightDays(
        day_of_year=days,
        take_off_hour=rng.uniform(10.0, 12.0, flight_count),
        take_off_fraction=rng.uniform(0.5, 1.0, flight_count),
        day_strength_m_s=day_strength_m_s,
        usable_altitude_m=atmosphere.usable_altitude_m(day_strength_m_s),
        thermal_distance_m=np.cumsum(atmosphere.sample_distance_between_thermals_m(rng, shape), axis=1),
        thermal_multiplier=atmosphere.sample_thermal_multiplier(rng, shape),
        thermal_luck=rng.random(shape),
    )


class Simulator3:
    """State of a batch of flights. Every flight that is not landed is in a working thermal, waiting for a decision."""

    def __init__(
        self,
        atmosphere: AthmosphereModel,
        aircraft_model: AircraftModel,
        days: FlightDays,
        thermal_time_step_s: float = 30.0,
    ):
        self.atmosphere = atmosphere
        self.aircraft_model = aircraft_model
        self.days = days
        self.thermal_time_step_s = thermal_time_step_s

        n = days.flight_count
        self.altitude_m = days.take_off_fraction * days.usable_altitude_m
        self.distance_m = np.zeros(n)
        self.hour = days.take_off_hour.copy()
        self.climb_m_s = np.zeros(n)
        self.is_landed = np.zeros(n, dtype=bool)
        self.climbing_time_s = np.zeros(n)
        self.thermal_index = np.full(n, -1)
        # climb rate on arrival at every working thermal so far, which is what the pilot remembers of the day
        self.arrival_climbs_m_s = np.full((n, THERMAL_COUNT_MAX), np.nan)
        self.arrival_count = np.zeros(n, dtype=int)
        self._glide_to_working_thermal(np.arange(n))

    def _climb_now_m_s(self, flights: np.ndarray) -> np.ndarray:
        days = self.days
        fraction = self.altitude_m[flights] / days.usable_altitude_m[flights]
        return (
            days.day_strength_m_s[flights]
            * days.thermal_multiplier[flights, self.thermal_index[flights]]
            * self.atmosphere.hour_multiplier(days.day_of_year[flights], self.hour[flights])
            * self.atmosphere.altitude_multiplier(fraction)
        )

    def _is_working(self, flights: np.ndarray) -> np.ndarray:
        probability = self.atmosphere.thermal_probability(self.days.day_of_year[flights], self.hour[flights])
        return self.days.thermal_luck[flights, self.thermal_index[flights]] < probability

    def _glide_to_working_thermal(self, flights: np.ndarray) -> None:
        speed_m_s = self.aircraft_model.velocity_max_m_s
        sink_m_s = -self.aircraft_model.sink_max_m_s
        while len(flights) > 0:
            self.thermal_index[flights] += 1
            if self.thermal_index[flights].max() >= THERMAL_COUNT_MAX:
                raise RuntimeError("A flight ran out of thermals, raise THERMAL_COUNT_MAX")
            glide_s = (self.days.thermal_distance_m[flights, self.thermal_index[flights]] - self.distance_m[flights]) / speed_m_s
            time_to_ground_s = self.altitude_m[flights] / sink_m_s
            is_landing = time_to_ground_s <= glide_s
            glide_s = np.minimum(glide_s, time_to_ground_s)
            self.distance_m[flights] += glide_s * speed_m_s
            self.altitude_m[flights] -= glide_s * sink_m_s
            self.hour[flights] += glide_s / 3600
            self.climb_m_s[flights[is_landing]] = 0.0
            self.altitude_m[flights[is_landing]] = 0.0
            self.is_landed[flights[is_landing]] = True

            flights = flights[~is_landing]
            is_working = self._is_working(flights)
            arrived = flights[is_working]
            self.climb_m_s[arrived] = self._climb_now_m_s(arrived)
            self.arrival_climbs_m_s[arrived, self.arrival_count[arrived]] = self.climb_m_s[arrived]
            self.arrival_count[arrived] += 1
            flights = flights[~is_working]

    def step(self, use_thermal: np.ndarray) -> None:
        """Climb for one time step or leave for the next thermal. A thermal that reached the ceiling or died is always left."""
        climbing = np.flatnonzero(use_thermal & ~self.is_landed)
        leaving = np.flatnonzero(~use_thermal & ~self.is_landed)

        gain_m = self.climb_m_s[climbing] * self.thermal_time_step_s
        self.altitude_m[climbing] = np.minimum(self.altitude_m[climbing] + gain_m, self.days.usable_altitude_m[climbing])
        self.hour[climbing] += self.thermal_time_step_s / 3600
        self.climbing_time_s[climbing] += self.thermal_time_step_s
        is_done = (self.altitude_m[climbing] >= self.days.usable_altitude_m[climbing]) | ~self._is_working(climbing)
        self.climb_m_s[climbing] = self._climb_now_m_s(climbing)

        self._glide_to_working_thermal(np.concatenate([leaving, climbing[is_done]]))


def simulate_batch(
    policy,
    atmosphere: AthmosphereModel,
    aircraft_model: AircraftModel,
    days: FlightDays,
) -> Simulator3:
    """Fly all days with a policy until everybody has landed."""
    simulator = Simulator3(atmosphere, aircraft_model, days)
    while not simulator.is_landed.all():
        simulator.step(policy.use_thermal(simulator))
    return simulator
