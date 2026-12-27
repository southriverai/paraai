"""Flight strategies for Simulator3. `use_thermal` decides for all flights at once.

A strategy may look at: altitude and ceiling (from the forecast), the current climb, the clock, the date and the climb rates it met on
arrival at earlier thermals. It may not look at the strength of the day or at anything ahead.
"""

from abc import ABC, abstractmethod

import numpy as np

from paraai.simulator_3 import Simulator3


class FlightPolicyBatchBase(ABC):
    def __init__(self, policy_name: str):
        self.policy_name = policy_name

    @abstractmethod
    def use_thermal(self, simulator: Simulator3) -> np.ndarray:
        """Return for each flight whether to keep climbing."""


class FlightPolicyBatchNeverThermal(FlightPolicyBatchBase):
    def __init__(self):
        super().__init__("NeverThermal")

    def use_thermal(self, simulator: Simulator3) -> np.ndarray:
        return np.zeros(len(simulator.altitude_m), dtype=bool)


class FlightPolicyBatchAlwaysThermal(FlightPolicyBatchBase):
    def __init__(self):
        super().__init__("AlwaysThermal")

    def use_thermal(self, simulator: Simulator3) -> np.ndarray:
        return simulator.climb_m_s > 0


def row_quantiles(climbs_m_s: np.ndarray, count: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Quantiles [row, quantile] of the first `count` values of each row. Linear interpolation, like np.quantile. 0 for an empty row."""
    width = max(int(count.max()), 1)
    climbs_sorted = np.sort(climbs_m_s[:, :width], axis=1)  # NaN sorts last
    position = np.clip(count - 1, 0, None)[:, None] * quantiles[None, :]
    lower = np.floor(position).astype(int)
    upper = np.ceil(position).astype(int)
    low = np.take_along_axis(climbs_sorted, lower, axis=1)
    high = np.take_along_axis(climbs_sorted, upper, axis=1)
    return np.nan_to_num(low + (high - low) * (position - lower))


class ArrivalQuantiles:
    """Quantiles of the climb rates met so far, the current thermal included. Recomputed only for flights that met a new thermal."""

    def __init__(self, quantiles: list[float]):
        self.quantiles = np.array(quantiles)
        self._simulator: Simulator3 | None = None

    def get(self, simulator: Simulator3) -> np.ndarray:
        if self._simulator is not simulator:
            self._simulator = simulator
            self._count = np.full(len(simulator.arrival_count), -1)
            self._values = np.zeros((len(simulator.arrival_count), len(self.quantiles)))
        changed = np.flatnonzero(self._count != simulator.arrival_count)
        if len(changed) > 0:
            count = simulator.arrival_count[changed]
            self._values[changed] = row_quantiles(simulator.arrival_climbs_m_s[changed], count, self.quantiles)
            self._count[changed] = count
        return self._values


class FlightPolicyBatchThreeZones(FlightPolicyBatchBase):
    """Three zones, equal unless told otherwise. Climb in the bottom zone in anything, in the other two only above a quantile of the climbs met so far."""

    def __init__(
        self,
        progress_quantile: float,
        lift_zone_quantile: float,
        lift_zone_fraction: float = 1 / 3,
        progress_zone_fraction: float = 2 / 3,
    ):
        super().__init__(f"ThreeZones ({progress_quantile}, {lift_zone_quantile})")
        self.lift_zone_fraction = lift_zone_fraction
        self.progress_zone_fraction = progress_zone_fraction
        self.explore_thermal_count = 2
        self._cache = ArrivalQuantiles([progress_quantile, lift_zone_quantile])

    def use_thermal(self, simulator: Simulator3) -> np.ndarray:
        thresholds = self._cache.get(simulator)
        fraction = simulator.altitude_m / simulator.days.usable_altitude_m
        threshold = np.where(fraction > self.progress_zone_fraction, thresholds[:, 0], thresholds[:, 1])
        is_exploring = simulator.arrival_count <= self.explore_thermal_count
        return (simulator.climb_m_s >= threshold) | (fraction < self.lift_zone_fraction) | is_exploring


class FlightPolicyBatchSlidingScale(FlightPolicyBatchBase):
    """A rule for humans, read off the neural network: the higher you are the pickier you get, and late in the day you stop being picky.

    Climb in anything above `slope * height + offset` times the median climb met so far, with height as fraction of the ceiling.
    Between `late_hour` and `late_hour + 2` the threshold fades to zero.
    """

    def __init__(self, slope: float = 1.5, offset: float = -0.2, late_hour: float = 13.5):
        super().__init__("SlidingScale")
        self.slope = slope
        self.offset = offset
        self.late_hour = late_hour
        self._median = ArrivalQuantiles([0.5])

    def use_thermal(self, simulator: Simulator3) -> np.ndarray:
        median_m_s = self._median.get(simulator)[:, 0]
        fraction = simulator.altitude_m / simulator.days.usable_altitude_m
        fade = np.clip((self.late_hour + 2 - simulator.hour) / 2, 0, 1)
        return simulator.climb_m_s >= median_m_s * (self.slope * fraction + self.offset) * fade
