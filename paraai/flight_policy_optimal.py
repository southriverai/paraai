"""The best possible strategy for one known day, by dynamic programming. A yardstick for strategies that have to find out about the day.

It knows the strength of the day and of the thermal it is in, and the odds of what comes next, but not the next thermals themselves.
"""

import numpy as np
from scipy.stats import chi2

from paraai.flight_policy_batch import FlightPolicyBatchBase
from paraai.model.atmosphere_model import AthmosphereModel
from paraai.model.model import AircraftModel
from paraai.simulator_3 import Simulator3

STEP_S = 30.0
HOUR_START, HOUR_END = 10.0, 22.0


class FlightPolicyBatchOptimal(FlightPolicyBatchBase):
    def __init__(self, atmosphere: AthmosphereModel, aircraft_model: AircraftModel, day_of_year: float, day_strength_m_s: float):
        super().__init__("Optimal")
        self.usable_m = float(atmosphere.usable_altitude_m(np.array(day_strength_m_s)))
        sink_step_m = -aircraft_model.sink_max_m_s * STEP_S
        glide_step_m = aircraft_model.velocity_max_m_s * STEP_S
        self.altitudes_m = np.append(np.arange(0, self.usable_m, sink_step_m), self.usable_m)
        altitude_count = len(self.altitudes_m)
        self.multipliers = chi2.ppf((np.arange(40) + 0.5) / 40, atmosphere.thermal_df) / atmosphere.thermal_df

        # chance that the next thermal is k glide steps away
        edges = (np.arange(altitude_count + 2) - 0.5) * glide_step_m
        cdf = chi2.cdf((edges - atmosphere.distance_min_m) / atmosphere.distance_scale_m, atmosphere.distance_df)
        steps = np.arange(1, altitude_count + 1)
        chance = np.diff(cdf)[1:]

        hours = np.arange(HOUR_START, HOUR_END, STEP_S / 3600)
        day = np.full(len(hours), day_of_year)
        works = atmosphere.thermal_probability(day, hours)
        base_m_s = day_strength_m_s * atmosphere.hour_multiplier(day, hours)
        profile = atmosphere.altitude_multiplier(self.altitudes_m / self.usable_m)

        # value = meters still to be climbed, which times the glide ratio is distance
        n = len(hours)
        value_leave = np.zeros((n + altitude_count + 1, altitude_count))
        value_arrive = np.zeros((n + altitude_count + 1, altitude_count))  # at a thermal, before knowing if it works
        value_in = np.zeros((altitude_count, len(self.multipliers)))  # in a working thermal, at the next time step
        self.is_staying = np.zeros((n, altitude_count, len(self.multipliers)), dtype=bool)
        arrive_altitude_m = self.altitudes_m[:, None] - steps[None, :] * sink_step_m  # [altitude, step]
        is_up = arrive_altitude_m > 0
        position = np.clip(arrive_altitude_m / sink_step_m, 0, altitude_count - 1)
        low = np.floor(position).astype(int)
        high = np.minimum(low + 1, altitude_count - 1)
        weight = position - low
        for t in reversed(range(n)):
            arrive = value_arrive[t + steps]  # [step, altitude]
            k = np.arange(len(steps))[None, :]
            next_value = arrive[k, low] * (1 - weight) + arrive[k, high] * weight
            value_leave[t] = (chance * is_up * next_value).sum(axis=1)

            climb_m = base_m_s[t] * profile[:, None] * self.multipliers[None, :] * STEP_S
            new_altitude_m = np.minimum(self.altitudes_m[:, None] + climb_m, self.usable_m)
            stays_alive = works[min(t + 1, n - 1)] / works[t] if hours[t] > 12.5 else 1.0
            value_stay = np.empty_like(climb_m)
            for s in range(len(self.multipliers)):
                go_on = np.interp(new_altitude_m[:, s], self.altitudes_m, value_in[:, s])
                go_off = np.interp(new_altitude_m[:, s], self.altitudes_m, value_leave[t + 1])
                value_stay[:, s] = stays_alive * go_on + (1 - stays_alive) * go_off
            value_stay += new_altitude_m - self.altitudes_m[:, None]
            self.is_staying[t] = value_stay > value_leave[t][:, None]
            self.is_staying[t, -1] = False
            value_in = np.maximum(value_stay, value_leave[t][:, None])
            value_in[-1] = value_leave[t, -1]
            value_arrive[t] = works[t] * value_in.mean(axis=1) + (1 - works[t]) * value_leave[t]

    def use_thermal(self, simulator: Simulator3) -> np.ndarray:
        t = np.clip(((simulator.hour - HOUR_START) * 3600 / STEP_S).astype(int), 0, len(self.is_staying) - 1)
        a = np.abs(simulator.altitude_m[:, None] - self.altitudes_m[None, :]).argmin(axis=1)
        index = np.clip(simulator.thermal_index, 0, None)
        multiplier = simulator.days.thermal_multiplier[np.arange(len(t)), index]
        s = np.abs(multiplier[:, None] - self.multipliers[None, :]).argmin(axis=1)
        return self.is_staying[t, a, s]
