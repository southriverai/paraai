"""The atmosphere of "A slightly more advanced model for paragliding atmospherics", in a form the simulator can sample.

A thermal climbs at

    V_c = F_c(day of year) * D * S * F_t(day of year, hour) * F_x(altitude)

F_c, F_t, F_x, the ceiling and the distance between thermals come from the fits on 19 million climbs (script/climb). Two spreads are
assumptions, because the fits only describe means: D is how good the day is and S is how good the thermal is. Both are scaled chi-squares
with a mean of 1.

All functions take and return numpy arrays, so many flights can be simulated at once. Hours are local solar hours.
"""

import numpy as np
from pydantic import BaseModel

# script/climb/show_time_of_day.py, _SINE_PARAMS: mean strength of the climbs that were flown at a day of year and hour
_HOUR_BASE = 0.5779
_HOUR_A_DAY, _HOUR_PHI_DAY = 0.1601, -1.2103
_HOUR_A_HOUR, _HOUR_PHI_HOUR = 0.3820, -1.6094
# script/climb/show_time_of_day.py, _GAUSSIAN_PARAMS: number of climbs, mean hour and standard deviation in hours, January to December
_CLIMBS_COUNT = np.array(
    [39933, 123839, 390375, 568925, 587794, 619674, 708771, 742609, 410823, 140004, 39738, 18550],
    dtype=float,
)
_CLIMBS_HOUR_MEAN = np.array([12.81, 12.96, 12.86, 12.34, 12.21, 12.30, 12.45, 12.49, 12.52, 12.48, 12.65, 12.57])
_CLIMBS_HOUR_STD = np.array([1.07, 1.24, 1.49, 1.73, 1.84, 1.88, 1.85, 1.78, 1.58, 1.34, 1.12, 1.07])
_MONTH_CENTER_DAY = (np.arange(12) + 0.5) * 365 / 12


def _interpolate_month(day_of_year: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.interp(day_of_year, _MONTH_CENTER_DAY, values, period=365)


class AthmosphereModel(BaseModel):
    # Mean climb by day of year (show_seasons.py), as published
    season_base_m_s: float = 0.9187
    season_a1_m_s: float = 0.1619
    season_phi1: float = -1.2196
    season_a2_m_s: float = 0.0375
    season_phi2: float = -1.2669

    # Speed profile within a climb (show_inside.py)
    profile_a: float = 0.2010
    profile_b: float = 1.8951
    profile_x0: float = 0.4855

    # Ceiling above sea level by climb strength (show_ceiling.py)
    ceiling_base_m: float = 700.0
    ceiling_gain_m: float = 1800.0
    ceiling_mu_m_s: float = 1.34
    ceiling_sigma_m_s: float = 0.59
    # The ceilings are above sea level, so the simulator needs a ground. The lowest ceiling of the fit serves as the valley floor.
    ground_m: float = 700.0
    usable_altitude_min_m: float = 200.0

    # Distance between thermals (show_progress.py)
    distance_min_m: float = 300.0
    distance_scale_m: float = 376.87
    distance_df: float = 3.86

    # Assumed spreads: coefficient of variation sqrt(2 / df), so 0.3 between days and 0.5 between thermals (as in the 2026 model)
    day_df: float = 22.0
    thermal_df: float = 8.0

    # Thermals become rare early and late in the day, in proportion to the number of climbs flown at that hour. Pilots also land for
    # other reasons than a lack of thermals, so a width above 1 gives a longer day than the logged one.
    day_width: float = 1.0

    def season_strength_m_s(self, day_of_year: np.ndarray) -> np.ndarray:
        """F_c: mean climb on a day of the year (0-364)."""
        t = 2 * np.pi * np.asarray(day_of_year) / 365
        return (
            self.season_base_m_s + self.season_a1_m_s * np.sin(t + self.season_phi1) + self.season_a2_m_s * np.sin(2 * t + self.season_phi2)
        )

    def hour_multiplier(self, day_of_year: np.ndarray, hour: np.ndarray) -> np.ndarray:
        """F_t: strength at an hour relative to the mean climb of that day.

        The fit gives the strength in m/s with the season already in it. Dividing by its mean over the hours at which climbs were flown
        takes the season out again, so F_c * F_t counts it once and averages to F_c.
        """
        day_of_year = np.asarray(day_of_year)
        day_part = _HOUR_BASE + _HOUR_A_DAY * np.sin(2 * np.pi * day_of_year / 365 + _HOUR_PHI_DAY)
        omega = 2 * np.pi / 24
        strength = day_part + _HOUR_A_HOUR * np.sin(omega * np.asarray(hour) + _HOUR_PHI_HOUR)
        mean_hour = _interpolate_month(day_of_year, _CLIMBS_HOUR_MEAN)
        std_hour = _interpolate_month(day_of_year, _CLIMBS_HOUR_STD)
        # mean of a sine over a Gaussian
        strength_mean = day_part + _HOUR_A_HOUR * np.exp(-0.5 * (omega * std_hour) ** 2) * np.sin(omega * mean_hour + _HOUR_PHI_HOUR)
        return np.maximum(strength, 0.0) / strength_mean

    def thermal_probability(self, day_of_year: np.ndarray, hour: np.ndarray) -> np.ndarray:
        """Chance that a thermal is working at an hour, relative to the best hour of that day."""
        mean_hour = _interpolate_month(day_of_year, _CLIMBS_HOUR_MEAN)
        std_hour = _interpolate_month(day_of_year, _CLIMBS_HOUR_STD) * self.day_width
        return np.exp(-0.5 * ((np.asarray(hour) - mean_hour) / std_hour) ** 2)

    def _profile(self, fraction: np.ndarray) -> np.ndarray:
        return self.profile_b - self.profile_a * np.cosh((fraction - self.profile_x0) / self.profile_a)

    @property
    def profile_full_climb_mean(self) -> float:
        """Average of the raw profile over the time of one climb from ground to ceiling."""
        fraction = (np.arange(1000) + 0.5) / 1000
        return float(1.0 / np.mean(1.0 / self._profile(fraction)))

    def altitude_multiplier(self, fraction: np.ndarray) -> np.ndarray:
        """F_x: speed at a fraction (0-1) of the usable altitude, scaled so a full climb takes as long as one at the mean strength."""
        return self._profile(np.clip(fraction, 0.0, 1.0)) / self.profile_full_climb_mean

    def usable_altitude_m(self, day_strength_m_s: np.ndarray) -> np.ndarray:
        """Height of the ceiling above the ground on a day with this mean climb."""
        z = (np.asarray(day_strength_m_s) - self.ceiling_mu_m_s) / self.ceiling_sigma_m_s
        ceiling_m = self.ceiling_base_m + self.ceiling_gain_m * np.exp(-0.5 * z**2)
        return np.maximum(ceiling_m - self.ground_m, self.usable_altitude_min_m)

    def sample_day_of_year(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Sample days in proportion to the climbs that were logged in their month."""
        weight = _CLIMBS_COUNT * _CLIMBS_HOUR_STD
        month = rng.choice(12, size=size, p=weight / weight.sum())
        return (month + rng.random(size)) * 365 / 12

    def sample_day_strength_m_s(self, rng: np.random.Generator, day_of_year: np.ndarray) -> np.ndarray:
        """F_c * D"""
        return self.season_strength_m_s(day_of_year) * rng.chisquare(self.day_df, np.shape(day_of_year)) / self.day_df

    def sample_thermal_multiplier(self, rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        """S"""
        return rng.chisquare(self.thermal_df, shape) / self.thermal_df

    def sample_distance_between_thermals_m(self, rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        """X_t"""
        return self.distance_min_m + self.distance_scale_m * rng.chisquare(self.distance_df, shape)
