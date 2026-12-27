import numpy as np
import pytest

from paraai.flight_policy_batch import (
    FlightPolicyBatchAlwaysThermal,
    FlightPolicyBatchNeverThermal,
    FlightPolicyBatchSlidingScale,
    FlightPolicyBatchThreeZones,
    row_quantiles,
)
from paraai.flight_policy_optimal import FlightPolicyBatchOptimal
from paraai.model.atmosphere_model import AthmosphereModel
from paraai.model.model import AircraftModel
from paraai.simulator_3 import Simulator3, sample_flight_days, simulate_batch

AIRCRAFT = AircraftModel(velocity_max_m_s=10, sink_max_m_s=-1)


def test_season_matches_the_published_curve():
    strength = AthmosphereModel().season_strength_m_s(np.arange(365))
    assert strength.min() == pytest.approx(0.72, abs=0.02)
    assert strength.max() == pytest.approx(1.05, abs=0.02)


def test_hour_multiplier_averages_to_one_over_the_flown_climbs():
    atmosphere = AthmosphereModel()
    hours = np.linspace(0, 24, 4001)
    for day in (15, 105, 196, 349):
        weight = atmosphere.thermal_probability(np.array([day]), hours)
        mean = np.average(atmosphere.hour_multiplier(np.array([day]), hours), weights=weight)
        assert mean == pytest.approx(1.0, abs=0.01)


def test_full_climb_averages_the_thermal_strength():
    fraction = (np.arange(5000) + 0.5) / 5000
    assert np.mean(1 / AthmosphereModel().altitude_multiplier(fraction)) == pytest.approx(1.0, abs=1e-3)


def test_thermal_distance_matches_the_published_mean():
    distance = AthmosphereModel().sample_distance_between_thermals_m(np.random.default_rng(0), (200000,))
    assert distance.mean() == pytest.approx(300 + 376.87 * 3.86, rel=0.01)
    assert distance.min() >= 300


def test_never_thermal_is_a_straight_glide():
    atmosphere = AthmosphereModel()
    days = sample_flight_days(atmosphere, np.random.default_rng(0), 500)
    flights = simulate_batch(FlightPolicyBatchNeverThermal(), atmosphere, AIRCRAFT, days)
    np.testing.assert_allclose(flights.distance_m, days.take_off_fraction * days.usable_altitude_m * 10)


def test_energy_and_time_add_up():
    """Glide ratio 10 and 10 m/s: distance is 10 times all altitude ever had, and time is glide time plus climb time."""
    atmosphere = AthmosphereModel()
    days = sample_flight_days(atmosphere, np.random.default_rng(1), 500)
    simulator = Simulator3(atmosphere, AIRCRAFT, days)
    gained_m = np.zeros(500)
    policy = FlightPolicyBatchThreeZones(0.8, 0.3)
    while not simulator.is_landed.all():
        use_thermal = policy.use_thermal(simulator)
        room_m = days.usable_altitude_m - simulator.altitude_m
        gained_m += np.where(use_thermal & ~simulator.is_landed, np.minimum(simulator.climb_m_s * 30, room_m), 0)
        simulator.step(use_thermal)
        assert (simulator.altitude_m <= days.usable_altitude_m + 1e-6).all()
    np.testing.assert_allclose(simulator.distance_m, 10 * (days.take_off_fraction * days.usable_altitude_m + gained_m))
    duration_s = (simulator.hour - days.take_off_hour) * 3600
    np.testing.assert_allclose(duration_s, simulator.distance_m / 10 + simulator.climbing_time_s, rtol=1e-6)


def test_same_days_give_the_same_flights():
    atmosphere = AthmosphereModel()
    days = sample_flight_days(atmosphere, np.random.default_rng(2), 200)
    first = simulate_batch(FlightPolicyBatchAlwaysThermal(), atmosphere, AIRCRAFT, days)
    second = simulate_batch(FlightPolicyBatchAlwaysThermal(), atmosphere, AIRCRAFT, days)
    np.testing.assert_array_equal(first.distance_m, second.distance_m)


def test_row_quantiles_match_numpy():
    climbs = np.array([[3.0, 1.0, 2.0, np.nan], [5.0, np.nan, np.nan, np.nan]])
    quantiles = np.array([0.1, 0.5, 0.9])
    result = row_quantiles(climbs, np.array([3, 1]), quantiles)
    np.testing.assert_allclose(result[0], np.quantile([1, 2, 3], quantiles))
    np.testing.assert_allclose(result[1], 5.0)


def test_optimal_beats_the_simple_strategies_on_its_day():
    atmosphere = AthmosphereModel()
    days = sample_flight_days(atmosphere, np.random.default_rng(3), 1000, 195.0)
    strength_m_s = float(atmosphere.season_strength_m_s(np.array(195.0)))
    days.day_strength_m_s[:] = strength_m_s
    days.usable_altitude_m[:] = atmosphere.usable_altitude_m(np.array(strength_m_s))
    optimal = simulate_batch(FlightPolicyBatchOptimal(atmosphere, AIRCRAFT, 195.0, strength_m_s), atmosphere, AIRCRAFT, days)
    for policy in (FlightPolicyBatchAlwaysThermal(), FlightPolicyBatchThreeZones(0.5, 0.2), FlightPolicyBatchSlidingScale()):
        assert optimal.distance_m.mean() > simulate_batch(policy, atmosphere, AIRCRAFT, days).distance_m.mean()
