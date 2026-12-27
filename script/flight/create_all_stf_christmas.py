"""Create the tables and figures of "The speed to fly at Christmas".

python script/flight/create_all_stf_christmas.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from paraai.flight_policy_2026 import FlightPolicyBatchNeuralNetwork2026
from paraai.flight_policy_batch import (
    FlightPolicyBatchAlwaysThermal,
    FlightPolicyBatchBase,
    FlightPolicyBatchNeverThermal,
    FlightPolicyBatchSlidingScale,
    FlightPolicyBatchThreeZones,
)
from paraai.flight_policy_optimal import FlightPolicyBatchOptimal
from paraai.flight_policy_ppo import FlightPolicyBatchNeuralNetwork, extract_features
from paraai.model.atmosphere_model import AthmosphereModel
from paraai.model.model import AircraftModel
from paraai.simulator_3 import FlightDays, Simulator3, sample_flight_days, simulate_batch

AIRCRAFT = AircraftModel(velocity_max_m_s=10, sink_max_m_s=-1)
PATH_MODEL = Path("models", "neural_policy_christmas.pth")
PATH_OUTPUT = Path("data", "speed_to_fly_christmas")
JULY_15 = 195.0

INK, INK_SOFT, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, GREEN, ORANGE = "#257de0", "#00b894", "#f47230"


def get_policies() -> list[FlightPolicyBatchBase]:
    # tuned on other days than the ones flown below
    tuned = FlightPolicyBatchThreeZones(0.5, 0.2, 0.5, 0.8)
    tuned.policy_name = "ThreeZones tuned (0.5, 0.2)"
    return [
        FlightPolicyBatchNeverThermal(),
        FlightPolicyBatchAlwaysThermal(),
        FlightPolicyBatchThreeZones(1.0, 0.7),
        FlightPolicyBatchThreeZones(0.9, 0.5),
        FlightPolicyBatchThreeZones(0.8, 0.3),
        FlightPolicyBatchThreeZones(0.7, 0.1),
        tuned,
        FlightPolicyBatchSlidingScale(),
        FlightPolicyBatchNeuralNetwork2026(),
        FlightPolicyBatchNeuralNetwork.load(PATH_MODEL),
    ]


def fly_all(atmosphere: AthmosphereModel, days: FlightDays, policies: list[FlightPolicyBatchBase]) -> dict[str, Simulator3]:
    return {policy.policy_name: simulate_batch(policy, atmosphere, AIRCRAFT, days) for policy in policies}


def summarize(flights: Simulator3) -> dict[str, float]:
    distance_km = flights.distance_m / 1000
    return {
        "median_km": round(float(np.median(distance_km)), 1),
        "p90_km": round(float(np.percentile(distance_km, 90)), 1),
        "mean_km": round(float(distance_km.mean()), 1),
        "mean_standard_error_km": round(float(distance_km.std() / np.sqrt(len(distance_km))), 2),
        "under_30_km_percent": round(float((distance_km < 30).mean() * 100), 1),
        "median_landing_hour": round(float(np.median(flights.hour)), 1),
        "climbing_time_percent": round(
            float((flights.climbing_time_s / ((flights.hour - flights.days.take_off_hour) * 3600)).mean() * 100)
        ),
    }


def average_july_day(atmosphere: AthmosphereModel, flight_count: int) -> tuple[FlightDays, float]:
    """Flights that all get the average 15 July, so only the thermals differ."""
    days = sample_flight_days(atmosphere, np.random.default_rng(2), flight_count, JULY_15)
    strength_m_s = float(atmosphere.season_strength_m_s(np.array(JULY_15)))
    days.day_strength_m_s[:] = strength_m_s
    days.usable_altitude_m[:] = atmosphere.usable_altitude_m(np.array(strength_m_s))
    return days, strength_m_s


def create_tables() -> dict[str, Simulator3]:
    atmosphere = AthmosphereModel()
    results = {}
    flights = fly_all(atmosphere, sample_flight_days(atmosphere, np.random.default_rng(1), 10000), get_policies())
    results["main"] = {name: summarize(x) for name, x in flights.items()}

    month = np.floor(flights["NeuralNetwork"].days.day_of_year * 12 / 365).astype(int) + 1
    results["median_km_by_month"] = {
        name: {int(m): round(float(np.median(flights[name].distance_m[month == m]) / 1000), 1) for m in np.unique(month)}
        for name in ("AlwaysThermal", "NeuralNetwork")
    }

    days, strength_m_s = average_july_day(atmosphere, 4000)
    policies = [*get_policies(), FlightPolicyBatchOptimal(atmosphere, AIRCRAFT, JULY_15, strength_m_s)]
    results["average_july_day"] = {name: summarize(x) for name, x in fly_all(atmosphere, days, policies).items()}

    # Does the ranking survive if an assumption is wrong? Nothing is retrained.
    variants = {
        "all_days_equally_good": {"day_df": 1e6},
        "thermals_more_alike": {"thermal_df": 22.0},
        "longer_day": {"day_width": 1.3},
        "ground_at_sea_level": {"ground_m": 0.0},
    }
    for name, changes in variants.items():
        variant = AthmosphereModel(**changes)
        days = sample_flight_days(variant, np.random.default_rng(3), 3000)
        results[name] = {k: summarize(x) for k, x in fly_all(variant, days, get_policies()).items()}

    (PATH_OUTPUT / "results.json").write_text(json.dumps(results, indent=2))
    for name, table in results.items():
        print(f"\n{name}")
        for policy_name, row in table.items():
            print(f"  {policy_name:30s}", row)
    return flights


def style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK_SOFT)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_hist(flights: dict[str, Simulator3]) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    labels = {"AlwaysThermal": BLUE, "ThreeZones tuned (0.5, 0.2)": ORANGE, "NeuralNetwork": GREEN}
    bins = np.arange(0, 181, 5)
    for name, color in labels.items():
        ax.hist(flights[name].distance_m / 1000, bins=bins, histtype="step", linewidth=2, color=color, label=name)
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Flights per 5 km")
    ax.set_title("Distance over the same 10000 days")
    ax.legend(frameon=False)
    style(ax)
    fig.savefig(PATH_OUTPUT / "hist.png", dpi=150, bbox_inches="tight")


def plot_day() -> None:
    """Two strategies on the same day with the same thermals. The flight closest to the median difference is shown."""
    atmosphere = AthmosphereModel()
    days, _ = average_july_day(atmosphere, 500)
    policies = {"AlwaysThermal": FlightPolicyBatchAlwaysThermal(), "NeuralNetwork": FlightPolicyBatchNeuralNetwork.load(PATH_MODEL)}
    tracks = {}
    for name, policy in policies.items():
        simulator = Simulator3(atmosphere, AIRCRAFT, days)
        track = [(np.zeros(500), days.take_off_fraction * days.usable_altitude_m)]
        while not simulator.is_landed.all():
            track.append((simulator.distance_m.copy(), simulator.altitude_m.copy()))
            use_thermal = policy.use_thermal(simulator)
            # the top of the climb, just before the glide that the simulator adds in the same step
            top_m = np.where(use_thermal, simulator.altitude_m + simulator.climb_m_s * simulator.thermal_time_step_s, simulator.altitude_m)
            track.append((simulator.distance_m.copy(), np.minimum(top_m, days.usable_altitude_m)))
            simulator.step(use_thermal)
        track.append((simulator.distance_m.copy(), simulator.altitude_m.copy()))
        tracks[name] = (np.array(track), simulator)
    difference = tracks["NeuralNetwork"][1].distance_m - tracks["AlwaysThermal"][1].distance_m
    flight = int(np.abs(difference - np.median(difference)).argmin())

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, sharey=True)
    for ax, (name, color) in zip(axes, {"AlwaysThermal": BLUE, "NeuralNetwork": GREEN}.items(), strict=True):
        track, simulator = tracks[name]
        ax.plot(track[:, 0, flight] / 1000, track[:, 1, flight], color=color, linewidth=2)
        hours = simulator.hour[flight]
        ax.set_title(f"{name}: {simulator.distance_m[flight] / 1000:.0f} km, landed at {int(hours)}:{int(hours % 1 * 60):02d}", loc="left")
        ax.axhline(days.usable_altitude_m[flight], color=INK_SOFT, linewidth=1, linestyle=":")
        ax.set_ylabel("Height above ground (m)")
        ax.set_ylim(0, None)
        style(ax)
    axes[1].set_xlim(0, max(x.distance_m[flight] for _, x in tracks.values()) / 1000 * 1.02)
    axes[1].set_xlabel("Distance (km)")
    fig.tight_layout()
    fig.savefig(PATH_OUTPUT / "day.png", dpi=150)


def lowest_accepted_climb_m_s(policy: FlightPolicyBatchNeuralNetwork, fractions: np.ndarray, hour: float) -> np.ndarray:
    """The weakest climb in which the network stays, for a pilot who has met the usual thermals of an average July day."""
    atmosphere = AthmosphereModel()
    rng = np.random.default_rng(4)
    strength_m_s = float(atmosphere.season_strength_m_s(np.array(JULY_15)))
    # what earlier thermals looked like on arrival, halfway up
    met = strength_m_s * atmosphere.sample_thermal_multiplier(rng, (100000,)) * atmosphere.altitude_multiplier(np.array(0.5))
    deciles = np.quantile(met, np.arange(1, 11) / 10)
    deciles[-1] = np.quantile(met, 1 - 1 / 25)
    climbs = np.arange(0.0, 4.0, 0.01)
    lowest = np.full(len(fractions), np.nan)
    usable_m = float(atmosphere.usable_altitude_m(np.array(strength_m_s)))
    for i, fraction in enumerate(fractions):
        n = len(climbs)

        class View:
            class days:
                usable_altitude_m = np.full(n, usable_m)
                day_of_year = np.full(n, JULY_15)

            altitude_m = np.full(n, fraction * usable_m)
            climb_m_s = climbs

        View.hour = np.full(n, hour)
        View.arrival_count = np.full(n, 15)
        features = extract_features(View, np.tile(deciles, (n, 1)))
        with torch.no_grad():
            is_staying = policy.network.actor(torch.from_numpy(features)).squeeze(1).numpy() > 0
        if is_staying.any():
            lowest[i] = climbs[is_staying.argmax()]
    return lowest


def plot_threshold() -> None:
    policy = FlightPolicyBatchNeuralNetwork.load(PATH_MODEL)
    fractions = np.linspace(0.02, 0.98, 97)
    fig, ax = plt.subplots(figsize=(12, 6))
    rows = {}
    for hour, color in {11.0: BLUE, 13.0: GREEN, 15.0: ORANGE}.items():
        lowest = lowest_accepted_climb_m_s(policy, fractions, hour)
        rows[hour] = lowest[[8, 23, 48, 73, 88]].round(2).tolist()
        ax.plot(fractions * 100, lowest, color=color, linewidth=2, label=f"{int(hour)}:00 solar time")
    print("lowest climb at 10, 25, 50, 75, 90% height", rows)
    ax.set_xlabel("Height (% of the way from ground to ceiling)")
    ax.set_ylabel("Weakest climb worth taking (m/s)")
    ax.set_title("What the network accepts on an average day in July")
    ax.set_ylim(0, None)
    ax.set_xlim(0, 100)
    ax.legend(frameon=False)
    style(ax)
    fig.savefig(PATH_OUTPUT / "threshold.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": INK_SOFT})
    PATH_OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_hist(create_tables())
    plot_day()
    plot_threshold()
