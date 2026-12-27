"""The neural network of "The speed to fly in 2026" (models/neural_policy.pth), flying in Simulator3 without retraining."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from paraai.flight_policy_batch import FlightPolicyBatchBase, row_quantiles
from paraai.simulator_3 import THERMAL_COUNT_MAX, Simulator3

DECILES = np.arange(1, 11) / 10


def _load_network(path_file: Path) -> nn.Module:
    """ThermalPolicyNetwork without its dropout layers, which do nothing when flying."""
    weights = torch.load(path_file, map_location="cpu", weights_only=True)
    layers: list[nn.Module] = []
    for name in ("network.0", "network.3", "network.6"):
        weight = weights[f"{name}.weight"]
        layer = nn.Linear(weight.shape[1], weight.shape[0])
        layer.load_state_dict({"weight": weight, "bias": weights[f"{name}.bias"]})
        layers += [layer, nn.ReLU()]
    layers[-1] = nn.Sigmoid()
    return nn.Sequential(*layers)


class FlightPolicyBatchNeuralNetwork2026(FlightPolicyBatchBase):
    """Rebuilds the inputs of 2026: deciles over every leg flown (each glide, each thermal on arrival, each climb), altitude, climb, time."""

    def __init__(self, path_file: Path = Path("models", "neural_policy.pth")):
        super().__init__("NeuralNetwork2026")
        self.network = _load_network(path_file)
        self._simulator: Simulator3 | None = None

    def _reset(self, simulator: Simulator3) -> None:
        n = len(simulator.altitude_m)
        self._simulator = simulator
        self._legs_m_s = np.full((n, 3 * THERMAL_COUNT_MAX), np.nan)
        self._leg_count = np.zeros(n, dtype=int)
        self._seen_count = np.zeros(n, dtype=int)
        self._is_new = np.zeros(n, dtype=bool)
        self._deciles = np.zeros((n, 10))

    def _append(self, flights: np.ndarray, climb_m_s: np.ndarray) -> None:
        self._legs_m_s[flights, self._leg_count[flights]] = climb_m_s
        self._leg_count[flights] += 1

    def _update_deciles(self, flights: np.ndarray) -> None:
        if len(flights) > 0:
            self._deciles[flights] = row_quantiles(self._legs_m_s[flights], self._leg_count[flights], DECILES)

    def use_thermal(self, simulator: Simulator3) -> np.ndarray:
        if self._simulator is not simulator:
            self._reset(simulator)
        arrived = np.flatnonzero(simulator.arrival_count > self._seen_count)
        self._append(arrived, np.full(len(arrived), simulator.aircraft_model.sink_max_m_s))
        self._append(arrived, simulator.climb_m_s[arrived])
        self._seen_count[arrived] = simulator.arrival_count[arrived]
        self._is_new[arrived] = True
        self._update_deciles(arrived)

        n = len(simulator.altitude_m)
        fraction = simulator.altitude_m / simulator.days.usable_altitude_m
        time = np.minimum((simulator.hour - simulator.days.take_off_hour) / 6, 1.0)
        state = np.column_stack([self._deciles, fraction, simulator.climb_m_s, time])
        with torch.no_grad():
            stay = self.network(torch.from_numpy(np.column_stack([state, np.ones(n)]).astype(np.float32)))
            leave = self.network(torch.from_numpy(np.column_stack([state, np.zeros(n)]).astype(np.float32)))
        use_thermal = (stay > leave).squeeze(1).numpy()

        started = np.flatnonzero(use_thermal & self._is_new & ~simulator.is_landed)
        self._append(started, simulator.climb_m_s[started])
        self._is_new[started] = False
        self._update_deciles(started)
        return use_thermal
