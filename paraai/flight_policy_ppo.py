"""A neural network strategy for Simulator3, trained with proximal policy optimisation (PPO)."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from paraai.flight_policy_batch import ArrivalQuantiles, FlightPolicyBatchBase
from paraai.model.atmosphere_model import AthmosphereModel
from paraai.model.model import AircraftModel
from paraai.simulator_3 import Simulator3, sample_flight_days, simulate_batch

DECILES = [q / 10 for q in range(1, 11)]
FEATURE_COUNT = 8 + len(DECILES)
REWARD_SCALE_M = 10000.0


def extract_features(simulator: Simulator3, deciles_m_s: np.ndarray) -> np.ndarray:
    """What the pilot knows: altitude, ceiling, climb, clock, date and the climbs met so far."""
    usable_m = simulator.days.usable_altitude_m
    season = 2 * np.pi * simulator.days.day_of_year / 365
    return np.column_stack(
        [
            simulator.altitude_m / usable_m,
            simulator.altitude_m / 1000,
            usable_m / 1000,
            simulator.climb_m_s,
            (simulator.hour - 12.5) / 3,
            np.sin(season),
            np.cos(season),
            np.log1p(simulator.arrival_count) / 3,
            deciles_m_s,
        ]
    ).astype(np.float32)


class ActorCritic(nn.Module):
    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.actor = self._build(hidden_size)
        self.critic = self._build(hidden_size)
        # start out as a pilot that mostly keeps climbing, a coin flip per step would leave every thermal at once
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.constant_(self.actor[-1].bias, 3.0)

    @staticmethod
    def _build(hidden_size: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(FEATURE_COUNT, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )


class FlightPolicyBatchNeuralNetwork(FlightPolicyBatchBase):
    def __init__(self, network: ActorCritic, policy_name: str = "NeuralNetwork"):
        super().__init__(policy_name)
        self.network = network
        self._deciles = ArrivalQuantiles(DECILES)

    @staticmethod
    def load(path_file: Path, policy_name: str = "NeuralNetwork") -> "FlightPolicyBatchNeuralNetwork":
        network = ActorCritic()
        network.load_state_dict(torch.load(path_file, map_location="cpu", weights_only=True))
        return FlightPolicyBatchNeuralNetwork(network, policy_name)

    def use_thermal(self, simulator: Simulator3) -> np.ndarray:
        features = extract_features(simulator, self._deciles.get(simulator))
        with torch.no_grad():
            return self.network.actor(torch.from_numpy(features)).squeeze(1).numpy() > 0


@dataclass
class PPOSettings:
    iteration_count: int = 200
    flight_count: int = 768
    epoch_count: int = 4
    minibatch_size: int = 8192
    learning_rate: float = 1e-3
    gae_lambda: float = 0.98
    clip: float = 0.2
    entropy_weight: float = 0.002


def _fly_and_record(network: ActorCritic, simulator: Simulator3, rng: np.random.Generator, gae_lambda: float) -> list[torch.Tensor]:
    """Fly a batch to the ground with random exploration. Returns features, actions, log probabilities, advantages and returns.

    The reward of a step is the change in distance plus glide range. The glide range is 0 on the ground, so the rewards of a flight add up
    to its distance (minus the glide from take off), while credit for a climb arrives at the climb rather than at the next glide.
    """
    deciles = ArrivalQuantiles(DECILES)
    glide_ratio = simulator.aircraft_model.velocity_max_m_s / -simulator.aircraft_model.sink_max_m_s
    records = []
    while not simulator.is_landed.all():
        is_flying = ~simulator.is_landed
        features = torch.from_numpy(extract_features(simulator, deciles.get(simulator)))
        with torch.no_grad():
            logit = network.actor(features).squeeze(1)
            value = network.critic(features).squeeze(1).numpy()
        action = rng.random(len(value)) < torch.sigmoid(logit).numpy()
        log_probability = -nn.functional.softplus(torch.where(torch.from_numpy(action), -logit, logit)).numpy()
        reach_before_m = simulator.distance_m + glide_ratio * simulator.altitude_m
        simulator.step(action)
        reward = (simulator.distance_m + glide_ratio * simulator.altitude_m - reach_before_m) / REWARD_SCALE_M
        records.append((features.numpy(), action, log_probability, value, reward, is_flying))
    features, action, log_probability, value, reward, is_flying = (np.stack(x) for x in zip(*records, strict=True))

    advantage = np.zeros_like(reward)
    next_value = np.zeros(reward.shape[1])
    next_advantage = np.zeros(reward.shape[1])
    for t in reversed(range(len(reward))):  # no discount, a kilometer at the end of the day is worth as much as one at the start
        delta = reward[t] + next_value - value[t]
        next_advantage = np.where(is_flying[t], delta + gae_lambda * next_advantage, 0.0)
        next_value = np.where(is_flying[t], value[t], 0.0)
        advantage[t] = next_advantage
    returns = advantage + value
    return [torch.from_numpy(x[is_flying].astype(np.float32)) for x in (features, action, log_probability, advantage, returns)]


def train_ppo(
    atmosphere: AthmosphereModel,
    aircraft_model: AircraftModel,
    settings: PPOSettings,
    seed: int,
    log: Callable[[dict], None] = print,
) -> ActorCritic:
    """Train a network and return the version that flew furthest on average on a fixed set of validation days."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 1])
    validation_days = sample_flight_days(atmosphere, np.random.default_rng(20270000), 2000)  # the same for every seed
    network = ActorCritic()
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.learning_rate)
    best_km = -np.inf
    best_state = None
    decision_count = 0
    for iteration in range(settings.iteration_count):
        for group in optimizer.param_groups:
            group["lr"] = settings.learning_rate * (1 - 0.95 * iteration / settings.iteration_count)
        days = sample_flight_days(atmosphere, rng, settings.flight_count)
        data = _fly_and_record(network, Simulator3(atmosphere, aircraft_model, days), rng, settings.gae_lambda)
        features, action, log_probability, advantage, returns = data
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        decision_count += len(features)
        for _ in range(settings.epoch_count):
            for index in torch.randperm(len(features)).split(settings.minibatch_size):
                logit = network.actor(features[index]).squeeze(1)
                new_log_probability = -nn.functional.binary_cross_entropy_with_logits(logit, action[index], reduction="none")
                ratio = torch.exp(new_log_probability - log_probability[index])
                clipped = ratio.clamp(1 - settings.clip, 1 + settings.clip)
                actor_loss = -torch.minimum(ratio * advantage[index], clipped * advantage[index]).mean()
                entropy = torch.distributions.Bernoulli(logits=logit).entropy().mean()
                critic_loss = nn.functional.mse_loss(network.critic(features[index]).squeeze(1), returns[index])
                loss = actor_loss + 0.5 * critic_loss - settings.entropy_weight * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), 0.5)
                optimizer.step()
        if iteration % 5 == 4 or iteration == settings.iteration_count - 1:
            flights = simulate_batch(FlightPolicyBatchNeuralNetwork(network), atmosphere, aircraft_model, validation_days)
            mean_km = float(flights.distance_m.mean() / 1000)
            if mean_km > best_km:
                best_km = mean_km
                best_state = {k: v.clone() for k, v in network.state_dict().items()}
            log(
                {
                    "iteration": iteration + 1,
                    "flights": (iteration + 1) * settings.flight_count,
                    "decisions": decision_count,
                    "mean_km": round(mean_km, 2),
                    "median_km": round(float(np.median(flights.distance_m) / 1000), 2),
                }
            )
    network.load_state_dict(best_state)
    return network
