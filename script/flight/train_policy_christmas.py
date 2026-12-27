"""Train the neural network of "The speed to fly at Christmas". Runs on a CPU.

python script/flight/train_policy_christmas.py --seed 0
"""

import argparse
import json
import time
from pathlib import Path

import torch

from paraai.flight_policy_ppo import PPOSettings, train_ppo
from paraai.model.atmosphere_model import AthmosphereModel
from paraai.model.model import AircraftModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=PPOSettings.iteration_count)
    parser.add_argument("--output", type=Path, default=Path("data", "speed_to_fly_christmas"))
    args = parser.parse_args()
    torch.set_num_threads(1)  # the network is small, run several seeds side by side instead

    args.output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with (args.output / f"train_{args.seed}.jsonl").open("w") as file_log:

        def log(row: dict) -> None:
            file_log.write(json.dumps({**row, "seconds": round(time.time() - start)}) + "\n")
            file_log.flush()

        network = train_ppo(
            AthmosphereModel(),
            AircraftModel(velocity_max_m_s=10, sink_max_m_s=-1),
            PPOSettings(iteration_count=args.iterations),
            args.seed,
            log,
        )
    torch.save(network.state_dict(), args.output / f"policy_{args.seed}.pth")


if __name__ == "__main__":
    main()
