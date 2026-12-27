# paraai
Reinforcement learning paragliding policies


## install and activation
So I use gitbash on windows, these command should also work on linux but i am to lazy to test it.

### Getting the main body of dependancies
Installing poetry and create an enviornment
```bash
poetry lock
poetry install
```

### Getting torch
So installing cuda ect is a bit of a rabit hole i dont want to go into, but i use:
```bash
poetry run pip install --upgrade pip
poetry run pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1+cu121 \
  torchvision==0.20.1+cu121 \
  torchaudio==2.5.1+cu121
poetry run pip install torchrl
```
### Checking if the GPU is happy
```bash
python script/check_cuda.py
```

## Linting / formatting
To fix lint issues and format code (run from project root):
```bash
poetry run ruff check --fix .
poetry run ruff format .
```

## Running the expiriments
I ship with 1 policy included, but if you want to train your own you can use.
```bash
python scripts/train_neural_policy.py
```

This creates all the images and tables used in my speed to fly article
```bash
python scripts/create_all_stf.py
```

### The speed to fly at Christmas
The simulator with the thermal model fitted on tracklogs (`paraai/model/atmosphere_model.py`, `paraai/simulator_3.py`) runs on a CPU.
The trained policy is in `models/neural_policy_christmas.pth`. Run from the project root:
```bash
export PYTHONPATH=$PWD
python script/flight/create_all_stf_christmas.py                         # tables and figures, about a minute
python script/flight/train_policy_christmas.py --seed 1 --iterations 300 # train your own, about 13 minutes
python -m pytest tests
```
Write your own strategy by extending `FlightPolicyBatchBase` in `paraai/flight_policy_batch.py`.

The 2026 article runs from commit fa028e4, its scripts do not run on later versions.

### Install GDAL (Windows, Python 3.11)
Gdal is a shitshow, it does not play well with windows for stupid reasons.

Download the wheel: https://github.com/cgohlke/geospatial-wheels/releases/download/v2025.7.4/GDAL-3.11.1-cp311-cp311-win_amd64.whl  
Then install with pip:  
pip install GDAL-3.11.1-cp311-cp311-win_amd64.whl