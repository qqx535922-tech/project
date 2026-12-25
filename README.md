# GNN-TrajGAN

This repository provides the implementation of GNN-TrajGAN, a road-network-constrained trajectory generation framework that integrates Graph Attention Networks (GAT), LSTM, spatial-temporal attention, and masked softmax with trajectory-level differential privacy (DP-SGD).

## Installation

Python 3.11 is recommended. Install PyTorch for your CUDA environment and the required dependencies:

```bash
pip install -r requirements.txt
```

## Datasets

Place the original T-Drive, GeoLife-GPS, and Porto-GPS datasets in:

```text
data/raw/
├── tdrive/
├── geolife/
└── porto/
```

Trajectories are map-matched to an OSM road network using HMM and Viterbi decoding. The configured analysis cohorts use a 75:25 train/test split with target training sizes of 32,000, 6,400, and 64,000, respectively.

## Experimental Settings

| Parameter | Value |
|---|---|
| GAT | 2 layers, 4 heads, 64 dimensions |
| Generator / discriminator | 2-layer LSTM / BiLSTM, 128 hidden units |
| HMM radius / sigma / beta | 150 m / 30 m / 50 m |
| Batch size / epochs | 64 / 100 |
| Optimizer / learning rate | Adam / 0.0002 |
| Gradient clipping | 1.0 |
| Privacy budget | ε = 0.5, 1.0; non-DP control |
| Random seeds | 42, 43, 44 |

Study regions, sampling schedules, embedding dimensions and evaluation settings are specified in [config.py](config.py) and the [experimental protocol](docs/protocol.md).

## Usage

Prepare, train, and evaluate all experiment settings:

```bash
python run_experiments.py --execute
```

Run a single T-Drive experiment:

```bash
python run_experiments.py --datasets tdrive --stages prepare --execute
python 3_train.py --dataset tdrive --epsilon 0.5 --seed 42 --out runs/tdrive/full/0.5/42
python 4_evaluate.py --dataset tdrive --checkpoint runs/tdrive/full/0.5/42/generator.pt --out runs/tdrive/full/0.5/42/eval --seed 42 --mia
```

The experiment driver includes GAT and attention ablations, hard-mask sensitivity analysis, and three-seed statistical reporting. Evaluation metrics include HD, Segment JSD, Length JSD, MI, MIA AUC, and ITR. External baseline predictions can be evaluated with `baseline_eval.py`.

Run outputs are saved under `runs/`. For lightweight core-module tests using synthetic inputs:

```bash
python -m unittest discover -s tests -v
```

**Source distribution:** the repository includes the implementation and experimental configuration. Datasets, checkpoints, and experimental outputs are not bundled. Run the commands above to generate local experiment artifacts.

See the [experimental protocol](docs/protocol.md) and [Chinese usage guide](docs/quickstart_zh.md).
