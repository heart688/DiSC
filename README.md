# DiSC

**Distillation-Free Condensation of Large-Scale Spatiotemporal Datasets**

DiSC builds a condensed training set directly from observations. DARE uses observed changes to refine spatial groups. CARE encodes shared histories, and the target corrections recover each group’s observed mean forecast targets.

## Quick start on CPU

With Python 3.10 and Git installed, run the following commands on Linux. The smoke test generates its own traffic and gridded data, builds and decodes each dataset, and trains and scores a small MTGNN on CPU.

```sh
git clone https://github.com/heart688/DiSC.git
cd DiSC
python3.10 -m venv .venv/cpu
source .venv/cpu/bin/activate
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m disc upstream
python -m disc smoke
```

`upstream` fetches the [pinned STemDist revision](https://github.com/kbrother/STemDist/tree/c2e96ea60996e7c1081b9b06e470d17c76b883b2) used for initial grouping and MTGNN.

## Build and decode a benchmark dataset on CPU

Download the [official benchmark splits](https://github.com/kbrother/STemDist/tree/c2e96ea60996e7c1081b9b06e470d17c76b883b2#real-world-datasets-which-we-used). Place each archive at `official/<dataset>.zip`, or put `train.npz`, `val.npz`, and `test.npz` in `official/<dataset>/`. For example, with `official/GBA.zip`, run

```sh
python -m disc prepare GBA train --source official/GBA.zip
python -m disc cpu-cost GBA
python -m disc decode runs/formal/cpu-cost/GBA/base.st187 \
  runs/formal/cpu-cost/GBA/target.st235 --output runs/gba_decoded.pt
```

The decoded file contains historical inputs `x`, observed group targets `y`, and group populations `w`. The CPU receipt at `runs/formal/cpu-cost/GBA/cpu_build.json` records `construction_seconds` and the combined file size, `delivery_bytes`.

## Reproduce the DiSC results in the main accuracy table

From the repository root, use a separate environment for the paper’s MTGNN evaluation. The reference runs used an NVIDIA A100, PyTorch 2.1.2, and CUDA 12.1.

```sh
python3.10 -m venv .venv/cuda
source .venv/cuda/bin/activate
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m disc upstream
python -m disc --device cuda:0 main-table --source official
```

The runner uses three builds per dataset and five MTGNN initializations per build at 0.5% nominal retention. It selects checkpoints by validation RRMSE and evaluates RMAE and RRMSE on the official test splits. The five-dataset summary is written to `runs/formal/main_table.csv` and the individual scores to `runs/formal/main_table.json`.

- Use `--domain GBA` to run one dataset, or `--skip-cpu-cost` to skip the separate CPU construction measurement.
- Accuracy runs use the target channel on all five datasets. CPU construction measurements use one feature on GBA, GLA, and CA, and six on ERA5 and CAMS.
- [Reference results](reference_main_table.csv) give the reported mean errors, sample standard deviations, and CPU construction times. [Configurations](configs/) specify the splits, budgets, build seeds, and reference hashes for each dataset.

### Run a single build and initialization

```sh
python -m disc prepare GBA train --source official/GBA.zip
python -m disc --device cuda:0 build GBA 0
python -m disc prepare GBA val --source official/GBA.zip
python -m disc --device cuda:0 train GBA 0 0
python -m disc prepare GBA test --source official/GBA.zip
python -m disc --device cuda:0 score GBA 0 0
```

The formal build computes initial groups from the training split and checks them against the configured hashes. If you already have the matching archived assignments, `build --initial-labels FILE.npy` can reuse them.
