# DiSC

**Distillation-free condensation for spatiotemporal forecasting.**

DiSC turns large traffic and weather records into compact training datasets. A forecaster learns from group histories and observed futures, then makes predictions at every original location.

## 📚 What's inside

- [DiSC](disc/) contains the compressor and decoder.
- [Main-table configurations](configs/) set the data splits, window budgets, build seeds and MTGNN settings.
- [Reference results](reference_main_table.csv) give the DiSC errors and CPU construction times reported in the paper.
- The CPU smoke test walks through a small traffic example and a small gridded example.

## 🧩 How DiSC works

1. **DARE** refines the initial location groups. It accepts a split paired with a merge when the exchange better preserves future changes in both halves of the training period.
2. **CARE** encodes each pair of split groups in shared and difference coordinates so their common history can be stored once.
3. The target correction retains each group's observed mean future at the selected forecast times. Decoding restores these targets exactly.

## 🚀 Getting started

Use Python 3.10 and Git. From the repository root, run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m disc upstream
python -m disc smoke
```

The smoke test builds and decodes both toy datasets, trains MTGNN and scores the validation-selected checkpoints. The `upstream` command fetches the pinned STemDist checkout used for clustering and MTGNN. [STemDist repository](https://github.com/kbrother/STemDist/tree/c2e96ea60996e7c1081b9b06e470d17c76b883b2)

For the main-table runs, use an NVIDIA GPU. The reference runs used an A100 with PyTorch 2.1.2 and CUDA 12.1. Install the CUDA wheel before installing the requirements.

```sh
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
```

## 🗂️ Prepare the data

Download the official splits for GBA, GLA, CA, ERA5 and CAMS. Put each dataset's original `train.npz`, `val.npz` and `test.npz` in `official/<dataset>/`, or put the original archive at `official/<dataset>.zip`. DiSC takes channel 0 from these files for the main accuracy runs. The targets are traffic flow, ERA5 10U and CAMS CO. [Official dataset downloads](https://github.com/kbrother/STemDist/tree/c2e96ea60996e7c1081b9b06e470d17c76b883b2#real-world-datasets-which-we-used)

## 🏋️ Run the main table

```sh
python -m disc --device cuda:0 main-table --source official
```

This runs DiSC at **0.5% nominal retention** on all five datasets. Each dataset uses three configured builds and five MTGNN seeds per build. The runner selects each checkpoint by validation RRMSE and then reports official test RMAE and RRMSE. The summary is written to `runs/formal/main_table.csv`, with individual scores in the companion JSON file.

Add `--domain GBA` to run one dataset. The command also measures one CPU build per dataset for the timing row. Those timed builds use one input feature for traffic and six for ERA5 and CAMS. Add `--skip-cpu-cost` to run the accuracy evaluation alone.

## 📦 Build and decode a dataset

To build the GBA training set for build seed 0, run

```sh
python -m disc prepare GBA train --source official/GBA
python -m disc --device cuda:0 build GBA 0
python -m disc decode runs/formal/GBA/b0/build/base.st187 \
  runs/formal/GBA/b0/build/target.st235 --output runs/gba_decoded.pt
```

The decoded file contains `x` for the 12-step histories, `y` for the 12-step targets and `w` for the group populations. Pass `--initial-labels FILE` to `build` to reuse the saved initial groups for a paper build. Use `python -m disc cpu-cost GBA` for a CPU build. Its compact files are in `runs/formal/cpu-cost/GBA/`.

To train and score one model on that build, run

```sh
python -m disc prepare GBA val --source official/GBA
python -m disc train GBA 0 0
python -m disc prepare GBA test --source official/GBA
python -m disc score GBA 0 0
```
