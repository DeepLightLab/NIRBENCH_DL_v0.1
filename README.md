# NIRBENCH-DL v0.1

[NIRBENCH-DL v0.1](https://deeplightlab.github.io/nirbench01/index.html) (live dashboard) benchmarks deep learning models on chemometric regression tasks based on near-infrared (NIR) spectra. It evaluates the out-of-the-box performance, without hyperparameter optimization, of **13 deep learning architectures** designed for NIR analysis against four baselines: the tabular foundation models **TabPFN-3.5**, **TabICLv2** and **Causilo 1.5**, and an optimized **partial least squares (PLS)** reference with jointly selected preprocessing and latent variables. All methods use the same **30 fixed train/test tasks**. The benchmark is intended to show how consistently different architectures generalize across multiple spectral prediction tasks and to help researchers evaluate existing or newly developed models.


## Repository contents

```text
.
├── benchmark.py             # 13 TensorFlow/Keras models
├── benchmark_tabpfn.py      # TabPFN-3.5 regressor
├── benchmark_tabicl.py      # TabICLv2 regressor
├── benchmark_causilo.py     # frozen Causilo 1.5 regressor
├── CAUSILO_BASELINE.md       # checkpoint, protocol and verification
├── requirements-causilo.txt # separate Causilo dependency pins
├── TABICL_BASELINE.md        # TabICLv2 protocol and output details
├── benchmark_newmodel.py    # drop-in evaluator for a new Keras model
├── pls_baseline.py          # preprocessing-aware PLS baseline
├── validate_setup.py        # dataset and source-tree validation
├── models/                  # built-in model definitions
├── models/newmodel/         # drop-in folder for a new model
├── src/data_loading.py      # shared fixed-split loader
├── datasets/                # 30 train/test task folders
├── DATASETS.md              # provenance, task mapping, and data terms
├── DATA_LICENSES.md         # dataset licenses and permissions
├── CHEMHOUSE_PERMISSION.md  # written permission for tasks 2 and 11
├── MODEL_REFERENCES.md      # architecture citations
├── requirements.txt
└── environment.yml
```

## Benchmark mechanics

The test files are held out from all model selection.

### Deep learning models

1. Read the stored training and test partitions.
2. Within each of five shuffled training-only folds, fit feature and target `StandardScaler` objects on the fold-training rows.
3. Train a fresh model for at most 600 epochs with early stopping and record the epoch with the lowest validation loss.
4. Select the rounded median of the five best epochs.
5. Refit ten fresh models on the complete training partition for that fixed epoch count, using seeds 12345–12354.
6. Predict the untouched test partition and report the mean and sample standard deviation of RMSE and R². Metrics are returned to the original target units.

The source architectures retain their benchmark-specific optimizer and learning-rate settings. Test labels never set the epoch count, scaler parameters, or model parameters.

### TabPFN-3.5

TabPFN is pretrained, so it has no epoch-selection phase. Feature and target scalers are fitted on the complete training partition. Ten fits use the complete training data as context and vary the TabPFN ensemble seed (12345–12354). The test partition is used only for prediction and scoring. The standard TabPFN-3.5 checkpoint is selected explicitly so a future package default cannot silently change the model.

### TabICLv2

TabICLv2 is also pretrained and uses the same fixed partitions, training-only feature and target standardization, and ten seeds (12345–12354) as TabPFN. Each run uses the complete training partition as context for the frozen regression model, with no cross-validation, fine-tuning or epoch selection.

The baseline uses the pinned `tabicl-regressor-v2-20260212.ckpt` checkpoint and eight ensemble members per seed. Ensemble members are processed one at a time to limit memory use, without reducing the ensemble size. Predictions use the distribution mean and are returned to the target's original units. Reported metrics are the mean and sample standard deviation of held-out RMSE and R² over the ten seeds. In-context training metrics are left empty because the training labels are already available to the model.

### Causilo 1.5

Causilo is evaluated using package 1.5.1, the pinned official 1.5 regression
checkpoint, eight ensemble members and the complete training context. Like
the other foundation baselines, it uses training-only external feature and
target standardization and ten seeds (12345–12354), without CV, fine-tuning,
epoch selection or benchmark-specific HPO. Predictions use the distribution
mean and are returned to original target units. See
[CAUSILO_BASELINE.md](CAUSILO_BASELINE.md) for the full settings and checkpoint
fingerprints.

### PLS

Five-fold cross-validation on the training partition jointly selects:

- one of nine spectral preprocessing choices: raw, SNV, MSC, Savitzky–Golay first or second derivative, and the four SNV/MSC plus derivative combinations;
- 1–20 latent variables, subject to fold size and feature count.

Learned preprocessing state, including the MSC reference, is estimated inside each fold. The selected pair is refitted once on the complete training partition and evaluated on the test partition.

## Installation

Python 3.13 is the reference environment. GPU acceleration is recommended for the deep learning and foundation-model runs.

### Conda

```bash
conda env create -f environment.yml
conda activate nirbench-dl-v01
```

### `venv`

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch and TensorFlow wheels are platform and CUDA dependent. If the pinned GPU wheels do not match your system, install the appropriate PyTorch and TensorFlow builds first, then install the remaining packages.

For the TabICLv2 baseline, install the benchmarked package version:

```bash
python -m pip install tabicl==2.2.0
```

## Obtain the TabPFN-3.5 weights

The checkpoint is deliberately excluded because it has its own Prior Labs license. Install `tabpfn`, sign in to Prior Labs, and accept the TabPFN-3.5 model terms when prompted on first use. The standard checkpoint is named `tabpfn-v3.5-20260909.safetensors` and is normally stored in the TabPFN cache.

You may also pass its location explicitly:

```bash
python benchmark_tabpfn.py \
  --model-path /path/to/tabpfn-v3.5-20260909.safetensors \
  --device cuda
```

See the [official TabPFN installation instructions](https://github.com/PriorLabs/TabPFN#installation--setup) and the [TabPFN-3.5 model license](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE). The weights permit research and limited internal evaluation and are not covered by this repository's Apache License 2.0.

## Obtain the TabICLv2 weights

The benchmark downloads `tabicl-regressor-v2-20260212.ckpt` from the [official TabICL checkpoint repository](https://huggingface.co/jingang/TabICL) on first use and reuses the cached file thereafter. The model weights are not bundled with NIRBENCH. To obtain the checkpoint before running the benchmark:

```bash
python benchmark_tabicl.py --download-only
```

Alternatively, provide an existing checkpoint using `--model-path`. Use `--offline` to require cached or explicitly supplied weights. The benchmark records the checkpoint's SHA-256 hash together with its package version and inference settings. See the [TabICL regressor documentation](https://tabicl.readthedocs.io/en/latest/api.html#tabicl.TabICLRegressor) for the upstream implementation and parameters.

## Validate the clean checkout

First recreate the three source-download datasets (tasks 4, 12, and 14) by following the Python commands in the footnote in [DATASETS.md](DATASETS.md). Then run:

```bash
python validate_setup.py
```

The validator checks the 30 expected task directories, all 60 fixed split files, target dimensionality, train/test feature alignment, finite loaded values, model source files, and the recorded SHA-256 manifest.

## Run the benchmark

Run commands from the repository root.

### All 13 deep learning architectures on all datasets

```bash
python benchmark.py --model all
```

### One architecture or selected datasets

```bash
python benchmark.py --model deepspectra
python benchmark.py --model spectranet32 --dataset 1-Wheat_kernels_protein
python benchmark.py --model ipa --dataset 1-Wheat_kernels_protein 22-Mango_S1_dm
```

Model keys are:

```text
1dcnn_1l_3, 1dcnn_1n_3, 1dcnn_3_1, deepspectra, ipa,
1dinceptionresnet, markspectra, residualspectra, scnet,
spectraformer, spectratr, spectranet32, spectranet53
```

### Test your own models

You can implement your own DL architecture in Keras and evaluate it on this benchmark without editing `benchmark.py`. Copy your Python file into `models/newmodel/` and use the included models as structural examples. The builder must accept the number of spectral features as its first positional argument and return an uncompiled Keras model with input shape `(spectral_features, 1)` and one continuous output.

An example (simplest model file defines `build_model`):

```python
# models/newmodel/MyModel.py
from tensorflow import keras
from tensorflow.keras import layers

def build_model(input_vector_dimension):
    inputs = keras.Input(shape=(input_vector_dimension, 1))
    x = layers.Conv1D(16, 9, activation="relu")(inputs)
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(1)(x)
    return keras.Model(inputs, outputs)
```

If it is the only Python file in `models/newmodel/`, run it on all datasets with:

```bash
python benchmark_newmodel.py
```

Use `--model-file` when the folder contains several models, `--builder` when the factory has another name, and `--name` to control the results folder and leaderboard label:

```bash
python benchmark_newmodel.py \
  --model-file MyModel.py \
  --builder build_my_model \
  --name MyModel
```

A quick single-dataset run is available through the same filter:

```bash
python benchmark_newmodel.py \
  --model-file MyModel.py \
  --dataset 1-Wheat_kernels_protein
```

The launcher applies the standard external-model protocol centrally: feature and target standardization, Adam at `1e-3`, MSE loss, five-fold epoch selection, ten seeded full-training fits, test scoring, and compatible outputs under `results/<name>/`. List the available drop-in files with `python benchmark_newmodel.py --list`.

To resume and skip datasets that already have complete outputs:

```bash
# Linux/macOS
NIRBENCH_RESUME=1 python benchmark.py --model all

# Windows PowerShell
$env:NIRBENCH_RESUME="1"
python benchmark.py --model all
```

### TabPFN-3.5 on all datasets

```bash
python benchmark_tabpfn.py --device cuda
```

The command displays dataset and run progress bars. Add `--overwrite` to replace complete saved runs, or use `--dataset ...` for a subset.

### TabICLv2 on all datasets

```bash
python benchmark_tabicl.py --device cuda
```

Use `--device cpu` for CPU inference. To select datasets by task ID or folder name:

```bash
python benchmark_tabicl.py --dataset 1 3 13 --device cuda
```

Completed seeds are checked and reused when the same command is run again. Changed configurations require a separate `--results-dir` so incompatible results are not combined. The current runner uses POSIX directory locking and should be run on Linux, macOS or WSL. See [TABICL_BASELINE.md](TABICL_BASELINE.md) for the complete protocol and available options.

### Causilo 1.5 on all datasets

Install the separate tested dependency set in a clean environment:

```bash
python -m pip install -r requirements-causilo.txt
python benchmark_causilo.py --download-only
```

Causilo was evaluated with PyTorch 2.15.0; the original baseline requirements
retain PyTorch 2.12.0. Use separate environments rather than installing both
sets together. Prepare the data as above and perform the synthetic warm-up
in [CAUSILO_BASELINE.md](CAUSILO_BASELINE.md) before collecting measured runs.

```bash
python benchmark_causilo.py --device cuda --offline
python scripts/verify_causilo_results.py
```

Use `--dataset 1 3 13` to select tasks or `--device cpu` with a separate
`--results-dir` for CPU evaluation. Completed seeds are checked and reused
when rerunning the same command. On synchronized filesystems, the optional
`python scripts/run_causilo_resumable.py --device cuda --offline` launcher
retries temporary output-file locks without changing the scientific protocol.

### Optimized PLS on all datasets

```bash
python pls_baseline.py
```

For a quick end-to-end check:

```bash
python pls_baseline.py --dataset 1-Wheat_kernels_protein --max-lv 3
```

## Outputs

Deep learning, TabPFN, TabICL and Causilo outputs are written below `results/<model>/`:

- `<model>_summary.csv`: one row per completed dataset;
- `<dataset>_metrics.csv`: mean and standard deviation of repeated-run metrics;
- `<dataset>_preds.csv`: measured and predicted values;
- `<dataset>_plot.png`: prediction or training diagnostic plot;
- TabPFN, TabICL and Causilo additionally write `<dataset>_runs.csv` and `<dataset>_protocol.json`.

TabICLv2 uses `results/TabICLv2/` and also saves `<dataset>_predictions.npz` with all ten seeds' predictions, a global `protocol.json`, and per-seed completion records under `runs/`. Its `<dataset>_preds.csv` and plot represent the last seed, while the metric tables summarize all ten seeds.

The PLS command writes `pls_baseline_benchmark.csv` and `pls_preprocessing_search.csv`.

Causilo uses `results/Causilo15/` with the same aggregate, per-seed and all-seed prediction files. Its verifier independently recomputes metrics from saved predictions and checks checkpoint, code, loader and input fingerprints. Prior baseline inputs and test targets are also compared when their saved outputs are available.

## Reproducibility and interpretation

- Stored train/test partitions are reused by every method.
- Scaling and preprocessing parameters are learned from training data only.
- RMSE is task-specific and remains in the original target units; do not average raw RMSE across tasks with different units.
- The cross-task general score ranks models by RMSE within each dataset, maps ranks to 0–100, and averages across shared datasets.
- Timed workloads differ by method and are recorded in the output schema. Foundation-model timing includes context preparation and test prediction; initial checkpoint download is excluded. Runtime comparisons should account for the workload and software settings used by each method.
- Some task configurations share source samples, instruments, or targets. They are benchmark tasks rather than 30 statistically independent studies.

## Current result snapshot

The completed comparison includes **17 methods** on **30 tasks**: 13 DL architectures and four baselines. The highest scores are **Causilo 1.5 (97.08/100)**, **TabPFN-3.5 (86.46/100)**, **TabICLv2 (83.33/100)**, **optimized PLS (82.50/100)**. Lowest-RMSE task counts are Causilo 1.5: 20, TabPFN-3.5: 1, TabICLv2: 2, optimized PLS: 7. The rank score averages all within-task ranks rather than counting only first places; these scores should not be compared directly with earlier 16-method scores. See the [technical report](preliminary_report/benchmark-report.pdf) and [dashboard data snapshot](https://deeplightlab.github.io/nirbench01/data.json) for task-level results.

### Purpose
NIRBENCH curates publicly available datasets as fixed chemometric tasks and provides a common protocol that researchers can use to test deep learning models for NIR and related spectral analysis. It also provides local implementations of several published NIR architectures as starting points. Future versions will add architectures and datasets, as well as a shared hyperparameter-optimization pipeline developed with colleagues from LabCom Aiol (Artificial Intelligence and Optics Laboratory) and the ChemHouse Research Group at UMR ITAP (INRAE).

The current results show that the tabular foundation models Causilo 1.5, TabPFN-3.5 and TabICLv2 achieve higher cross-task rank scores than most NIR-specific deep learning architectures and the optimized PLS baseline. These results support including pretrained tabular models as additional references when evaluating spectral regression architectures. A previous TabPFN version also performed strongly on this type of data in [Reiter et al. (2026)](https://arxiv.org/abs/2605.21544).

## Data, code, and model licenses

The Apache License 2.0 covers the benchmark software authored for this repository. It does not relicense the included scientific datasets, TabPFN, TabICL or Causilo weights, or third-party packages. Dataset provenance and task mappings are in [DATASETS.md](DATASETS.md), and dataset licenses, permissions, redistribution status, and modifications are in [DATA_LICENSES.md](DATA_LICENSES.md). Tasks 2 and 11 are included under written redistribution permission from Jean-Michel Roger / ChemHouse, recorded in [CHEMHOUSE_PERMISSION.md](datasets/CHEMHOUSE_PERMISSION.md); no standard dataset license was specified for them. Architecture references are in [MODEL_REFERENCES.md](MODEL_REFERENCES.md). Users remain responsible for the terms attached to each original dataset and to the TabPFN-3.5, TabICLv2 and Causilo checkpoints.

## Citation

> Passos, D. (2026). *NIRBENCH-DL v0.1* (Version 0.1) [Computer software]. Zenodo. <https://doi.org/10.5281/zenodo.24625774>

Citing NIRBENCH-DL does not replace citing the original sources of the datasets used.

Use [CITATION.cff](CITATION.cff) for machine-readable citation metadata. See [DATASETS.md](DATASETS.md) for the original dataset references and cite the model papers relevant to your use. For TabPFN-3.5, see the [technical report](https://arxiv.org/abs/2609.17895) and the foundational TabPFN paper: Hollmann et al., *Nature* 637, 319–326 (2025), [doi:10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6).

For TabICLv2, cite Qu, Holzmüller, Varoquaux and Le Morvan (2026), *TabICLv2: A better, faster, scalable, and open tabular foundation model*, [arXiv:2602.11139](https://arxiv.org/abs/2602.11139).

For the Causilo baseline, also cite Cho et al. (2026), [Causilo Technical Report](https://arxiv.org/abs/2609.22866).
