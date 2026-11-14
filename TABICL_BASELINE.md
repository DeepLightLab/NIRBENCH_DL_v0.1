# TabICLv2 baseline for NIRBENCH-DL v0.1

`benchmark_tabicl.py` evaluates the pretrained **TabICLv2 regressor** on the
30 fixed NIRBENCH regression tasks. It uses the same dataset loader, external
standardization, seeds and reporting conventions as `benchmark_tabpfn.py`.

## Requirements

Python 3.13 is the reference Python version. Install the pinned dependencies
from the repository root:

```bash
python -m pip install -r requirements.txt
```

The benchmark uses **TabICL 2.2.0**. The runner currently requires POSIX file
locking and can be used on Linux, macOS or WSL. Prepare the dataset partitions
as described in [DATASETS.md](DATASETS.md) before running all 30 tasks.

## Pretrained checkpoint

The regression checkpoint is explicitly fixed to
`tabicl-regressor-v2-20260212.ckpt` from the official
[`jingang/TabICL`](https://huggingface.co/jingang/TabICL) repository.
It is downloaded on first use and cached for subsequent runs. Model weights
are not distributed with NIRBENCH.

To obtain the checkpoint before evaluation:

```bash
python benchmark_tabicl.py --download-only
```

Use `--model-path` to supply an existing checkpoint, or `--offline` to prevent
downloads. The runner records the checkpoint version and SHA-256 hash in its
protocol files.

## Run the benchmark

Run all commands from the repository root. For all 30 tasks using CUDA:

```bash
python benchmark_tabicl.py --device cuda
```

For CPU evaluation, use a separate output directory:

```bash
python benchmark_tabicl.py --device cpu --results-dir results/TabICLv2_CPU
```

Select tasks using their numeric IDs or complete dataset folder names:

```bash
python benchmark_tabicl.py --dataset 1 3 13 --device cuda
python benchmark_tabicl.py --dataset 1-Wheat_kernels_protein --device cuda
```

## Experimental protocol

- **Partitions:** use the original stored training and test partitions and
  the shared `src/data_loading.py` loader. No subsampling or new split is used.
- **Repeated evaluations:** ten runs with seeds **12345–12354**, matching
  the TabPFN baseline. The complete training partition is the context for
  each run; test labels are used only to calculate evaluation metrics.
- **Model selection:** no cross-validation, hyperparameter search,
  fine-tuning or epoch selection. The pretrained weights remain frozen.
- **External preprocessing:** fit input and target `StandardScaler` objects
  on training rows only. TabICL's internal preprocessing remains enabled.
  Predictions are inverse-transformed through the external target scaler
  before scoring in the original target units.
- **Prediction statistic:** use the predicted distribution's **mean**.
- **Metrics:** report held-out RMSE and R², with their mean and sample
  standard deviation across the ten seeds. In-context training metrics are
  omitted because the training targets are already supplied as context.

The fixed inference settings are:

| Setting | Value |
|---|---|
| Ensemble members per seed (`n_estimators`) | 8 |
| Ensemble batch size (`batch_size`) | 1 |
| Feature normalization (`norm_methods`) | `['none', 'power']` |
| Feature permutations (`feat_shuffle_method`) | `latin` |
| Outlier threshold | 4.0 |
| Key/value caching (`kv_cache`) | `False` |
| Automatic mixed precision (`use_amp`) | `auto` |
| Flash Attention 3 (`use_fa3`) | `False` |
| Offloading (`offload_mode`) | `auto` |
| CPU threads (`n_jobs`) | 4 |

An ensemble batch size of one processes the eight members sequentially; it
does not reduce the ensemble size. Automatic precision and offloading depend
on the execution device and available memory. Record the resolved device,
package versions and inference settings when comparing runs.

Wall time covers `fit` and `predict`, including checkpoint loading and
internal preprocessing, with CUDA synchronization when applicable. It
excludes the initial checkpoint download, external scaling, plotting and
writing output files.

Seed standard deviation describes variation across the model's transformed
dataset views on one fixed split. It is not a confidence interval or an
estimate of uncertainty across independent datasets. RMSE remains in each
target's original units and should not be averaged across unrelated targets.

## Outputs and resuming

By default, outputs are written to `results/TabICLv2/`:

- `TabICLv2_summary.csv`: aggregate test metrics for each completed task.
- `<dataset>_metrics.csv`: per-task mean and sample standard deviation,
  using the same columns as the other benchmark runners.
- `<dataset>_runs.csv`: seed IDs, test RMSE, test R² and elapsed time.
- `<dataset>_preds.csv` and `<dataset>_plot.png`: predictions from the
  **last seed**, consistent with the TabPFN runner.
- `<dataset>_predictions.npz`: test targets, seed IDs and predictions from
  **all ten seeds**.
- `protocol.json` and `<dataset>_protocol.json`: checkpoint identity,
  package versions, inference settings and code/input-file fingerprints.
- `runs/<dataset>/seed_<seed>/`: per-seed prediction packets and completion
  records used for resuming.

Run the same command again to resume. Completed seeds are checked and reused
without repeating inference. An interrupted inference with no completed
packet can restart from the same seed; attempts are recorded. A directory
lock prevents concurrent writers from sharing the same output directory.

Changes to the configuration, checkpoint, package versions, script, loader
or dataset files require a separate `--results-dir`. The runner rejects
incompatible saved protocols. It does not automatically alter settings in
response to test scores. Failures are recorded in `failure.json`.

Use `python benchmark_tabicl.py --help` for the complete command-line options.

## References

- Qu, Holzmüller, Varoquaux and Le Morvan (2026), *TabICLv2: A better, faster,
  scalable, and open tabular foundation model*,
  [arXiv:2602.11139](https://arxiv.org/abs/2602.11139).
- [TabICL documentation](https://tabicl.readthedocs.io/en/latest/)
- [Regressor API](https://tabicl.readthedocs.io/en/latest/api.html#tabicl.TabICLRegressor)
- [Upstream regressor implementation](https://github.com/soda-inria/tabicl/blob/main/src/tabicl/_sklearn/regressor.py)
- [Official checkpoints](https://huggingface.co/jingang/TabICL)
