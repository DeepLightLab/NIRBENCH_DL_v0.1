# Causilo 1.5 baseline for NIRBENCH-DL v0.1

`benchmark_causilo.py` evaluates the frozen Causilo 1.5 regressor on all
30 stored NIRBENCH tasks. It follows the TabPFN and TabICL protocol: the
same partitions and shared loader, full training context, training-only
external standardization, and ten seeds (12345–12354).

## Installation and weights

Use Python 3.13 and install the tested dependencies from the repository root:

```bash
python -m pip install -r requirements-causilo.txt
```

The tested package is **Causilo 1.5.1**, with **PyTorch 2.15.0**. If another
baseline requires a different PyTorch version, use separate environments
rather than replacing its dependencies. The runner's output lock requires
POSIX file locking (Linux, macOS or WSL).

Prepare all dataset partitions following `DATASETS.md` in the public benchmark
repository. The checkpoint is downloaded separately; it is not distributed
with NIRBENCH. The runner pins:

- Model repository: [`nums-ai/causilo-1.5`](https://huggingface.co/nums-ai/causilo-1.5).
- Revision: `4ca2275bae85014a19422e8c18fcf8f24c5c14e1`.
- Weights: `regressor/model.safetensors`, SHA-256
  `0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be`.
- Configuration: `regressor/config.json`, SHA-256
  `489670f1c479fa4aa49e77cf1080ae9f8899cad1ecf9dac3215dca77f243da97`.

The code and model weights have separate license terms; consult the
[official repository](https://github.com/nums-ai/causilo) and model card.

Download and verify both pinned files before timing:

```bash
python benchmark_causilo.py --download-only
```

The reported benchmark also used a preliminary synthetic fit and prediction
to complete the initial download and exercise GPU inference. This warm-up
used no benchmark samples and is excluded from all benchmark times:

```python
import numpy as np
from causilo import CausiloRegressor

rng = np.random.default_rng(12345)
X = rng.normal(size=(32, 8)).astype(np.float32)
y = (X[:, 0] + 0.3 * X[:, 1]).astype(np.float64)
model = CausiloRegressor(model_version="1.5", n_estimators=8,
                        random_state=12345, device="cuda")
model.fit(X, y)
model.predict(X[:4], output_type="mean")
```

## Run

From the repository root:

```bash
# All 30 tasks and ten seeds on CUDA, using cached weights
python benchmark_causilo.py --device cuda --offline

# Selected tasks
python benchmark_causilo.py --dataset 1 3 13 --device cuda --offline

# CPU evaluation uses a separate output directory
python benchmark_causilo.py --device cpu --results-dir results/Causilo15_CPU
```

`--model-path` accepts the official weights file or its containing directory;
`config.json` must be beside the weights. Both checksums are checked before
inference. `--background` detaches the run and writes a benchmark log and
process record. Repeating the same command resumes completed seeds after
checking their protocol and prediction hashes.

## Fixed evaluation protocol

- Use the complete stored training and test partitions, without subsampling.
- Fit separate external feature and target `StandardScaler` objects on
  training rows only. Keep Causilo's internal preprocessing enabled.
- Use `CausiloRegressor(model_version="1.5", n_estimators=8,
  max_context=None, use_kv_cache=False, retain_preprocessing=True)`.
- Run ten fresh estimators with `random_state=12345` through `12354`.
  The pretrained weights remain frozen; no CV, fine-tuning, epoch selection
  or hyperparameter search is performed.
- Use `predict(..., output_type="mean")`; invert the external target scaler
  exactly once before scoring in original target units.
- Keep the package's default internal feature views and regression ensemble
  aggregation. The runner does not implement a custom mean across members.
- Use four PyTorch CPU threads. Device-dependent precision and execution
  batching remain controlled by Causilo; automatic batching does not reduce
  the requested context or ensemble size.
- Report test RMSE and R² means and sample SDs over the ten seeds. Do not
  report in-context training metrics because their labels supplied context.
- Time `fit` and test `predict`, including cached checkpoint loading,
  checkpoint validation and internal preprocessing, with CUDA synchronization.
  Exclude the first download, synthetic warm-up, external scaling, plots
  and writing outputs.

## Outputs and verification

Default outputs are in `results/Causilo15/`:

- `Causilo15_summary.csv` and `<dataset>_metrics.csv`: aggregate metrics.
- `<dataset>_runs.csv`: every seed's test metrics and measured wall time.
- `<dataset>_predictions.npz`: all ten prediction vectors, targets and seeds.
- `<dataset>_preds.csv` and `<dataset>_plot.png`: the last seed, matching
  the existing baseline reporting convention.
- `protocol.json` and `<dataset>_protocol.json`: checkpoint, software,
  settings, code and input-file fingerprints.
- `runs/<dataset>/seed_<seed>/`: resumable prediction and completion packets.

Changes to code, data, package versions, checkpoint or configuration require
a separate results directory. Saved seeds are never silently mixed across
different protocols.

After all tasks finish:

```bash
python scripts/verify_causilo_results.py
```

Verification independently recomputes all metrics from saved predictions and
checks seed IDs and checkpoint/code/data hashes. When archived baseline
outputs are available it also checks input-file identity against TabICL and
test-target identity against TabPFN. Add `--require-prior-baselines` to require
those cross-baseline checks on all 30 tasks, as in the reported benchmark. The dashboard is maintained in the separate lab website repository. Its
`build_data.py --benchmark-root BENCHMARK_REPOSITORY` command exports from a
checkout containing the datasets and saved results. The dashboard withholds
Causilo results until all
300 evaluations pass verification. Its rank score then uses all 17 methods
on the same 30 tasks, with equal task weights and average ranks for ties.
It must not be compared directly with scores from the earlier 16-method set.
Seed SDs describe variability on fixed splits, not confidence intervals on
new datasets. Recorded runtime is not a controlled speed comparison with
older baseline runs made under different software versions.

## References

- [Causilo repository and regressor API](https://github.com/nums-ai/causilo).
- [Inference protocol](https://github.com/nums-ai/causilo/blob/main/docs/inference.md).
- [Checkpoint details](https://github.com/nums-ai/causilo/blob/main/docs/checkpoints.md).
- Cho et al. (2026), [Causilo Technical Report](https://arxiv.org/abs/2609.22866).

## File-lock recovery

On synchronized filesystems, the optional launcher `python scripts/run_causilo_resumable.py --device cuda --offline` retries temporary output-write and rename locks. It calls the unchanged benchmark runner and reuses verified completed seed packets; model, preprocessing and timing settings are unchanged. The reported run resumed after an output-file lock at task 27. `recovery_io.json` records the I/O wrapper fingerprint.
