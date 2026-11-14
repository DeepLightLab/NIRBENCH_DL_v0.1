"""Benchmark the pretrained TabICLv2 regressor on the NIRBENCH v0.1 tasks.

Like benchmark_tabpfn.py, use ten full-training-context fits (seeds
12345--12354), train-only StandardScaler transformations and held-out mean
predictions. No CV, fine-tuning, epoch selection or in-context train scores.

python -B benchmark_tabicl.py --background

Documentation: https://tabicl.readthedocs.io/en/latest/api.html#tabicl.TabICLRegressor
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

os.environ.setdefault("MPLCONFIGDIR", "/tmp/nirbench_tabicl_matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/nirbench_tabicl_numba")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLRegressor

from src.data_loading import discover_datasets, load_dataset

ROOT = Path(__file__).resolve().parent
DATASETS_ROOT = ROOT / "datasets"
RESULTS_ROOT = ROOT / "results" / "TabICLv2"
CHECKPOINT = "tabicl-regressor-v2-20260212.ckpt"
REPO_ID = "jingang/TabICL"
BASE_SEED = 12345
DEFAULT_RUNS = 10
SUMMARY_COLUMNS = [
    "dataset_name",
    "train_rmse_mean", "train_rmse_std", "train_R2_mean", "train_R2_std",
    "test_rmse_mean", "test_rmse_std", "test_R2_mean", "test_R2_std",
    "avg_wall_time_s",
]


def dataset_sort_key(name: str) -> tuple[int, str]:
    try:
        return int(name.split("-", 1)[0]), name
    except ValueError:
        return 10**9, name


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    writer(temporary)
    temporary.replace(path)


def save_json(path: Path, payload: dict) -> None:
    atomic(path, lambda p: p.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n"))


def save_npz(path: Path, **arrays) -> None:
    def write(p):
        with p.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
    atomic(path, write)


@contextmanager
def output_lock(root: Path):
    # A second invocation must not race a background writer or repeat its fits.
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".benchmark.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A TabICL benchmark already owns {root}") from exc
        yield


def checkpoint_path(args: argparse.Namespace) -> Path:
    if args.model_path is not None:
        path = args.model_path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint missing: {path}")
        return path
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(REPO_ID, filename=CHECKPOINT, local_files_only=True))
    except FileNotFoundError:
        if args.offline:
            raise FileNotFoundError(
                f"{CHECKPOINT} is not cached. Run once without --offline, or pass --model-path."
            ) from None
    print(f"Downloading the official {CHECKPOINT} from {REPO_ID} ...", flush=True)
    return Path(hf_hub_download(REPO_ID, filename=CHECKPOINT))


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Use --device auto, cpu, cuda, or cuda:N")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch cannot access it")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} is unavailable")
        return f"cuda:{index}"
    return "cpu"


def synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def release_model(device: str) -> None:
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def scale_pair(X_train, X_test, y_train):
    """Match TabPFN's external scaling, fitted exclusively on training rows."""
    xs = StandardScaler().fit(X_train)
    ys = StandardScaler().fit(y_train.reshape(-1, 1))
    return (xs.transform(X_train).astype(np.float32),
            xs.transform(X_test).astype(np.float32),
            ys.transform(y_train.reshape(-1, 1)).ravel().astype(np.float32), ys)


def make_regressor(args, path, seed):
    return TabICLRegressor(
        n_estimators=args.n_estimators, norm_methods=["none", "power"],
        feat_shuffle_method="latin", outlier_threshold=4.0,
        batch_size=args.batch_size, kv_cache=False,
        model_path=str(path), allow_auto_download=False, checkpoint_version=CHECKPOINT,
        device=args.resolved_device, use_amp=args.use_amp, use_fa3=False,
        offload_mode=args.offload_mode, disk_offload_dir=str(args.results_dir / "offload"),
        random_state=seed, n_jobs=args.n_jobs, verbose=args.verbose,
    )


def predict_original(model, X, scaler):
    # TabICL inverses its INTERNAL y scaler. Its output is still in the units
    # passed to fit(), so invert our EXTERNAL benchmark scaler exactly once.
    pred = np.asarray(model.predict(X, output_type="mean"), dtype=np.float64)
    if pred.shape != (len(X),):
        raise ValueError(f"Unexpected prediction shape {pred.shape}; expected {(len(X),)}")
    pred = scaler.inverse_transform(pred[:, None]).ravel()
    if not np.isfinite(pred).all():
        raise ValueError("TabICL returned non-finite predictions")
    return pred


def scores(y, pred):
    return float(np.sqrt(mean_squared_error(y, pred))), float(r2_score(y, pred))


def protocol(args, model_path):
    return {
        "model": "TabICLRegressor", "weights_version": "TabICLv2",
        "checkpoint_version": CHECKPOINT, "checkpoint": str(model_path.resolve()),
        "checkpoint_sha256": sha256(model_path),
        "packages": {p: version(p) for p in ("tabicl", "torch", "numpy", "pandas", "scikit-learn")},
        "device": args.resolved_device,
        "device_name": torch.cuda.get_device_name(args.resolved_device) if args.resolved_device.startswith("cuda") else "CPU",
        "n_estimators": args.n_estimators, "batch_size": args.batch_size,
        "norm_methods": ["none", "power"], "feat_shuffle_method": "latin", "outlier_threshold": 4.0,
        "kv_cache": False, "use_amp": args.use_amp, "use_fa3": False,
        "offload_mode": args.offload_mode, "n_jobs": args.n_jobs,
        "runs": args.runs, "base_seed": BASE_SEED, "validation": "none",
        "target_prediction": "mean", "scaling": "StandardScaler fit on the full training split",
        "timing": "fit and predict, including checkpoint load; excludes download, external scaling, plots and saving; CUDA synchronized",
        "train_metrics": "not reported: training rows and their labels are in the prediction context",
        "prediction_file": "last seed, not a cross-seed prediction ensemble",
        "script_sha256": sha256(Path(__file__)),
        "loader_sha256": sha256(ROOT / "src/data_loading.py"),
    }


def run_dataset(name, config, args, model_path, common_protocol):
    root = args.results_dir
    stem = root / name
    own_protocol = {
        **common_protocol,
        "dataset_files_sha256": {str(p.relative_to(ROOT)): sha256(p)
                                 for p in config[name].train_files + config[name].test_files},
    }
    protocol_file = root / f"{name}_protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != own_protocol:
        raise RuntimeError(f"{name}: saved protocol or data differ. Use a separate --results-dir.")
    X_train, y_train, X_test, y_test, _ = load_dataset(name, dataset_config=config, datasets_root=DATASETS_ROOT)
    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float64)
    y_test = np.asarray(y_test, dtype=np.float64)
    if y_train.ndim != 1 or y_test.ndim != 1:
        raise ValueError(f"{name}: only single-target regression is supported")
    if len(y_train) < 2 or len(y_test) < 2:
        raise ValueError(f"{name}: insufficient samples for fitting or test R2")
    if not all(np.isfinite(a).all() for a in (X_train, X_test, y_train, y_test)):
        raise ValueError(f"{name}: non-finite data")
    if not protocol_file.exists():
        save_json(protocol_file, own_protocol)
    X_fit, X_query, y_fit, y_scaler = scale_pair(X_train, X_test, y_train)
    packet_root = root / "runs" / name
    print(f"{name}: train={X_train.shape}, test={X_test.shape}", flush=True)
    run_rows, predictions = [], []
    for run in range(args.runs):
        seed = BASE_SEED + run
        folder = packet_root / f"seed_{seed}"
        marker = folder / "COMPLETE.json"
        save_json(root / "progress.json", {"status": "running", "dataset": name,
                  "run": run + 1, "runs": args.runs, "seed": seed, "pid": os.getpid(), "time_ns": time.time_ns()})
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved["protocol_sha256"] != sha256(protocol_file):
                raise RuntimeError(f"{folder}: protocol mismatch")
            if saved["predictions_sha256"] != sha256(folder / "predictions.npz"):
                raise RuntimeError(f"{folder}: predictions changed")
            with np.load(folder / "predictions.npz") as z:
                np.testing.assert_array_equal(z["y_true"], y_test)
                pred = z["y_pred"].copy()
            rmse, r2 = scores(y_test, pred)
            np.testing.assert_allclose([rmse, r2], [saved["test_rmse"], saved["test_R2"]], atol=1e-12, rtol=1e-12)
            print(f"  seed {seed}: complete, skipping", flush=True)
        else:
            # Preserve attempt history if a process died during unsaved inference.
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "attempts.jsonl").open("a") as stream:
                stream.write(json.dumps({"pid": os.getpid(), "time_ns": time.time_ns()}) + "\n")
            model = make_regressor(args, model_path, seed)
            synchronize(args.resolved_device)
            start = time.perf_counter()
            model.fit(X_fit, y_fit)
            pred = predict_original(model, X_query, y_scaler)
            synchronize(args.resolved_device)
            elapsed = time.perf_counter() - start
            rmse, r2 = scores(y_test, pred)
            save_npz(folder / "predictions.npz", y_true=y_test, y_pred=pred)
            saved = {"run": run + 1, "seed": seed, "test_rmse": rmse, "test_R2": r2,
                     "wall_time_s": elapsed, "protocol_sha256": sha256(protocol_file),
                     "predictions_sha256": sha256(folder / "predictions.npz"),
                     "time_ns": time.time_ns()}
            save_json(marker, saved)
            print(f"  seed {seed}: RMSE={rmse:.6g}, R2={r2:.6g}, {elapsed:.1f}s", flush=True)
            del model
            release_model(args.resolved_device)
        run_rows.append({k: saved[k] for k in ("run", "seed", "test_rmse", "test_R2", "wall_time_s")})
        predictions.append(pred)
    frame = pd.DataFrame(run_rows)
    row = dict.fromkeys(SUMMARY_COLUMNS, np.nan)
    row.update(dataset_name=name, test_rmse_mean=float(frame.test_rmse.mean()),
               test_rmse_std=float(frame.test_rmse.std(ddof=1)), test_R2_mean=float(frame.test_R2.mean()),
               test_R2_std=float(frame.test_R2.std(ddof=1)), avg_wall_time_s=float(frame.wall_time_s.mean()))
    atomic(Path(f"{stem}_runs.csv"), lambda p: frame.to_csv(p, index=False))
    atomic(Path(f"{stem}_preds.csv"), lambda p: pd.DataFrame({"split": "test", "y_true": y_test,
                                                       "y_pred": predictions[-1]}).to_csv(p, index=False))
    save_npz(Path(f"{stem}_predictions.npz"), y_true=y_test, y_pred=np.asarray(predictions),
             seeds=np.arange(BASE_SEED, BASE_SEED + args.runs))
    fig, ax = plt.subplots(figsize=(5, 5))
    lo = float(min(y_test.min(), predictions[-1].min()))
    hi = float(max(y_test.max(), predictions[-1].max()))
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
    ax.scatter(y_test, predictions[-1], facecolors="none", edgecolors="tab:red", s=35)
    ax.set(xlabel="Measured", ylabel="Predicted", title=f"TabICLv2 - {name}")
    ax.text(.03, .97, f"Last seed: {BASE_SEED + args.runs - 1}\nTest R² = {run_rows[-1]['test_R2']:.3f}\n"
            f"Test RMSE = {run_rows[-1]['test_rmse']:.3f}", transform=ax.transAxes, va="top")
    fig.tight_layout()
    atomic(Path(f"{stem}_plot.png"), lambda p: fig.savefig(p, format="png", dpi=150))
    plt.close(fig)
    atomic(Path(f"{stem}_metrics.csv"), lambda p: pd.DataFrame([row], columns=SUMMARY_COLUMNS).to_csv(p, index=False))
    return row


def select_datasets(config, requested, parser):
    names = sorted(config, key=dataset_sort_key)
    if requested:
        selected = set()
        for token in requested:
            matches = [n for n in names if n == token or n.split("-", 1)[0] == token]
            if len(matches) != 1:
                parser.error(f"Unknown or ambiguous dataset: {token}")
            selected.add(matches[0])
        names = [n for n in names if n in selected]
    if not names:
        parser.error("No compatible datasets found")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", nargs="+", help="Folder names or task IDs; default: all datasets")
    parser.add_argument("--model-path", type=Path, help="Existing local TabICLv2 regression checkpoint")
    parser.add_argument("--device", default="auto", help="auto (CUDA if available), cpu, or cuda:N")
    parser.add_argument("--n-estimators", type=int, default=8, help="Ensemble members per seed (default: 8)")
    parser.add_argument("--batch-size", type=int, default=1, help="Ensemble members processed together (default: 1)")
    parser.add_argument("--n-jobs", type=int, default=4, help="PyTorch CPU threads (default: 4)")
    parser.add_argument("--use-amp", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--offload-mode", choices=["auto", "gpu", "cpu", "disk"], default="auto")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--offline", action="store_true", help="Require an existing checkpoint; never download")
    parser.add_argument("--download-only", action="store_true", help="Download/locate the pinned checkpoint and exit")
    parser.add_argument("--background", action="store_true", help="Detach; write benchmark.log and process.json")
    parser.add_argument("--verbose", action="store_true", help="Show TabICL inference details")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2 to report seed SD")
    if min(args.n_estimators, args.batch_size, args.n_jobs) < 1:
        parser.error("--n-estimators, --batch-size and --n-jobs must be positive")
    args.use_amp = {"auto": "auto", "true": True, "false": False}[args.use_amp]
    args.results_dir = args.results_dir.expanduser().resolve()
    if args.background:
        # Hold the output lock in this process first; the child acquires it
        # after launch. An existing producer is detected before spawning.
        with output_lock(args.results_dir):
            command = [sys.executable, "-B", str(Path(__file__).resolve()),
                       *[a for a in sys.argv[1:] if a != "--background"]]
            with (args.results_dir / "benchmark.log").open("a", buffering=1) as log:
                child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            save_json(args.results_dir / "process.json", {"pid": child.pid, "command": command,
                      "log": str(args.results_dir / "benchmark.log"), "time_ns": time.time_ns()})
        print(f"Started PID {child.pid}; log: {args.results_dir / 'benchmark.log'}", flush=True)
        return
    with output_lock(args.results_dir):
        config = discover_datasets(DATASETS_ROOT)
        names = select_datasets(config, args.dataset, parser)
        path = checkpoint_path(args)
        if args.download_only:
            print(f"Checkpoint: {path}\nSHA256: {sha256(path)}", flush=True)
            return
        args.resolved_device = resolve_device(args.device)
        torch.set_num_threads(args.n_jobs)
        common = protocol(args, path)
        global_path = args.results_dir / "protocol.json"
        if global_path.exists() and json.loads(global_path.read_text()) != common:
            raise RuntimeError("Existing results use a different protocol. Use a separate --results-dir.")
        save_json(global_path, common)
        summary_path = args.results_dir / "TabICLv2_summary.csv"
        existing = {}
        if summary_path.exists():
            existing = {r["dataset_name"]: r for r in pd.read_csv(summary_path).to_dict("records")}
        try:
            for name in names:
                existing[name] = run_dataset(name, config, args, path, common)
                rows = [existing[n] for n in sorted(existing, key=dataset_sort_key)]
                atomic(summary_path, lambda p: pd.DataFrame(rows, columns=SUMMARY_COLUMNS).to_csv(p, index=False))
                print(f"Saved {name}; {len(existing)} datasets in {summary_path}", flush=True)
            save_json(args.results_dir / "progress.json", {"status": "complete", "datasets": names,
                      "completed_datasets": sorted(existing, key=dataset_sort_key), "runs": args.runs,
                      "pid": os.getpid(), "time_ns": time.time_ns()})
        except BaseException as exc:
            save_json(args.results_dir / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc(),
                      "time_ns": time.time_ns(), "pid": os.getpid()})
            raise


if __name__ == "__main__":
    main()
