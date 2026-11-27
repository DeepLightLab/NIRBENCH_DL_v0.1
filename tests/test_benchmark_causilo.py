"""Protocol checks using a tiny deterministic stand-in, without model downloads."""
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import benchmark_causilo as bench
from src.data_loading import DatasetFiles


class CausiloBenchmarkTests(unittest.TestCase):
    def test_scaling_uses_training_rows_and_inverts_predictions_once(self):
        x = np.array([[0.0], [2.0]], dtype=np.float32)
        y = np.array([10.0, 14.0])
        fit, query, target, scaler = bench.scale_pair(x, np.array([[101.0]]), y)
        np.testing.assert_array_equal(fit[:, 0], [-1, 1])
        np.testing.assert_array_equal(query[:, 0], [100])
        np.testing.assert_array_equal(target, [-1, 1])
        class Model:
            def predict(self, data, output_type):
                self.output_type = output_type
                return np.zeros(len(data))
        model = Model()
        np.testing.assert_array_equal(bench.predict_original(model, query, scaler), [12])
        self.assertEqual(model.output_type, "mean")

    def test_saved_seeds_resume_without_inference_and_reject_changed_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train, test = root / "data_train.csv", root / "data_test.csv"
            train.write_text("100,101,target\n0,1,10\n2,3,14\n")
            test.write_text("100,101,target\n100,101,12\n102,103,16\n")
            config = {"1-demo": DatasetFiles([train], [test])}
            args = SimpleNamespace(results_dir=root / "results", runs=2, resolved_device="cpu")
            calls = []
            class Model:
                def __init__(self, seed): self.seed = seed
                def fit(self, x, y):
                    np.testing.assert_array_equal(x, [[-1, -1], [1, 1]])
                    np.testing.assert_array_equal(y, [-1, 1])
                    calls.append((self.seed, len(x)))
                def predict(self, x, output_type):
                    self.output_type = output_type
                    return np.zeros(len(x))
            with patch.object(bench, "ROOT", root), patch.object(bench, "DATASETS_ROOT", root), \
                 patch.object(bench, "make_regressor", side_effect=lambda a, p, s: Model(s)):
                protocol = {"runs": 2, "base_seed": bench.BASE_SEED, "test": "stand-in"}
                first = bench.run_dataset("1-demo", config, args, root / "unused.ckpt", protocol)
                second = bench.run_dataset("1-demo", config, args, root / "unused.ckpt", protocol)
                self.assertEqual(calls, [(12345, 2), (12346, 2)])
                self.assertAlmostEqual(first["test_rmse_mean"], np.sqrt(8))
                self.assertAlmostEqual(second["test_rmse_mean"], first["test_rmse_mean"])
                self.assertEqual(first["test_rmse_std"], 0)
                self.assertTrue(np.isnan(first["train_rmse_mean"]))
                with np.load(args.results_dir / "1-demo_predictions.npz") as z:
                    np.testing.assert_array_equal(z["seeds"], [12345, 12346])
                    np.testing.assert_array_equal(z["y_pred"], [[12, 12], [12, 12]])
                with self.assertRaisesRegex(RuntimeError, "saved protocol or data differ"):
                    bench.run_dataset("1-demo", config, args, root / "unused.ckpt", {**protocol, "runs": 3})
                # Changing held-out labels must invalidate the saved dataset,
                # rather than silently reporting the previous predictions.
                test.write_text(test.read_text().replace("103,16", "103,17"))
                with self.assertRaisesRegex(RuntimeError, "saved protocol or data differ"):
                    bench.run_dataset("1-demo", config, args, root / "unused.ckpt", protocol)

    def test_pinned_regressor_keeps_full_context_and_default_ensemble(self):
        args = SimpleNamespace(n_estimators=8, resolved_device="cpu")
        path = Path("checkpoints/regressor/model.safetensors")
        with patch.object(bench, "CausiloRegressor") as regressor:
            bench.make_regressor(args, path, 12345)
        options = regressor.call_args.kwargs
        self.assertEqual(options["model_version"], "1.5")
        self.assertEqual(options["n_estimators"], 8)
        self.assertIsNone(options["max_context"])
        self.assertFalse(options["use_kv_cache"])
        self.assertTrue(options["retain_preprocessing"])
        self.assertEqual(options["random_state"], 12345)
        self.assertEqual(options["checkpoint_path"], str(path))


if __name__ == "__main__":
    unittest.main()
