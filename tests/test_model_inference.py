"""推理包测试：权重加载、输出范围、确定性、缺失文件的错误处理。"""
import unittest
from pathlib import Path

import numpy as np

from inference import ModelLoader, build_feature_array, build_features

MODEL_DIR = Path(__file__).resolve().parents[1] / "model_files"


class TestModelLoading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = ModelLoader(MODEL_DIR)
        cls.loader.load()

    def test_three_ensemble_members_loaded(self):
        self.assertEqual(len(self.loader.models), 3)

    def test_scaler_loaded_with_59_features(self):
        self.assertIsNotNone(self.loader.scaler)
        self.assertEqual(len(self.loader.scaler.mean_), 59)

    def test_model_input_dimension_is_59(self):
        gate = self.loader.models[0].gate
        self.assertEqual(gate[1].weight.shape[0], 59)

    def test_prediction_within_unit_interval(self):
        feats = build_features(
            {"medical": 86000.0, "nursing": 18000.0, "solace": 50000.0},
            liability_ratio=0.0,
            injury_grade=8,
            has_compulsory_insurance=1,
            has_commercial_insurance=1,
            insurance_coverage="both",
        )
        arr = self.loader.scaler.transform(build_feature_array(feats))
        pred = self.loader.predict(arr)
        self.assertIsInstance(pred, float)
        self.assertGreaterEqual(pred, 0.0)
        self.assertLessEqual(pred, 1.0)

    def test_prediction_is_deterministic(self):
        feats = build_features({"medical": 50000.0}, injury_grade=6)
        arr = self.loader.scaler.transform(build_feature_array(feats))
        first = self.loader.predict(arr)
        second = self.loader.predict(arr)
        self.assertEqual(first, second)

    def test_different_inputs_give_different_outputs(self):
        low = build_features({"medical": 1000.0})
        high = build_features({"medical": 900000.0}, injury_grade=2, liability_ratio=1.0)
        a = self.loader.predict(self.loader.scaler.transform(build_feature_array(low)))
        b = self.loader.predict(self.loader.scaler.transform(build_feature_array(high)))
        self.assertNotAlmostEqual(a, b, places=6)

    def test_load_is_idempotent(self):
        before = len(self.loader.models)
        self.loader.load()
        self.assertEqual(len(self.loader.models), before)


class TestModelLoaderErrors(unittest.TestCase):
    def test_missing_directory_raises(self):
        loader = ModelLoader(MODEL_DIR / "does_not_exist")
        with self.assertRaises(FileNotFoundError):
            loader.load()

    def test_missing_scaler_raises(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            loader = ModelLoader(tmp)
            with self.assertRaises(FileNotFoundError) as ctx:
                loader.load()
            self.assertIn("scaler.pkl", str(ctx.exception))


class TestEndToEndInference(unittest.TestCase):
    """特征构建 → 标准化 → ensemble 的完整链路。"""

    def test_pipeline_runs(self):
        feats = build_features({"medical": 20000.0, "lost_wage": 30000.0})
        arr = build_feature_array(feats)
        self.assertEqual(arr.shape, (1, 59))
        self.assertFalse(np.isnan(arr).any())

        loader = ModelLoader(MODEL_DIR)
        loader.load()
        scaled = loader.scaler.transform(arr)
        pred = loader.predict(scaled)
        self.assertTrue(0.0 <= pred <= 1.0)


if __name__ == "__main__":
    unittest.main()
