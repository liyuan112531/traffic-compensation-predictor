"""特征构建模块的测试：维度、顺序、缺失模式区分。"""
import unittest

import numpy as np

from inference.feature_builder import (
    CLAIM_ITEMS,
    FEATURE_ORDER,
    build_feature_array,
    build_features,
)


class TestFeatureDimensions(unittest.TestCase):
    def test_feature_order_length_is_59(self):
        self.assertEqual(len(FEATURE_ORDER), 59)

    def test_feature_names_are_unique(self):
        self.assertEqual(len(FEATURE_ORDER), len(set(FEATURE_ORDER)))

    def test_claim_items_are_16(self):
        self.assertEqual(len(CLAIM_ITEMS), 16)
        self.assertEqual(len(set(CLAIM_ITEMS)), 16)

    def test_build_features_returns_all_keys(self):
        feats = build_features({"medical": 1000.0})
        self.assertEqual(set(feats.keys()), set(FEATURE_ORDER))
        self.assertEqual(len(feats), 59)

    def test_array_shape_is_one_by_59(self):
        feats = build_features({"medical": 1000.0})
        arr = build_feature_array(feats)
        self.assertEqual(arr.shape, (1, 59))
        self.assertEqual(arr.dtype, np.float32)

    def test_array_follows_feature_order(self):
        feats = build_features({"medical": 5000.0})
        arr = build_feature_array(feats)
        for idx, name in enumerate(FEATURE_ORDER):
            self.assertAlmostEqual(
                float(arr[0, idx]), float(feats[name]), places=5,
                msg=f"列 {idx} ({name}) 与特征字典不一致",
            )


class TestFeatureSemantics(unittest.TestCase):
    def test_zero_claim_does_not_divide_by_zero(self):
        feats = build_features({})
        self.assertEqual(feats["n_items_claimed"], 0.0)
        self.assertEqual(feats["log_total_claim"], 0.0)
        for item in CLAIM_ITEMS:
            self.assertEqual(feats[f"{item}_has"], 0.0)
            self.assertEqual(feats[f"{item}_ratio"], 0.0)

    def test_ratios_sum_to_one(self):
        feats = build_features({"medical": 6000.0, "nursing": 3000.0, "other": 1000.0})
        total_ratio = sum(feats[f"{item}_ratio"] for item in CLAIM_ITEMS)
        self.assertAlmostEqual(total_ratio, 1.0, places=6)

    def test_has_flag_marks_claimed_items(self):
        feats = build_features({"medical": 100.0, "solace": 200.0})
        self.assertEqual(feats["medical_has"], 1.0)
        self.assertEqual(feats["solace_has"], 1.0)
        self.assertEqual(feats["nursing_has"], 0.0)
        self.assertEqual(feats["n_items_claimed"], 2.0)

    def test_log_transform_uses_log1p(self):
        feats = build_features({"medical": 999.0})
        self.assertAlmostEqual(feats["log_medical_claim"], np.log1p(999.0), places=5)

    def test_mainly_medical_flag_threshold(self):
        # 阈值是 ratio > 0.4
        feats = build_features({"medical": 300.0, "nursing": 700.0})
        self.assertEqual(feats["is_mainly_medical"], 0.0)
        feats = build_features({"medical": 500.0, "nursing": 500.0})
        self.assertEqual(feats["is_mainly_medical"], 1.0)


class TestMissingVsNoneOrUnknown(unittest.TestCase):
    """训练数据中「法律信息缺失」与「明确无保险」是两种编码，不可混同。"""

    def test_missing_leaves_all_insurance_columns_zero(self):
        feats = build_features({"medical": 1000.0}, insurance_coverage="missing")
        for col in (
            "insurance_coverage_both",
            "insurance_coverage_commercial_only",
            "insurance_coverage_compulsory_only",
            "insurance_coverage_none_or_unknown",
        ):
            self.assertEqual(feats[col], 0.0, msg=f"{col} 在缺失模式下应为 0")

    def test_none_or_unknown_sets_its_own_column(self):
        feats = build_features({"medical": 1000.0}, insurance_coverage="none_or_unknown")
        self.assertEqual(feats["insurance_coverage_none_or_unknown"], 1.0)
        self.assertEqual(feats["insurance_coverage_both"], 0.0)

    def test_missing_and_none_or_unknown_differ(self):
        a = build_features({"medical": 1000.0}, insurance_coverage="missing")
        b = build_features({"medical": 1000.0}, insurance_coverage="none_or_unknown")
        diff = sum(
            1 for k in FEATURE_ORDER if abs(a[k] - b[k]) > 1e-9
        )
        self.assertGreater(diff, 0, msg="两种保险缺失编码不应产生相同特征向量")

    def test_both_coverage_sets_both_and_compulsory_flags(self):
        feats = build_features({"medical": 1000.0}, insurance_coverage="both")
        self.assertEqual(feats["insurance_coverage_both"], 1.0)
        self.assertEqual(feats["insurance_coverage_none_or_unknown"], 0.0)


class TestAccidentTypeEncoding(unittest.TestCase):
    def test_pedestrian_is_reference_category(self):
        feats = build_features({"medical": 100.0}, accident_type="motor_vs_pedestrian")
        self.assertEqual(feats["accident_type_motor_vs_motor"], 0.0)
        self.assertEqual(feats["accident_type_motor_vs_nonmotor"], 0.0)
        self.assertEqual(feats["accident_type_unknown"], 0.0)

    def test_motor_vs_motor_sets_one_column(self):
        feats = build_features({"medical": 100.0}, accident_type="motor_vs_motor")
        self.assertEqual(feats["accident_type_motor_vs_motor"], 1.0)
        self.assertEqual(feats["accident_type_unknown"], 0.0)

    def test_unknown_type_sets_unknown_column(self):
        feats = build_features({"medical": 100.0}, accident_type="unknown")
        self.assertEqual(feats["accident_type_unknown"], 1.0)


class TestInteractionFeatures(unittest.TestCase):
    def test_liability_times_log_claim(self):
        feats = build_features({"medical": 1000.0}, liability_ratio=0.4)
        expected = 0.4 * np.log1p(1000.0)
        self.assertAlmostEqual(feats["liability_x_log_claim"], expected, places=5)

    def test_liability_times_injury(self):
        feats = build_features({"medical": 1000.0}, liability_ratio=0.5, injury_grade=8.0)
        self.assertAlmostEqual(feats["liability_x_injury"], 4.0, places=6)

    def test_has_injury_flag(self):
        self.assertEqual(build_features({}, injury_grade=0)["has_injury"], 0.0)
        self.assertEqual(build_features({}, injury_grade=7)["has_injury"], 1.0)


if __name__ == "__main__":
    unittest.main()
