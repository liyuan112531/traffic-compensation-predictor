"""HTTP 接口契约测试：页面渲染、正常研判、输入校验、错误码。"""
import json
import unittest

from django.test import Client

from chat1.views import DEMO_CASES


class TestPageRendering(unittest.TestCase):
    def setUp(self):
        self.client = Client()

    def test_workbench_page_renders(self):
        resp = self.client.get("/chat1/compensation-start/")
        self.assertEqual(resp.status_code, 200)
        body = resp.content.decode("utf-8")
        self.assertIn("赔偿", body)
        # 三个分类区块的关键词都应出现在页面上
        for keyword in ("法定公式", "证据核验", "弹性"):
            self.assertIn(keyword, body)


class TestDemoCaseApi(unittest.TestCase):
    def setUp(self):
        self.client = Client()

    def test_three_presets_available(self):
        for key in ("rigid", "weak", "complex"):
            resp = self.client.get(f"/chat1/api/demo-case/?type={key}")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data["success"])
            self.assertEqual(data["case"]["name"], DEMO_CASES[key]["name"])
            self.assertIn("payload", data["case"])

    def test_default_type_is_rigid(self):
        data = self.client.get("/chat1/api/demo-case/").json()
        self.assertEqual(data["case"]["name"], DEMO_CASES["rigid"]["name"])

    def test_unknown_type_returns_404(self):
        resp = self.client.get("/chat1/api/demo-case/?type=nope")
        self.assertEqual(resp.status_code, 404)
        self.assertFalse(resp.json()["success"])


class TestStatutoryBenchmarkApi(unittest.TestCase):
    def setUp(self):
        self.client = Client()

    def test_returns_four_statutory_items(self):
        payload = {
            "victim": {
                "age": 42, "hospital_days": 24, "injury_grade": 8,
                "is_death": False, "dependents": {"count": 1, "years": 8},
            },
            "benchmarks": {},
        }
        resp = self.client.post(
            "/chat1/api/statutory-benchmark/",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["success"])
        self.assertEqual(
            set(data["statutory"].keys()),
            {"meal_subsidy", "disability_comp", "death_comp", "funeral"},
        )

    def test_meal_subsidy_matches_hospital_days(self):
        payload = {"victim": {"hospital_days": 10}, "benchmarks": {}}
        data = self.client.post(
            "/chat1/api/statutory-benchmark/",
            data=json.dumps(payload),
            content_type="application/json",
        ).json()
        self.assertAlmostEqual(data["statutory"]["meal_subsidy"]["amount"], 1000.0)


class TestPredictApiValidation(unittest.TestCase):
    def setUp(self):
        self.client = Client()

    def test_invalid_json_returns_400(self):
        resp = self.client.post(
            "/chat1/api/predict/", data="{not json", content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertFalse(resp.json()["success"])

    def test_empty_claims_returns_400(self):
        resp = self.client.post(
            "/chat1/api/predict/",
            data=json.dumps({"claim_amounts": {}}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)
        body = resp.json()
        self.assertFalse(body["success"])
        self.assertIn("总金额为 0", body["error"])

    def test_get_method_not_allowed(self):
        resp = self.client.get("/chat1/api/predict/")
        self.assertEqual(resp.status_code, 405)


class TestPredictApiHappyPath(unittest.TestCase):
    """完整研判：会加载模型，首次较慢。"""

    def setUp(self):
        self.client = Client()
        self.payload = DEMO_CASES["rigid"]["payload"]

    def _post(self, payload):
        return self.client.post(
            "/chat1/api/predict/",
            data=json.dumps(payload),
            content_type="application/json",
        )

    def test_prediction_succeeds_with_expected_fields(self):
        resp = self._post(self.payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["success"])
        for field in (
            "items", "total_claim", "total_award", "hybrid_support_rate",
            "model_support_rate", "model_band", "insurance", "routing",
            "statutory_amounts", "method_note", "metrics_note",
        ):
            self.assertIn(field, data, msg=f"响应缺少 {field}")

    def test_sixteen_items_returned(self):
        data = self._post(self.payload).json()
        self.assertEqual(len(data["items"]), 16)

    def test_model_rate_is_probability(self):
        data = self._post(self.payload).json()
        self.assertGreaterEqual(data["model_support_rate"], 0.0)
        self.assertLessEqual(data["model_support_rate"], 1.0)
        self.assertEqual(len(data["model_band"]), 2)
        self.assertLessEqual(data["model_band"][0], data["model_band"][1])

    def test_awards_do_not_exceed_claims(self):
        data = self._post(self.payload).json()
        for row in data["items"]:
            self.assertLessEqual(
                row["award"], row["claim"] + 1e-6,
                msg=f"{row['key']} 核定金额超过主张金额",
            )

    def test_total_matches_item_sum(self):
        data = self._post(self.payload).json()
        self.assertAlmostEqual(
            data["total_award"], sum(r["award"] for r in data["items"]), places=2,
        )
        self.assertAlmostEqual(
            data["total_claim"], sum(r["claim"] for r in data["items"]), places=2,
        )

    def test_legal_missing_flag_changes_method_note(self):
        payload = dict(self.payload)
        payload["legal_info_missing"] = True
        data = self._post(payload).json()
        self.assertIn("缺失", data["method_note"])
        self.assertFalse(data["insurance"]["available"])

    def test_weak_evidence_case_suppresses_awards(self):
        data = self._post(DEMO_CASES["weak"]["payload"]).json()
        medical = next(r for r in data["items"] if r["key"] == "medical")
        self.assertEqual(medical["award"], 0.0)
        self.assertLess(data["hybrid_support_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
