"""法定规则引擎的测试：年限递减、伤残系数、法定公式、证据门控、交强险分摊、分流判定。"""
import unittest

from chat1 import statutory_engine as se


class TestIncomeYears(unittest.TestCase):
    """法释〔2022〕14号第12条：60 岁以下 20 年，60 岁以上每岁递减 1 年，75 岁以上按 5 年。"""

    def test_below_threshold_is_full_20_years(self):
        self.assertEqual(se.calc_income_years(18, se.DEFAULT_BENCHMARKS), 20)
        self.assertEqual(se.calc_income_years(42, se.DEFAULT_BENCHMARKS), 20)
        self.assertEqual(se.calc_income_years(59, se.DEFAULT_BENCHMARKS), 20)

    def test_exactly_60_still_20_years(self):
        self.assertEqual(se.calc_income_years(60, se.DEFAULT_BENCHMARKS), 20)

    def test_decrements_by_one_per_year(self):
        self.assertEqual(se.calc_income_years(61, se.DEFAULT_BENCHMARKS), 19)
        self.assertEqual(se.calc_income_years(70, se.DEFAULT_BENCHMARKS), 10)
        self.assertEqual(se.calc_income_years(74, se.DEFAULT_BENCHMARKS), 6)

    def test_75_and_above_is_5_years(self):
        self.assertEqual(se.calc_income_years(75, se.DEFAULT_BENCHMARKS), 5)
        self.assertEqual(se.calc_income_years(95, se.DEFAULT_BENCHMARKS), 5)

    def test_none_age_treated_as_full_years(self):
        self.assertEqual(se.calc_income_years(None, se.DEFAULT_BENCHMARKS), 20)


class TestDisabilityFactor(unittest.TestCase):
    def test_grade_1_is_full(self):
        self.assertAlmostEqual(se.calc_disability_factor(1), 1.0)

    def test_grade_10_is_ten_percent(self):
        self.assertAlmostEqual(se.calc_disability_factor(10), 0.1)

    def test_grade_5_is_sixty_percent(self):
        self.assertAlmostEqual(se.calc_disability_factor(5), 0.6)

    def test_no_injury_is_zero(self):
        self.assertAlmostEqual(se.calc_disability_factor(0), 0.0)
        self.assertAlmostEqual(se.calc_disability_factor(None), 0.0)

    def test_out_of_range_is_zero(self):
        self.assertAlmostEqual(se.calc_disability_factor(11), 0.0)
        self.assertAlmostEqual(se.calc_disability_factor(-1), 0.0)


class TestStatutoryAmounts(unittest.TestCase):
    def setUp(self):
        self.bench = dict(se.DEFAULT_BENCHMARKS)

    def test_meal_subsidy_is_per_day_times_days(self):
        res = se.calc_statutory_amounts(
            age=42, hospital_days=24, injury_grade=8, is_death=False,
            dependents=None, bench=self.bench,
        )
        self.assertAlmostEqual(res["meal_subsidy"]["amount"], 2400.0)

    def test_disability_comp_formula(self):
        res = se.calc_statutory_amounts(
            age=42, hospital_days=0, injury_grade=8, is_death=False,
            dependents=None, bench=self.bench,
        )
        expected = 88650.0 * 20 * 0.3
        self.assertAlmostEqual(res["disability_comp"]["amount"], expected, places=2)

    def test_dependent_support_is_added(self):
        res = se.calc_statutory_amounts(
            age=42, hospital_days=0, injury_grade=8, is_death=False,
            dependents={"count": 1, "years": 8}, bench=self.bench,
        )
        dep = 50897.0 * 8 * 0.3 / 1
        self.assertAlmostEqual(
            res["disability_comp"]["amount"], 88650.0 * 20 * 0.3 + dep, places=2,
        )

    def test_dependent_support_divided_by_count(self):
        one = se.calc_statutory_amounts(
            age=42, hospital_days=0, injury_grade=8, is_death=False,
            dependents={"count": 1, "years": 8}, bench=self.bench,
        )
        two = se.calc_statutory_amounts(
            age=42, hospital_days=0, injury_grade=8, is_death=False,
            dependents={"count": 2, "years": 8}, bench=self.bench,
        )
        base = 88650.0 * 20 * 0.3
        self.assertAlmostEqual(one["disability_comp"]["amount"] - base, 2 * (two["disability_comp"]["amount"] - base), places=2)

    def test_no_injury_means_no_disability_comp(self):
        res = se.calc_statutory_amounts(
            age=42, hospital_days=5, injury_grade=0, is_death=False,
            dependents=None, bench=self.bench,
        )
        self.assertEqual(res["disability_comp"]["amount"], 0.0)

    def test_death_case_fills_death_comp_and_funeral(self):
        res = se.calc_statutory_amounts(
            age=42, hospital_days=0, injury_grade=0, is_death=True,
            dependents=None, bench=self.bench,
        )
        self.assertAlmostEqual(res["death_comp"]["amount"], 88650.0 * 20, places=2)
        self.assertAlmostEqual(res["funeral"]["amount"], 11937.0 * 6, places=2)
        self.assertEqual(res["disability_comp"]["amount"], 0.0)

    def test_death_case_dependent_support_uses_full_factor(self):
        res = se.calc_statutory_amounts(
            age=42, hospital_days=0, injury_grade=5, is_death=True,
            dependents={"count": 2, "years": 10}, bench=self.bench,
        )
        dep = 50897.0 * 10 * 1.0 / 2
        self.assertAlmostEqual(
            res["death_comp"]["amount"], 88650.0 * 20 + dep, places=2,
        )

    def test_older_victim_gets_fewer_years(self):
        young = se.calc_statutory_amounts(
            age=40, hospital_days=0, injury_grade=5, is_death=True,
            dependents=None, bench=self.bench,
        )
        old = se.calc_statutory_amounts(
            age=70, hospital_days=0, injury_grade=5, is_death=True,
            dependents=None, bench=self.bench,
        )
        self.assertGreater(young["death_comp"]["amount"], old["death_comp"]["amount"])

    def test_benchmark_override_changes_amount(self):
        res = se.calc_statutory_amounts(
            age=42, hospital_days=0, injury_grade=5, is_death=True,
            dependents=None, bench={"urban_disposable_income": 100000.0},
        )
        self.assertAlmostEqual(res["death_comp"]["amount"], 100000.0 * 20, places=2)

    def test_negative_hospital_days_clamped(self):
        res = se.calc_statutory_amounts(
            age=42, hospital_days=-5, injury_grade=0, is_death=False,
            dependents=None, bench=self.bench,
        )
        self.assertEqual(res["meal_subsidy"]["amount"], 0.0)


class TestEvidenceGate(unittest.TestCase):
    def test_missing_receipt_rejects_medical(self):
        res = se.judge_evidence_items(
            {"medical": 80000.0},
            {"medical": {"has_receipt": False}},
        )
        self.assertEqual(res["medical"]["mode"], "zero")
        self.assertEqual(res["medical"]["support_rate"], 0.0)

    def test_receipt_deducts_violation_ratio(self):
        res = se.judge_evidence_items(
            {"medical": 10000.0},
            {"medical": {"has_receipt": True, "violation_ratio": 0.1}},
        )
        self.assertEqual(res["medical"]["mode"], "full")
        self.assertAlmostEqual(res["medical"]["deduction"], 1000.0, places=2)

    def test_violation_ratio_clamped_to_unit_interval(self):
        res = se.judge_evidence_items(
            {"medical": 10000.0},
            {"medical": {"has_receipt": True, "violation_ratio": 5.0}},
        )
        self.assertAlmostEqual(res["medical"]["deduction"], 10000.0, places=2)

    def test_followup_not_occurred_is_rejected(self):
        res = se.judge_evidence_items(
            {"followup_treatment": 20000.0},
            {"followup_treatment": {"occurred_or_certain": False}},
        )
        self.assertEqual(res["followup_treatment"]["mode"], "zero")

    def test_followup_occurred_is_full(self):
        res = se.judge_evidence_items(
            {"followup_treatment": 20000.0},
            {"followup_treatment": {"occurred_or_certain": True}},
        )
        self.assertEqual(res["followup_treatment"]["mode"], "full")

    def test_appraisal_without_invoice_is_rejected(self):
        res = se.judge_evidence_items(
            {"appraisal": 5000.0}, {"appraisal": {"has_invoice": False}},
        )
        self.assertEqual(res["appraisal"]["mode"], "zero")

    def test_property_full_voucher(self):
        res = se.judge_evidence_items(
            {"property_loss": 9000.0}, {"property_loss": {"voucher_level": "full"}},
        )
        self.assertEqual(res["property_loss"]["mode"], "full")

    def test_property_partial_voucher_needs_model(self):
        res = se.judge_evidence_items(
            {"property_loss": 9000.0}, {"property_loss": {"voucher_level": "partial"}},
        )
        self.assertEqual(res["property_loss"]["mode"], "model")
        self.assertTrue(res["property_loss"]["needs_model"])

    def test_property_no_voucher_rejected(self):
        res = se.judge_evidence_items(
            {"property_loss": 9000.0}, {"property_loss": {"voucher_level": "none"}},
        )
        self.assertEqual(res["property_loss"]["mode"], "zero")

    def test_unclaimed_item_is_zero(self):
        res = se.judge_evidence_items({"medical": 0.0}, {})
        self.assertEqual(res["medical"]["mode"], "zero")


class TestElasticItems(unittest.TestCase):
    def test_full_strength_keeps_model_rate(self):
        res = se.judge_elastic_items(
            {"nursing": 10000.0}, 0.6, {"nursing": "full"},
        )
        self.assertAlmostEqual(res["nursing"]["support_rate"], 0.6, places=4)

    def test_partial_strength_applies_085(self):
        res = se.judge_elastic_items(
            {"nursing": 10000.0}, 0.6, {"nursing": "partial"},
        )
        self.assertAlmostEqual(res["nursing"]["support_rate"], 0.51, places=4)

    def test_none_strength_applies_065(self):
        res = se.judge_elastic_items(
            {"nursing": 10000.0}, 0.6, {"nursing": "none"},
        )
        self.assertAlmostEqual(res["nursing"]["support_rate"], 0.39, places=4)

    def test_solace_softens_factor_with_sqrt(self):
        res = se.judge_elastic_items(
            {"solace": 50000.0}, 0.6, {"solace": "none"},
        )
        self.assertAlmostEqual(
            res["solace"]["support_rate"], round(0.6 * (0.65 ** 0.5), 4), places=4,
        )
        self.assertGreater(res["solace"]["support_rate"], 0.39)

    def test_support_rate_never_exceeds_one(self):
        res = se.judge_elastic_items(
            {"nursing": 10000.0}, 1.0, {"nursing": "full"},
        )
        self.assertLessEqual(res["nursing"]["support_rate"], 1.0)

    def test_default_strength_is_full(self):
        res = se.judge_elastic_items({"nursing": 10000.0}, 0.5, {})
        self.assertAlmostEqual(res["nursing"]["support_rate"], 0.5, places=4)

    def test_unclaimed_elastic_item_is_zero(self):
        res = se.judge_elastic_items({}, 0.7, {})
        self.assertEqual(res["nursing"]["support_rate"], 0.0)


class TestInsuranceApportionment(unittest.TestCase):
    def setUp(self):
        self.awards = {"medical": 100000.0, "nursing": 300000.0, "property_loss": 5000.0}

    def test_compulsory_limits_applied_per_category(self):
        res = se.calc_insurance_apportionment(
            self.awards, liability_ratio=0.2, has_compulsory=True,
            has_commercial=True, legal_missing=False, bench={},
        )
        self.assertEqual(res["compulsory_detail"]["medical"], 18000.0)
        self.assertEqual(res["compulsory_detail"]["death"], 180000.0)
        self.assertEqual(res["compulsory_detail"]["property"], 2000.0)
        self.assertAlmostEqual(res["compulsory"], 200000.0, places=2)

    def test_excess_shared_by_liability(self):
        res = se.calc_insurance_apportionment(
            self.awards, liability_ratio=0.2, has_compulsory=True,
            has_commercial=True, legal_missing=False, bench={},
        )
        # 总额 405000，交强险 200000，超出 205000，被告承担 80%
        self.assertAlmostEqual(res["excess"], 205000.0, places=2)
        self.assertAlmostEqual(res["commercial_or_tort"], 164000.0, places=2)
        self.assertAlmostEqual(res["plaintiff_recovery"], 364000.0, places=2)

    def test_full_plaintiff_fault_recovers_only_compulsory(self):
        res = se.calc_insurance_apportionment(
            self.awards, liability_ratio=1.0, has_compulsory=True,
            has_commercial=False, legal_missing=False, bench={},
        )
        self.assertAlmostEqual(res["plaintiff_recovery"], 200000.0, places=2)

    def test_no_compulsory_insurance_shifts_all_to_defendant(self):
        res = se.calc_insurance_apportionment(
            self.awards, liability_ratio=0.0, has_compulsory=False,
            has_commercial=False, legal_missing=False, bench={},
        )
        self.assertEqual(res["compulsory"], 0.0)
        self.assertAlmostEqual(res["plaintiff_recovery"], 405000.0, places=2)

    def test_legal_info_missing_disables_apportionment(self):
        res = se.calc_insurance_apportionment(
            self.awards, liability_ratio=0.0, has_compulsory=True,
            has_commercial=True, legal_missing=True, bench={},
        )
        self.assertFalse(res["available"])
        self.assertIsNone(res["plaintiff_recovery"])


class TestRouting(unittest.TestCase):
    def _rows(self, statutory_award, elastic_award, evidence_award=0.0):
        rows = []
        for _ in range(4):
            rows.append({"category": se.CAT_STATUTORY, "award": statutory_award})
        for _ in range(8):
            rows.append({"category": se.CAT_ELASTIC, "award": elastic_award})
        for _ in range(4):
            rows.append({"category": se.CAT_EVIDENCE, "award": evidence_award})
        return rows

    def test_rigid_dominant_goes_fast_track(self):
        rows = self._rows(100000.0, 10000.0)
        res = se.route_case(rows, {})
        self.assertIn("快审", res["tag"])
        self.assertGreaterEqual(res["rigid_ratio"], 0.55)

    def test_elastic_dominant_with_weak_evidence_goes_detailed(self):
        rows = self._rows(10000.0, 10000.0)
        strength = {"nursing": "none", "lost_wage": "partial", "solace": "none"}
        res = se.route_case(rows, strength)
        self.assertIn("精细审理", res["tag"])
        self.assertGreaterEqual(res["weak_evidence_count"], 3)

    def test_balanced_case_goes_standard(self):
        rows = self._rows(40000.0, 20000.0, 20000.0)
        res = se.route_case(rows, {"nursing": "partial"})
        self.assertIn("标准审理", res["tag"])

    def test_weak_count_ignores_full_strength(self):
        rows = self._rows(10000.0, 10000.0)
        res = se.route_case(rows, {"nursing": "full", "solace": "full"})
        self.assertEqual(res["weak_evidence_count"], 0)


class TestHybridEngine(unittest.TestCase):
    def _payload(self, **overrides):
        claim = {
            "medical": 86000.0, "followup_treatment": 12000.0, "meal_subsidy": 2400.0,
            "nutrition": 6000.0, "nursing": 18000.0, "lost_wage": 45000.0,
            "transport": 3000.0, "accommodation": 1500.0, "disability_comp": 318570.0,
            "disability_device": 8000.0, "death_comp": 0.0, "funeral": 0.0,
            "solace": 50000.0, "property_loss": 12000.0, "appraisal": 6000.0,
            "other": 2000.0,
        }
        claim.update(overrides.pop("claim", {}))
        cfg = {
            "claim_amounts": claim,
            "legal": {
                "liability_ratio": 0.0,
                "has_compulsory_insurance": 1,
                "has_commercial_insurance": 1,
                "accident_type": "motor_vs_nonmotor",
                "insurance_coverage": "both",
                "legal_info_missing": False,
            },
            "victim": {
                "age": 42, "hospital_days": 24, "injury_grade": 8,
                "is_death": False, "dependents": {"count": 1, "years": 8},
            },
            "evidence": {
                "medical": {"has_receipt": True, "violation_ratio": 0.0},
                "followup_treatment": {"occurred_or_certain": True},
                "appraisal": {"has_invoice": True},
                "property_loss": {"voucher_level": "full"},
            },
            "evidence_strength": {
                "nutrition": "full", "nursing": "full", "lost_wage": "full",
                "transport": "full", "accommodation": "full",
                "disability_device": "full", "other": "full", "solace": "full",
            },
            "model_support_rate": 0.62,
        }
        cfg.update(overrides)
        return cfg

    def test_returns_16_items_in_meta_order(self):
        res = se.run_hybrid_engine(**self._payload())
        self.assertEqual(len(res["items"]), 16)
        self.assertEqual(
            [r["key"] for r in res["items"]], [m[0] for m in se.ITEM_META],
        )

    def test_every_item_has_required_fields(self):
        res = se.run_hybrid_engine(**self._payload())
        for row in res["items"]:
            for field in (
                "key", "name", "category", "category_label",
                "claim", "support_rate", "award", "range_low", "range_high", "basis",
            ):
                self.assertIn(field, row, msg=f"{row.get('key')} 缺少字段 {field}")

    def test_totals_are_consistent(self):
        res = se.run_hybrid_engine(**self._payload())
        self.assertAlmostEqual(
            res["total_claim"], sum(r["claim"] for r in res["items"]), places=2,
        )
        self.assertAlmostEqual(
            res["total_award"], sum(r["award"] for r in res["items"]), places=2,
        )
        expected_rate = res["total_award"] / res["total_claim"]
        self.assertAlmostEqual(res["hybrid_support_rate"], round(expected_rate, 4), places=4)

    def test_statutory_item_capped_by_formula(self):
        # 主张 318570，法定标准 531900 + 被扶养人生活费，故按主张全额支持
        res = se.run_hybrid_engine(**self._payload())
        row = next(r for r in res["items"] if r["key"] == "disability_comp")
        self.assertEqual(row["support_rate"], 1.0)

    def test_statutory_item_over_claim_is_capped(self):
        # 主张高于法定标准 → 按法定值核定
        res = se.run_hybrid_engine(
            **self._payload(claim={"disability_comp": 10_000_000.0})
        )
        row = next(r for r in res["items"] if r["key"] == "disability_comp")
        self.assertLess(row["award"], 10_000_000.0)
        self.assertAlmostEqual(row["award"], row["statutory_amount"], places=2)

    def test_evidence_item_rejected_when_no_receipt(self):
        res = se.run_hybrid_engine(**self._payload(
            evidence={"medical": {"has_receipt": False}}
        ))
        row = next(r for r in res["items"] if r["key"] == "medical")
        self.assertEqual(row["award"], 0.0)
        self.assertEqual(row["support_rate"], 0.0)

    def test_elastic_item_uses_model_rate(self):
        res = se.run_hybrid_engine(**self._payload(model_support_rate=0.5))
        row = next(r for r in res["items"] if r["key"] == "nursing")
        self.assertAlmostEqual(row["support_rate"], 0.5, places=4)

    def test_legal_missing_disables_insurance(self):
        legal = self._payload()["legal"] | {"legal_info_missing": True}
        res = se.run_hybrid_engine(**self._payload(legal=legal))
        self.assertFalse(res["insurance"]["available"])

    def test_routing_present(self):
        res = se.run_hybrid_engine(**self._payload())
        self.assertIn("tag", res["routing"])
        self.assertIn("reason", res["routing"])


if __name__ == "__main__":
    unittest.main()
