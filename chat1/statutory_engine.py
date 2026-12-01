"""
statutory_engine.py —— 法定规则引擎 + 证据问询网关。

与 inference/ 深度学习推理包完全解耦、协同工作：

    ┌─────────────────────────────────────────────┐
    │  16 项赔偿金按法律属性三分                   │
    ├─────────────────────────────────────────────┤
    │  法定公式刚性类 (4项) → 直接套用法条公式     │
    │  强证据核验类   (4项) → 证据判断题门控       │
    │  弹性裁量类     (8项) → ResAtt-MLP 模型预测  │
    └─────────────────────────────────────────────┘

法律依据：《最高人民法院关于审理人身损害赔偿案件适用法律若干问题的
解释》（法释〔2022〕14号）。

⚠️ 本模块不修改 inference/ 的任何逻辑，只调用其 build_features 与
   model_loader，保证模型前向传播的独立性。
"""
from __future__ import annotations

# ============================================================
# 一、法定基准常数（默认值取北京市统计局公布口径，可前端覆盖）
# ============================================================

DEFAULT_BENCHMARKS = {
    # 北京市上一年度城镇居民人均可支配收入（元/年）
    "urban_disposable_income": 88650.0,
    # 北京市上一年度城镇居民人均消费支出（元/年）—— 被扶养人生活费基数
    "urban_consumption": 50897.0,
    # 北京市上一年度职工月平均工资（元/月）—— 丧葬费基数
    "monthly_wage": 11937.0,
    # 住院伙食补助费标准（元/天），参照当地国家机关一般工作人员出差标准
    "meal_subsidy_per_day": 100.0,
    # 丧葬费 = 月平均工资 × 6 个月
    "funeral_months": 6,
    # 死亡/残疾赔偿金基础计算年限
    "income_years_base": 20,
    # 75 周岁以上统一按 5 年
    "income_years_min": 5,
    # 60 周岁以上递减起算点
    "income_years_age_threshold": 60,
    # 交强险分项责任限额（元）
    "compulsory_medical_limit": 18000.0,     # 医疗费用赔偿限额
    "compulsory_death_limit": 180000.0,      # 死亡伤残赔偿限额
    "compulsory_property_limit": 2000.0,     # 财产损失赔偿限额
}

# ============================================================
# 二、16 项赔偿金的法定属性三分
# ============================================================

CAT_STATUTORY = "statutory"   # 法定公式刚性
CAT_EVIDENCE = "evidence"     # 强证据核验
CAT_ELASTIC = "elastic"       # AI 弹性裁量

CATEGORY_LABELS = {
    CAT_STATUTORY: "法定公式",
    CAT_EVIDENCE: "证据核验",
    CAT_ELASTIC: "AI弹性裁量",
}

# 顺序必须与 inference/feature_builder.py 的 CLAIM_ITEMS 严格一致
ITEM_META = [
    # (key, 中文名, 类别, 交强险分类)
    ("medical",            "医疗费",                      CAT_EVIDENCE,  "medical"),
    ("followup_treatment", "后续治疗费",                  CAT_EVIDENCE,  "medical"),
    ("meal_subsidy",       "住院伙食补助费",              CAT_STATUTORY, "medical"),
    ("nutrition",          "营养费",                      CAT_ELASTIC,   "medical"),
    ("nursing",            "护理费",                      CAT_ELASTIC,   "death"),
    ("lost_wage",          "误工费/停运损失",             CAT_ELASTIC,   "death"),
    ("transport",          "交通费",                      CAT_ELASTIC,   "death"),
    ("accommodation",      "住宿费",                      CAT_ELASTIC,   "death"),
    ("disability_comp",    "残疾赔偿金(含被扶养人生活费)", CAT_STATUTORY, "death"),
    ("disability_device",  "残疾辅助器具费",              CAT_ELASTIC,   "death"),
    ("death_comp",         "死亡赔偿金",                  CAT_STATUTORY, "death"),
    ("funeral",            "丧葬费",                      CAT_STATUTORY, "death"),
    ("solace",             "精神损害抚慰金",              CAT_ELASTIC,   "death"),
    ("property_loss",      "财产损失",                    CAT_EVIDENCE,  "property"),
    ("appraisal",          "鉴定/评估费",                 CAT_EVIDENCE,  "death"),
    ("other",              "其他费用",                    CAT_ELASTIC,   "death"),
]

ITEM_NAMES = {k: n for k, n, _c, _g in ITEM_META}
ITEM_CATEGORY = {k: c for k, _n, c, _g in ITEM_META}
ITEM_GROUP = {k: g for k, _n, _c, g in ITEM_META}

STATUTORY_ITEMS = [k for k, _n, c, _g in ITEM_META if c == CAT_STATUTORY]
EVIDENCE_ITEMS = [k for k, _n, c, _g in ITEM_META if c == CAT_EVIDENCE]
ELASTIC_ITEMS = [k for k, _n, c, _g in ITEM_META if c == CAT_ELASTIC]

# 弹性项的证据完整度软约束系数
EVIDENCE_STRENGTH_FACTOR = {
    "full": 1.00,      # 有完整证明
    "partial": 0.85,   # 有部分凭证
    "none": 0.65,      # 无任何凭证
}


# ============================================================
# 三、法定公式计算
# ============================================================

def calc_income_years(age: float, bench: dict) -> int:
    """
    赔偿金计算年限（法释〔2022〕14号 第12条、第15条）。

    60 周岁以下：20 年
    60 周岁以上：每增加 1 岁减少 1 年
    75 周岁以上：按 5 年
    """
    base = int(bench["income_years_base"])
    threshold = bench["income_years_age_threshold"]
    min_years = int(bench["income_years_min"])

    if age is None or age < threshold:
        return base
    if age >= 75:
        return min_years
    return max(min_years, base - int(age - threshold))


def calc_disability_factor(injury_grade: float) -> float:
    """
    伤残赔偿系数：1 级 = 100%，10 级 = 10%，逐级递减 10%。
    injury_grade = 0 表示无伤残。
    """
    g = int(injury_grade or 0)
    if g <= 0 or g > 10:
        return 0.0
    return (11 - g) / 10.0


def calc_statutory_amounts(
    age: float,
    hospital_days: float,
    injury_grade: float,
    is_death: bool,
    dependents: dict | None,
    bench: dict,
) -> dict:
    """
    计算 4 项法定公式项的「法定标准金额」。

    Parameters
    ----------
    age : float            受害人年龄
    hospital_days : float  实际住院天数
    injury_grade : float   伤残等级 1-10，0=无伤残
    is_death : bool        是否死亡案件
    dependents : dict      {"count": 扶养人数, "years": 扶养年限}
    bench : dict           法定基准常数

    Returns
    -------
    dict  {key: {"amount": float, "basis": str, "formula": str}}
    """
    bench = {**DEFAULT_BENCHMARKS, **(bench or {})}
    years = calc_income_years(age, bench)
    factor = calc_disability_factor(injury_grade)
    income = float(bench["urban_disposable_income"])

    result = {}

    # ---- 住院伙食补助费：100 元/天 × 住院天数 ----
    per_day = float(bench["meal_subsidy_per_day"])
    days = max(0.0, float(hospital_days or 0))
    meal_amount = per_day * days
    result["meal_subsidy"] = {
        "amount": round(meal_amount, 2),
        "support_rate": 1.0,
        "formula": f"{per_day:.0f} 元/天 × {days:.0f} 天",
        "basis": "法释〔2022〕14号第10条：住院伙食补助费参照当地国家机关"
                 "一般工作人员出差伙食补助标准确定。",
    }

    # ---- 被扶养人生活费（计入残疾/死亡赔偿金）----
    dep_amount = 0.0
    dep_note = ""
    if dependents:
        n = max(1, int(dependents.get("count", 0) or 0))
        dy = float(dependents.get("years", 0) or 0)
        if n > 0 and dy > 0:
            consumption = float(bench["urban_consumption"])
            dep_factor = 1.0 if is_death else factor
            dep_amount = consumption * dy * dep_factor / n
            dep_note = (f" + 被扶养人生活费 {consumption:,.0f}×{dy:.0f}年"
                        f"×{dep_factor:.0%}÷{n}人")

    # ---- 残疾赔偿金 ----
    if is_death or factor <= 0:
        result["disability_comp"] = {
            "amount": 0.0,
            "support_rate": 0.0,
            "formula": "—",
            "basis": ("死亡案件不适用残疾赔偿金。" if is_death
                      else "无伤残等级，不计残疾赔偿金。"),
        }
    else:
        base_amount = income * years * factor
        result["disability_comp"] = {
            "amount": round(base_amount + dep_amount, 2),
            "support_rate": 1.0,
            "formula": f"{income:,.0f} × {years}年 × {factor:.0%}{dep_note}",
            "basis": f"法释〔2022〕14号第12条：按城镇居民人均可支配收入×"
                     f"{years}年×伤残系数{factor:.0%}计算。",
        }

    # ---- 死亡赔偿金 ----
    if is_death:
        base_amount = income * years
        result["death_comp"] = {
            "amount": round(base_amount + dep_amount, 2),
            "support_rate": 1.0,
            "formula": f"{income:,.0f} × {years}年{dep_note}",
            "basis": f"法释〔2022〕14号第15条：按城镇居民人均可支配收入×"
                     f"{years}年计算。",
        }
        # 丧葬费：月平均工资 × 6
        wage = float(bench["monthly_wage"])
        months = int(bench["funeral_months"])
        result["funeral"] = {
            "amount": round(wage * months, 2),
            "support_rate": 1.0,
            "formula": f"{wage:,.0f} 元/月 × {months} 个月",
            "basis": f"法释〔2022〕14号第14条：按职工月平均工资×{months}个月计算。",
        }
    else:
        result["death_comp"] = {
            "amount": 0.0, "support_rate": 0.0, "formula": "—",
            "basis": "非死亡案件，不适用死亡赔偿金。",
        }
        result["funeral"] = {
            "amount": 0.0, "support_rate": 0.0, "formula": "—",
            "basis": "非死亡案件，不适用丧葬费。",
        }

    return result


# ============================================================
# 四、证据核验网关
# ============================================================

def judge_evidence_items(claim_amounts: dict, evidence: dict) -> dict:
    """
    4 项强证据核验项的证据链判断。

    evidence 结构示例::

        {
          "medical":            {"has_receipt": True, "violation_ratio": 0.05},
          "followup_treatment": {"occurred_or_certain": False},
          "appraisal":          {"has_invoice": True},
          "property_loss":      {"voucher_level": "full"|"partial"|"none"}
        }

    Returns
    -------
    dict {key: {"mode", "support_rate", "deduction", "basis", "needs_model"}}
        mode: "full" / "partial" / "zero" / "model"
    """
    ev = evidence or {}
    out = {}

    # ---- 医疗费 ----
    claim = float(claim_amounts.get("medical", 0) or 0)
    e = ev.get("medical", {}) or {}
    if claim <= 0:
        out["medical"] = {"mode": "zero", "support_rate": 0.0,
                          "deduction": 0.0, "basis": "未主张该项。",
                          "needs_model": False}
    elif not e.get("has_receipt", True):
        out["medical"] = {
            "mode": "zero", "support_rate": 0.0, "deduction": 0.0,
            "basis": "未提供正规医疗机构收据及诊断证明，证据链不完整，"
                     "法院通常不予支持该项医疗费。",
            "needs_model": False,
        }
    else:
        vr = min(1.0, max(0.0, float(e.get("violation_ratio", 0) or 0)))
        deduction = claim * vr
        basis = "持正规医疗票据，按票据金额核定支持。"
        if vr > 0:
            basis = (f"持正规医疗票据，但扣除无医嘱外购药/非必要保健品 "
                     f"{vr:.0%}（约 {deduction:,.0f} 元）后核定。")
        out["medical"] = {
            "mode": "full", "support_rate": 1.0, "deduction": round(deduction, 2),
            "basis": basis, "needs_model": False,
        }

    # ---- 后续治疗费 ----
    claim = float(claim_amounts.get("followup_treatment", 0) or 0)
    e = ev.get("followup_treatment", {}) or {}
    if claim <= 0:
        out["followup_treatment"] = {"mode": "zero", "support_rate": 0.0,
                                     "deduction": 0.0, "basis": "未主张该项。",
                                     "needs_model": False}
    elif not e.get("occurred_or_certain", True):
        out["followup_treatment"] = {
            "mode": "zero", "support_rate": 0.0, "deduction": 0.0,
            "basis": "该费用尚未实际发生，且无司法鉴定意见明确载明"
                     "「必然发生」及确定金额。依据法释〔2022〕14号第6条，"
                     "法院通常以「可待实际发生后另行起诉」为由在本案中"
                     "暂不支持，建议另行主张。",
            "needs_model": False,
        }
    else:
        out["followup_treatment"] = {
            "mode": "full", "support_rate": 1.0, "deduction": 0.0,
            "basis": "该费用已实际发生或经鉴定确定必然发生、金额确定，"
                     "依据法释〔2022〕14号第6条可与已发生医疗费一并赔偿。",
            "needs_model": False,
        }

    # ---- 鉴定/评估费 ----
    claim = float(claim_amounts.get("appraisal", 0) or 0)
    e = ev.get("appraisal", {}) or {}
    if claim <= 0:
        out["appraisal"] = {"mode": "zero", "support_rate": 0.0,
                            "deduction": 0.0, "basis": "未主张该项。",
                            "needs_model": False}
    elif not e.get("has_invoice", True):
        out["appraisal"] = {
            "mode": "zero", "support_rate": 0.0, "deduction": 0.0,
            "basis": "未持有合法鉴定机构正式发票，或鉴定结论未被采信，"
                     "该项费用不予支持。",
            "needs_model": False,
        }
    else:
        out["appraisal"] = {
            "mode": "full", "support_rate": 1.0, "deduction": 0.0,
            "basis": "持合法鉴定机构正式发票且鉴定结论被采信，按实际发生额全额支持。",
            "needs_model": False,
        }

    # ---- 财产损失 ----
    claim = float(claim_amounts.get("property_loss", 0) or 0)
    e = ev.get("property_loss", {}) or {}
    level = e.get("voucher_level", "full")
    if claim <= 0:
        out["property_loss"] = {"mode": "zero", "support_rate": 0.0,
                                "deduction": 0.0, "basis": "未主张该项。",
                                "needs_model": False}
    elif level == "full":
        out["property_loss"] = {
            "mode": "full", "support_rate": 1.0, "deduction": 0.0,
            "basis": "有交警队财产损失认定单/保险公司定损单/正规维修发票，"
                     "按定损金额全额支持。",
            "needs_model": False,
        }
    elif level == "partial":
        out["property_loss"] = {
            "mode": "model", "support_rate": None, "deduction": 0.0,
            "basis": "仅有部分凭证或口头估价，凭证不完整，"
                     "由 ResAtt-MLP 结合类案特征弹性估算。",
            "needs_model": True,
        }
    else:
        out["property_loss"] = {
            "mode": "zero", "support_rate": 0.0, "deduction": 0.0,
            "basis": "无任何定损单或维修凭证，财产损失无法举证，不予支持。",
            "needs_model": False,
        }

    return out


# ============================================================
# 五、弹性裁量项：模型支持率 + 证据软约束
# ============================================================

def judge_elastic_items(
    claim_amounts: dict,
    model_support_rate: float,
    evidence_strength: dict,
) -> dict:
    """
    8 项弹性裁量项：以模型支持率为基准，叠加证据完整度软约束。

    Parameters
    ----------
    model_support_rate : float
        ResAtt-MLP 输出的整体案件支持率 [0, 1]。
    evidence_strength : dict
        {key: "full"|"partial"|"none"}，缺省按 "full" 处理。

    Returns
    -------
    dict {key: {"support_rate", "basis", "adjust"}}
    """
    es = evidence_strength or {}
    out = {}
    for key in ELASTIC_ITEMS:
        claim = float(claim_amounts.get(key, 0) or 0)
        name = ITEM_NAMES[key]

        if claim <= 0:
            out[key] = {
                "support_rate": 0.0, "basis": "未主张该项。", "adjust": 1.0,
            }
            continue

        strength = es.get(key, "full")
        factor = EVIDENCE_STRENGTH_FACTOR.get(strength, 1.0)
        rate = min(1.0, max(0.0, model_support_rate * factor))

        if key == "solace":
            # 精神损害抚慰金属法官自由裁量，证据强度影响较温和（开平方软化）
            softened = factor ** 0.5
            rate = min(1.0, max(0.0, model_support_rate * softened))
            basis = ("精神损害抚慰金属法官自由裁量范畴，由 ResAtt-MLP "
                     "结合伤残等级、责任比例与类案同构特征非线性估算，"
                     "裁量空间较大。")
            out[key] = {
                "support_rate": round(rate, 4),
                "basis": basis,
                "adjust": round(softened, 4),
            }
            continue
        elif strength == "full":
            basis = f"{name}由 ResAtt-MLP 结合诉求占比与类案特征估算，证据完整。"
        elif strength == "partial":
            basis = (f"{name}证据部分缺失，模型基准支持率下调至 "
                     f"{factor:.0%} 权重后估算。")
        else:
            basis = (f"{name}缺乏充分凭证，法院可能大幅酌减，"
                     f"模型基准支持率下调至 {factor:.0%} 权重后估算。")

        out[key] = {
            "support_rate": round(rate, 4), "basis": basis, "adjust": factor,
        }

    return out


# ============================================================
# 六、交强险分摊与实际获赔测算
# ============================================================

def calc_insurance_apportionment(
    item_awards: dict,
    liability_ratio: float,
    has_compulsory: bool,
    has_commercial: bool,
    legal_missing: bool,
    bench: dict,
) -> dict:
    """
    按交强险分项限额 + 侵权责任比例测算最终实际获赔金额。

    规则：
      1. 交强险先行赔付，在分项限额内不区分责任比例；
      2. 超出交强险限额的部分，按侵权责任比例由商业险/侵权人承担；
      3. 原告自身责任部分不予赔偿。

    原告获赔 = 交强险赔付 + (核定损失 - 交强险赔付) × (1 - 原告责任比例)
    """
    bench = {**DEFAULT_BENCHMARKS, **(bench or {})}

    if legal_missing:
        return {
            "available": False,
            "note": "法律信息整体缺失（责任比例/保险情况未记载），"
                    "无法进行交强险分摊测算，仅展示损失核定总额。",
            "compulsory": 0.0, "commercial_or_tort": 0.0,
            "plaintiff_recovery": None,
        }

    # 按交强险三类归集
    medical_sub = 0.0   # 医疗费用类
    death_sub = 0.0     # 死亡伤残类
    property_sub = 0.0  # 财产损失类
    for key, amount in item_awards.items():
        grp = ITEM_GROUP.get(key, "death")
        if grp == "medical":
            medical_sub += amount
        elif grp == "property":
            property_sub += amount
        else:
            death_sub += amount

    if not has_compulsory:
        compulsory = 0.0
        detail = {"medical": 0.0, "death": 0.0, "property": 0.0}
    else:
        lim_med = float(bench["compulsory_medical_limit"])
        lim_death = float(bench["compulsory_death_limit"])
        lim_prop = float(bench["compulsory_property_limit"])
        detail = {
            "medical": min(medical_sub, lim_med),
            "death": min(death_sub, lim_death),
            "property": min(property_sub, lim_prop),
        }
        compulsory = detail["medical"] + detail["death"] + detail["property"]

    total_award = medical_sub + death_sub + property_sub
    excess = max(0.0, total_award - compulsory)

    # 原告自身责任比例部分自担；被告/商业险承担 (1 - 原告责任)
    defendant_share = 1.0 - min(1.0, max(0.0, float(liability_ratio)))
    commercial_or_tort = excess * defendant_share
    plaintiff_recovery = compulsory + commercial_or_tort

    return {
        "available": True,
        "subtotals": {
            "medical": round(medical_sub, 2),
            "death": round(death_sub, 2),
            "property": round(property_sub, 2),
        },
        "compulsory_detail": {k: round(v, 2) for k, v in detail.items()},
        "compulsory": round(compulsory, 2),
        "excess": round(excess, 2),
        "defendant_share": round(defendant_share, 4),
        "commercial_or_tort": round(commercial_or_tort, 2),
        "plaintiff_recovery": round(plaintiff_recovery, 2),
        "has_commercial": bool(has_commercial),
        "note": (
            "交强险在分项限额内先行赔付，超出部分按侵权责任比例"
            f"（被告承担 {defendant_share:.0%}）由"
            + ("商业三者险" if has_commercial else "侵权人") + "承担。"
        ),
    }


# ============================================================
# 七、案件繁简分流建议
# ============================================================

def route_case(item_results: list, evidence_strength: dict) -> dict:
    """
    案件繁简分流建议。

    规则刚性主导 → 快审/调解通道
    弹性裁量主导且证据薄弱 → 精细审理通道
    """
    total = sum(r["award"] for r in item_results) or 1.0
    statutory = sum(r["award"] for r in item_results if r["category"] == CAT_STATUTORY)
    elastic = sum(r["award"] for r in item_results if r["category"] == CAT_ELASTIC)
    evidence = sum(r["award"] for r in item_results if r["category"] == CAT_EVIDENCE)

    rigid_ratio = statutory / total
    elastic_ratio = elastic / total

    weak = sum(1 for k in ELASTIC_ITEMS
               if (evidence_strength or {}).get(k, "full") != "full")

    if rigid_ratio >= 0.55:
        tag = "【快审/调解通道】规则刚性主导"
        reason = (f"法定公式类占比 {rigid_ratio:.0%}，裁判标准高度确定，"
                  "适宜快速审理或促成调解。")
    elif weak >= 3 and elastic_ratio >= 0.15:
        tag = "【精细审理通道】高裁量博弈案件"
        reason = (f"弹性裁量类占比 {elastic_ratio:.0%}，且有 {weak} 项证据薄弱，"
                  "自由裁量空间大，建议精细审理。")
    elif weak >= 5:
        tag = "【精细审理通道】高裁量博弈案件"
        reason = (f"共有 {weak} 项证据薄弱，争议焦点多，建议精细审理。")
    else:
        tag = "【标准审理通道】规则与裁量均衡"
        reason = "刚性规则与弹性裁量占比均衡，按常规程序审理。"

    return {
        "tag": tag,
        "reason": reason,
        "rigid_ratio": round(rigid_ratio, 4),
        "elastic_ratio": round(elastic_ratio, 4),
        "evidence_ratio": round(evidence / total, 4),
        "weak_evidence_count": weak,
    }


# ============================================================
# 八、顶层编排：混合引擎主流程
# ============================================================

def run_hybrid_engine(
    claim_amounts: dict,
    legal: dict,
    victim: dict,
    evidence: dict,
    evidence_strength: dict,
    model_support_rate: float,
    bench: dict | None = None,
) -> dict:
    """
    执行「法定规则 + 证据网关 + ResAtt-MLP」混合研判，返回逐项结果。

    Parameters
    ----------
    claim_amounts : dict   16 项原告主张金额
    legal : dict           liability_ratio / accident_type / 保险 / legal_missing
    victim : dict          age / hospital_days / injury_grade / is_death / dependents
    evidence : dict        4 项强证据判断题答案
    evidence_strength : dict  8 项弹性项证据强度
    model_support_rate : float  ResAtt-MLP 输出的案件支持率
    bench : dict | None    法定基准常数覆盖

    Returns
    -------
    dict  完整研判结果（供视图层直接 json 序列化）
    """
    bench = {**DEFAULT_BENCHMARKS, **(bench or {})}
    claim_amounts = {k: float(claim_amounts.get(k, 0) or 0) for k, *_ in ITEM_META}

    is_death = bool(victim.get("is_death", False))
    age = float(victim.get("age", 40) or 40)
    hospital_days = float(victim.get("hospital_days", 0) or 0)
    injury_grade = float(victim.get("injury_grade", 0) or 0)
    dependents = victim.get("dependents") or {}

    # ---- 1) 法定公式项 ----
    statutory = calc_statutory_amounts(
        age=age, hospital_days=hospital_days, injury_grade=injury_grade,
        is_death=is_death, dependents=dependents, bench=bench,
    )

    # ---- 2) 证据核验项 ----
    evidence_res = judge_evidence_items(claim_amounts, evidence)

    # ---- 3) 弹性裁量项 ----
    elastic_res = judge_elastic_items(
        claim_amounts, model_support_rate, evidence_strength,
    )

    # ---- 4) 汇总逐项结果 ----
    item_results = []
    property_needs_model = evidence_res["property_loss"]["needs_model"]

    for key, name, category, _grp in ITEM_META:
        claim = claim_amounts[key]
        row = {
            "key": key,
            "name": name,
            "category": category,
            "category_label": CATEGORY_LABELS[category],
            "claim": round(claim, 2),
            "support_rate": 0.0,
            "award": 0.0,
            "range_low": 0.0,
            "range_high": 0.0,
            "basis": "",
        }

        if category == CAT_STATUTORY:
            st = statutory[key]
            statutory_amt = st["amount"]
            # 原告未主张 → 0；主张高于法定值 → 取法定值
            if claim <= 0:
                award = 0.0
                rate = 0.0
                basis = st["basis"] + " 原告未主张该项，不计入。"
            else:
                award = min(claim, statutory_amt) if statutory_amt > 0 else 0.0
                rate = award / claim if claim > 0 else 0.0
                basis = st["basis"] + f" 法定标准 {statutory_amt:,.2f} 元"
                if statutory_amt > 0 and claim > statutory_amt:
                    basis += f"，原告主张 {claim:,.2f} 元超出法定标准，按法定值核定。"
                elif statutory_amt == 0:
                    basis += "，本案不适用该项。"
            row.update({
                "support_rate": round(rate, 4), "award": round(award, 2),
                "range_low": round(award, 2), "range_high": round(award, 2),
                "basis": basis.strip(),
                "statutory_amount": round(statutory_amt, 2),
                "formula": st["formula"],
            })

        elif category == CAT_EVIDENCE:
            ev = evidence_res[key]
            if ev["mode"] == "model" or (key == "property_loss" and property_needs_model):
                rate = model_support_rate
                award = claim * rate
                basis = ev["basis"]
            elif ev["mode"] == "full":
                award = max(0.0, claim - ev.get("deduction", 0.0))
                rate = award / claim if claim > 0 else 0.0
                basis = ev["basis"]
            else:  # zero
                award, rate = 0.0, 0.0
                basis = ev["basis"]
            row.update({
                "support_rate": round(rate, 4), "award": round(award, 2),
                "range_low": round(award * 0.9, 2) if award > 0 else 0.0,
                "range_high": round(award * 1.1, 2) if award > 0 else 0.0,
                "basis": basis,
            })

        else:  # CAT_ELASTIC
            el = elastic_res[key]
            rate = el["support_rate"]
            award = claim * rate
            row.update({
                "support_rate": round(rate, 4), "award": round(award, 2),
                "range_low": round(award * 0.85, 2) if award > 0 else 0.0,
                "range_high": round(award * 1.15, 2) if award > 0 else 0.0,
                "basis": el["basis"],
                "evidence_strength": (evidence_strength or {}).get(key, "full"),
            })

        item_results.append(row)

    # ---- 5) 汇总 ----
    total_claim = sum(r["claim"] for r in item_results)
    total_award = sum(r["award"] for r in item_results)
    hybrid_rate = total_award / total_claim if total_claim > 0 else 0.0

    # ---- 6) 交强险分摊 ----
    insurance = calc_insurance_apportionment(
        item_awards={r["key"]: r["award"] for r in item_results},
        liability_ratio=float(legal.get("liability_ratio", 0) or 0),
        has_compulsory=bool(legal.get("has_compulsory_insurance", 0)),
        has_commercial=bool(legal.get("has_commercial_insurance", 0)),
        legal_missing=bool(legal.get("legal_info_missing", False)),
        bench=bench,
    )

    # ---- 7) 繁简分流 ----
    routing = route_case(item_results, evidence_strength)

    return {
        "items": item_results,
        "total_claim": round(total_claim, 2),
        "total_award": round(total_award, 2),
        "hybrid_support_rate": round(hybrid_rate, 4),
        "model_support_rate": round(model_support_rate, 4),
        "statutory_amounts": {
            k: {
                "amount": v["amount"],
                "formula": v["formula"],
                "basis": v["basis"],
            } for k, v in statutory.items()
        },
        "insurance": insurance,
        "routing": routing,
    }
