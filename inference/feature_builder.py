"""
特征工程模块 —— 将用户输入的原始数据转换为 59 维模型特征。

输入：
  16项赔偿项目金额 + 法律责任信息

输出：
  59 维标准化特征向量（符合 training pipeline 中 scaler 的输入格式）

特征列表（共59维，与 processed_data/feature_names.json 一致）：
  1-16   : {item}_has          —— 是否主张该项
  17-32  : {item}_ratio        —— 该项占总主张的比例
  33     : n_items_claimed     —— 主张项目数
  34-41  : log transforms      —— log1p 变换（8项）
  42-45  : damage type flags   —— 主要损失类型指示
  46-59  : legal features      —— 责任、伤残、保险、事故类型等
"""
import numpy as np

# 16 项赔偿项目（顺序与训练时一致）
CLAIM_ITEMS = [
    "medical", "followup_treatment", "meal_subsidy", "nutrition",
    "nursing", "lost_wage", "transport", "accommodation",
    "disability_comp", "disability_device", "death_comp", "funeral",
    "solace", "property_loss", "appraisal", "other",
]

# 需要做 log 变换的关键项目
LOG_ITEMS = ["medical", "nursing", "lost_wage", "disability_comp",
             "solace", "transport", "property_loss"]

# 特征输出顺序（必须与训练时 scaler 的列顺序完全一致）
FEATURE_ORDER = [
    "medical_has", "followup_treatment_has", "meal_subsidy_has", "nutrition_has",
    "nursing_has", "lost_wage_has", "transport_has", "accommodation_has",
    "disability_comp_has", "disability_device_has", "death_comp_has", "funeral_has",
    "solace_has", "property_loss_has", "appraisal_has", "other_has",
    "medical_ratio", "followup_treatment_ratio", "meal_subsidy_ratio",
    "nutrition_ratio", "nursing_ratio", "lost_wage_ratio", "transport_ratio",
    "accommodation_ratio", "disability_comp_ratio", "disability_device_ratio",
    "death_comp_ratio", "funeral_ratio", "solace_ratio", "property_loss_ratio",
    "appraisal_ratio", "other_ratio",
    "n_items_claimed",
    "log_total_claim",
    "log_medical_claim", "log_nursing_claim", "log_lost_wage_claim",
    "log_disability_comp_claim", "log_solace_claim", "log_transport_claim",
    "log_property_loss_claim",
    "is_mainly_medical", "is_mainly_disability", "is_mainly_lost_wage",
    "is_mainly_property",
    "liability_ratio", "injury_grade",
    "has_compulsory_insurance", "has_commercial_insurance",
    "accident_type_motor_vs_motor", "accident_type_motor_vs_nonmotor",
    "accident_type_unknown",
    "insurance_coverage_both", "insurance_coverage_commercial_only",
    "insurance_coverage_compulsory_only", "insurance_coverage_none_or_unknown",
    "has_injury",
    "liability_x_log_claim", "liability_x_injury",
]


def build_features(
    claim_amounts: dict,
    liability_ratio: float = 0.0,
    injury_grade: float = 0.0,
    has_compulsory_insurance: int = 0,
    has_commercial_insurance: int = 0,
    accident_type: str = "unknown",
    insurance_coverage: str = "none_or_unknown",
) -> dict:
    """
    根据原始输入构建 59 维特征字典。

    Parameters
    ----------
    claim_amounts : dict
        16 项赔偿项目的原告主张金额，key 为英文短名，value 为 float。
        例如: {"medical": 50000, "nursing": 12000, ...}
    liability_ratio : float
        责任比例 [0, 1]，原告方责任。0=对方全责，1=原告全责。
    injury_grade : float
        伤残等级 (1-10, 1最重)，0=无伤残。
    has_compulsory_insurance : int
        是否有交强险 (0/1)。
    has_commercial_insurance : int
        是否有商业险 (0/1)。
    accident_type : str
        事故类型: "motor_vs_motor", "motor_vs_nonmotor",
                  "motor_vs_pedestrian", "unknown"
    insurance_coverage : str
        保险覆盖: "both", "compulsory_only", "commercial_only",
                  "none_or_unknown", 或 "missing"（法律信息整体缺失）

        ⚠️ 重要区分（与训练数据编码保持一致）:
        - "none_or_unknown": 判定为"无保险/未知"，one-hot 第4列置 1
        - "missing": 判决书未提取到法律信息，四列全置 0
        训练集中约 20.5% 的样本属于 "missing" 模式（四列全零、
        责任比例与伤残等级同时为 0），二者在标准化空间相差约 2 个标准差。

    Returns
    -------
    dict
        59 维特征字典，键名与 FEATURE_ORDER 一致。
    """
    feat = {}

    # ---- 1. 16 项 _has 和 _ratio ----
    amounts = {}
    for item in CLAIM_ITEMS:
        val = float(claim_amounts.get(item, 0) or 0)
        amounts[item] = val
        feat[f"{item}_has"] = 1.0 if val > 0 else 0.0

    total_claim = sum(amounts.values())
    for item in CLAIM_ITEMS:
        feat[f"{item}_ratio"] = (
            amounts[item] / total_claim if total_claim > 0 else 0.0
        )

    # ---- 2. n_items_claimed ----
    feat["n_items_claimed"] = float(sum(1 for v in amounts.values() if v > 0))

    # ---- 3. log transforms ----
    feat["log_total_claim"] = np.log1p(total_claim)
    for item in LOG_ITEMS:
        feat[f"log_{item}_claim"] = np.log1p(amounts.get(item, 0))

    # ---- 4. damage type indicators ----
    feat["is_mainly_medical"] = 1.0 if feat.get("medical_ratio", 0) > 0.4 else 0.0
    feat["is_mainly_disability"] = 1.0 if feat.get("disability_comp_ratio", 0) > 0.3 else 0.0
    feat["is_mainly_lost_wage"] = 1.0 if feat.get("lost_wage_ratio", 0) > 0.3 else 0.0
    feat["is_mainly_property"] = 1.0 if feat.get("property_loss_ratio", 0) > 0.3 else 0.0

    # ---- 5. legal features ----
    feat["liability_ratio"] = float(liability_ratio)
    feat["injury_grade"] = float(injury_grade)
    feat["has_compulsory_insurance"] = float(has_compulsory_insurance)
    feat["has_commercial_insurance"] = float(has_commercial_insurance)

    # accident_type one-hot
    feat["accident_type_motor_vs_motor"] = 1.0 if accident_type == "motor_vs_motor" else 0.0
    feat["accident_type_motor_vs_nonmotor"] = 1.0 if accident_type == "motor_vs_nonmotor" else 0.0
    feat["accident_type_unknown"] = 1.0 if accident_type == "unknown" else 0.0
    # motor_vs_pedestrian is the reference category (all zeros)

    # insurance_coverage one-hot
    # 注意: "missing"(法律信息缺失) 四列全零，与 None 类区分开
    feat["insurance_coverage_both"] = 1.0 if insurance_coverage == "both" else 0.0
    feat["insurance_coverage_commercial_only"] = 1.0 if insurance_coverage == "commercial_only" else 0.0
    feat["insurance_coverage_compulsory_only"] = 1.0 if insurance_coverage == "compulsory_only" else 0.0
    feat["insurance_coverage_none_or_unknown"] = 1.0 if insurance_coverage == "none_or_unknown" else 0.0

    # ---- 6. derived interaction features ----
    feat["has_injury"] = 1.0 if injury_grade > 0 else 0.0
    feat["liability_x_log_claim"] = liability_ratio * feat["log_total_claim"]
    feat["liability_x_injury"] = liability_ratio * injury_grade

    # ---- 7. 按 FEATURE_ORDER 输出有序 dict ----
    ordered = {k: feat.get(k, 0.0) for k in FEATURE_ORDER}
    return ordered


def build_feature_array(features: dict) -> np.ndarray:
    """
    将特征字典转为 numpy array（1 行 × 59 列），供 scaler 使用。

    Parameters
    ----------
    features : dict
        build_features() 的输出。

    Returns
    -------
    np.ndarray
        形状 (1, 59)，dtype=float32。
    """
    vals = [features[k] for k in FEATURE_ORDER]
    return np.array(vals, dtype=np.float32).reshape(1, -1)
