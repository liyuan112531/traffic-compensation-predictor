"""
赔偿预测模块的视图函数 —— 双引擎混合架构。

    请求 ──► views.predict
              │
              ├─► inference/           (深度学习侧，不做任何修改)
              │     build_features → scaler.transform → ResAtt-MLP Ensemble
              │     输出：案件整体支持率 model_support_rate
              │
              └─► statutory_engine/    (法定规则侧)
                    run_hybrid_engine(claim, legal, victim, evidence,
                                      evidence_strength, model_support_rate)
                    输出：16 项逐项核定 + 交强险分摊 + 繁简分流建议

页面路由：
  GET  /chat1/compensation-start/    赔偿预测工作台
  POST /chat1/api/predict/           混合引擎研判
  POST /chat1/api/statutory-benchmark/ 法定标准额试算（前端一键填入）
  GET  /chat1/api/demo-case/         典型案例预设
"""
import json
import logging

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from inference import build_features, build_feature_array, ModelLoader, CLAIM_ITEMS
from . import statutory_engine as se

logger = logging.getLogger(__name__)

# ========================================
# 全局模型（模块级单例，首次加载后复用）
# ========================================
_model_loader = None


def get_model():
    """惰性加载 ResAtt-MLP ensemble 模型。"""
    global _model_loader
    if _model_loader is None:
        model_dir = str(settings.MODEL_FILES_DIR)
        _model_loader = ModelLoader(model_dir)
        _model_loader.load()
        logger.info("ResAtt-MLP ensemble models loaded successfully.")
    return _model_loader


# ========================================
# 页面视图
# ========================================

def compensation_start(request):
    """赔偿预测工作台页面。"""
    items = [
        ("medical", "医疗费", "evidence"),
        ("followup_treatment", "后续治疗费", "evidence"),
        ("meal_subsidy", "住院伙食补助费", "statutory"),
        ("nutrition", "营养费", "elastic"),
        ("nursing", "护理费", "elastic"),
        ("lost_wage", "误工费/停运损失", "elastic"),
        ("transport", "交通费", "elastic"),
        ("accommodation", "住宿费", "elastic"),
        ("disability_comp", "残疾赔偿金(含被扶养人生活费)", "statutory"),
        ("disability_device", "残疾辅助器具费", "elastic"),
        ("death_comp", "死亡赔偿金", "statutory"),
        ("funeral", "丧葬费", "statutory"),
        ("solace", "精神损害抚慰金", "elastic"),
        ("property_loss", "财产损失", "evidence"),
        ("appraisal", "鉴定/评估费", "evidence"),
        ("other", "其他费用", "elastic"),
    ]
    context = {
        "claim_items_display": items,
        "statutory_items": [x for x in items if x[2] == "statutory"],
        "evidence_items": [x for x in items if x[2] == "evidence"],
        "elastic_items": [x for x in items if x[2] == "elastic"],
        "benchmarks": se.DEFAULT_BENCHMARKS,
    }
    return render(request, "chat1/compensation_start.html", context)


# ========================================
# 工具：从请求中解析结构化输入
# ========================================

def _parse_payload(data):
    """把前端 JSON 拆成 inference / statutory_engine 需要的结构。"""
    claim_amounts = {
        k: float((data.get("claim_amounts") or {}).get(k, 0) or 0)
        for k in CLAIM_ITEMS
    }

    legal = {
        "liability_ratio": float(data.get("liability_ratio", 0) or 0),
        "has_compulsory_insurance": int(data.get("has_compulsory_insurance", 0) or 0),
        "has_commercial_insurance": int(data.get("has_commercial_insurance", 0) or 0),
        "accident_type": str(data.get("accident_type", "unknown")),
        "insurance_coverage": str(data.get("insurance_coverage", "missing")),
        "legal_info_missing": bool(data.get("legal_info_missing", False)),
    }
    # 法律信息缺失 → 保险 one-hot 全零（与训练数据缺失模式一致）
    if legal["legal_info_missing"]:
        legal["insurance_coverage"] = "missing"

    victim = {
        "age": float(data.get("age", 40) or 40),
        "hospital_days": float(data.get("hospital_days", 0) or 0),
        "injury_grade": float(data.get("injury_grade", 0) or 0),
        "is_death": bool(data.get("is_death", False)),
        "dependents": data.get("dependents") or {},
    }

    evidence = data.get("evidence") or {}
    evidence_strength = data.get("evidence_strength") or {}
    bench = data.get("benchmarks") or {}

    return claim_amounts, legal, victim, evidence, evidence_strength, bench


def _model_support_rate(claim_amounts, legal, victim):
    """
    调用 inference/ 推理包获取 ResAtt-MLP 案件支持率。

    ⚠️ 此处只调用，不修改 inference/ 内部逻辑。
    """
    feats = build_features(
        claim_amounts=claim_amounts,
        liability_ratio=legal["liability_ratio"],
        injury_grade=victim["injury_grade"],
        has_compulsory_insurance=legal["has_compulsory_insurance"],
        has_commercial_insurance=legal["has_commercial_insurance"],
        accident_type=legal["accident_type"],
        insurance_coverage=legal["insurance_coverage"],
    )
    arr = build_feature_array(feats)          # (1, 59)

    loader = get_model()
    X = loader.scaler.transform(arr)          # (1, 59) 标准化
    return float(loader.predict(X))


# ========================================
# API：混合引擎研判
# ========================================

@csrf_exempt
@require_http_methods(["POST"])
def predict(request):
    """
    POST /chat1/api/predict/

    请求体::

        {
          "claim_amounts": {"medical": 50000, ...},
          "liability_ratio": 0.3,
          "accident_type": "motor_vs_nonmotor",
          "has_compulsory_insurance": 1,
          "has_commercial_insurance": 0,
          "insurance_coverage": "compulsory_only",
          "legal_info_missing": false,
          "age": 45, "hospital_days": 20, "injury_grade": 8, "is_death": false,
          "dependents": {"count": 1, "years": 10},
          "evidence": {
            "medical": {"has_receipt": true, "violation_ratio": 0.05},
            "followup_treatment": {"occurred_or_certain": true},
            "appraisal": {"has_invoice": true},
            "property_loss": {"voucher_level": "full"}
          },
          "evidence_strength": {"nursing": "full", "lost_wage": "partial", ...},
          "benchmarks": {"urban_disposable_income": 88650}
        }
    """
    try:
        data = json.loads(request.body or b"{}")
    except json.JSONDecodeError:
        return JsonResponse({"success": False, "error": "请求体不是有效的 JSON"},
                            status=400)

    claim_amounts, legal, victim, evidence, evidence_strength, bench = \
        _parse_payload(data)

    total_claim = sum(claim_amounts.values())
    if total_claim <= 0:
        return JsonResponse({
            "success": False,
            "error": "所有赔偿项目的总金额为 0，无法研判。请至少填写一项主张金额。",
        }, status=400)

    # ---- 1) 深度学习侧：模型支持率 ----
    try:
        model_rate = _model_support_rate(claim_amounts, legal, victim)
    except Exception as exc:  # noqa: BLE001
        logger.exception("ResAtt-MLP 推理失败")
        return JsonResponse({
            "success": False,
            "error": f"模型推理失败：{exc}",
        }, status=500)

    # ---- 2) 规则侧：混合引擎编排 ----
    try:
        result = se.run_hybrid_engine(
            claim_amounts=claim_amounts,
            legal=legal,
            victim=victim,
            evidence=evidence,
            evidence_strength=evidence_strength,
            model_support_rate=model_rate,
            bench=bench,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("法定规则引擎执行失败")
        return JsonResponse({
            "success": False,
            "error": f"规则引擎执行失败：{exc}",
        }, status=500)

    # ---- 3) 组装响应 ----
    result.update({
        "success": True,
        "model_support_rate": round(model_rate, 4),
        "model_band": [
            round(max(0.0, model_rate - 0.15), 4),
            round(min(1.0, model_rate + 0.15), 4),
        ],
        "method_note": (
            "法律信息整体缺失，按缺失模式预测（保险四列 one-hot 全零）"
            if legal["legal_info_missing"] else "已使用完整法律特征"
        ),
        "metrics_note": (
            "ResAtt-MLP：test n=292，MAE≈0.247，SMAPE≈0.504，WAPE≈0.400。"
            "模型输出用作量级参考，刚性项以法定公式为准。"
        ),
    })
    return JsonResponse(result)


# ========================================
# API：法定标准额试算（前端「一键填入」）
# ========================================

@csrf_exempt
@require_http_methods(["POST"])
def statutory_benchmark(request):
    """
    POST /chat1/api/statutory-benchmark/

    根据年龄 / 住院天数 / 伤残等级 / 是否死亡 / 被扶养人，
    返回 4 项法定公式项的法定标准金额，供前端「按法条自动测算主张额」。
    """
    try:
        data = json.loads(request.body or b"{}")
    except json.JSONDecodeError:
        return JsonResponse({"success": False, "error": "请求体不是有效的 JSON"},
                            status=400)

    bench = data.get("benchmarks") or {}
    victim = data.get("victim") or {}

    amounts = se.calc_statutory_amounts(
        age=float(victim.get("age", 40) or 40),
        hospital_days=float(victim.get("hospital_days", 0) or 0),
        injury_grade=float(victim.get("injury_grade", 0) or 0),
        is_death=bool(victim.get("is_death", False)),
        dependents=victim.get("dependents") or {},
        bench=bench,
    )
    return JsonResponse({"success": True, "statutory": amounts})


# ========================================
# API：典型案例预设（答辩演示用）
# ========================================

DEMO_CASES = {
    "rigid": {
        "name": "高支持率刚性案",
        "desc": "重伤致残、证据完备、保险齐全，法定公式主导，预期进入快审通道",
        "payload": {
            "claim_amounts": {
                "medical": 86000, "followup_treatment": 12000,
                "meal_subsidy": 2400, "nutrition": 6000, "nursing": 18000,
                "lost_wage": 45000, "transport": 3000, "accommodation": 1500,
                "disability_comp": 318570, "disability_device": 8000,
                "death_comp": 0, "funeral": 0,
                "solace": 50000, "property_loss": 12000,
                "appraisal": 6000, "other": 2000,
            },
            "liability_ratio": 0.0,
            "accident_type": "motor_vs_nonmotor",
            "has_compulsory_insurance": 1,
            "has_commercial_insurance": 1,
            "insurance_coverage": "both",
            "legal_info_missing": False,
            "age": 42, "hospital_days": 24, "injury_grade": 8, "is_death": False,
            "dependents": {"count": 1, "years": 8},
            "evidence": {
                "medical": {"has_receipt": True, "violation_ratio": 0.0},
                "followup_treatment": {"occurred_or_certain": True},
                "appraisal": {"has_invoice": True},
                "property_loss": {"voucher_level": "full"},
            },
            "evidence_strength": {
                "nutrition": "full", "nursing": "full", "lost_wage": "full",
                "transport": "full", "accommodation": "full",
                "disability_device": "full", "other": "full",
            },
        },
    },
    "weak": {
        "name": "低支持率证据缺失案",
        "desc": "医疗无正规票据、后续治疗费未实际发生、财产无凭证，规则引擎大量驳回",
        "payload": {
            "claim_amounts": {
                "medical": 68000, "followup_treatment": 25000,
                "meal_subsidy": 1500, "nutrition": 5000, "nursing": 12000,
                "lost_wage": 38000, "transport": 4000, "accommodation": 2000,
                "disability_comp": 0, "disability_device": 0,
                "death_comp": 0, "funeral": 0,
                "solace": 30000, "property_loss": 18000,
                "appraisal": 4000, "other": 8000,
            },
            "liability_ratio": 0.3,
            "accident_type": "motor_vs_motor",
            "has_compulsory_insurance": 1,
            "has_commercial_insurance": 0,
            "insurance_coverage": "compulsory_only",
            "legal_info_missing": False,
            "age": 35, "hospital_days": 15, "injury_grade": 0, "is_death": False,
            "dependents": {"count": 0, "years": 0},
            "evidence": {
                "medical": {"has_receipt": False, "violation_ratio": 0.0},
                "followup_treatment": {"occurred_or_certain": False},
                "appraisal": {"has_invoice": False},
                "property_loss": {"voucher_level": "none"},
            },
            "evidence_strength": {
                "nutrition": "none", "nursing": "none", "lost_wage": "none",
                "transport": "none", "accommodation": "none",
                "disability_device": "none", "other": "none",
            },
        },
    },
    "complex": {
        "name": "复杂伤残裁量案",
        "desc": "高龄受害人、多级伤残、被扶养人多人、部分证据不全，裁量空间大",
        "payload": {
            "claim_amounts": {
                "medical": 145000, "followup_treatment": 30000,
                "meal_subsidy": 4200, "nutrition": 9000, "nursing": 42000,
                "lost_wage": 28000, "transport": 6000, "accommodation": 4500,
                "disability_comp": 260000, "disability_device": 15000,
                "death_comp": 0, "funeral": 0,
                "solace": 80000, "property_loss": 25000,
                "appraisal": 8000, "other": 12000,
            },
            "liability_ratio": 0.5,
            "accident_type": "motor_vs_pedestrian",
            "has_compulsory_insurance": 1,
            "has_commercial_insurance": 1,
            "insurance_coverage": "both",
            "legal_info_missing": False,
            "age": 68, "hospital_days": 42, "injury_grade": 5, "is_death": False,
            "dependents": {"count": 2, "years": 6},
            "evidence": {
                "medical": {"has_receipt": True, "violation_ratio": 0.08},
                "followup_treatment": {"occurred_or_certain": True},
                "appraisal": {"has_invoice": True},
                "property_loss": {"voucher_level": "partial"},
            },
            "evidence_strength": {
                "nutrition": "partial", "nursing": "full", "lost_wage": "partial",
                "transport": "partial", "accommodation": "full",
                "disability_device": "full", "other": "partial",
            },
        },
    },
}


@require_http_methods(["GET"])
def demo_case(request):
    """GET /chat1/api/demo-case/?type=rigid|weak|complex"""
    key = request.GET.get("type", "rigid")
    case = DEMO_CASES.get(key)
    if not case:
        return JsonResponse({"success": False, "error": "未知的案例类型"}, status=404)
    return JsonResponse({"success": True, "case": case})


# ========================================
# 兼容：单字段保存（保留原有接口）
# ========================================

@csrf_exempt
@require_http_methods(["POST"])
def save_comp_field(request):
    """兼容主项目 room.js 的增量填写流程。"""
    try:
        data = json.loads(request.body or b"{}")
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON"}, status=400)

    stored = request.session.get("comp_fields", {})
    stored.update(data)
    request.session["comp_fields"] = stored

    return JsonResponse({
        "rerobot": f"<p>✅ 已保存字段信息。当前已收集 {len(stored)} 项。</p>",
    })
