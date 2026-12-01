# 技术说明

## 一、为什么需要双引擎

纯神经网络预测 16 项赔偿金时存在系统性偏差：缺乏法定公式先验，且无法获知发票证据的有无，导致**向均值收缩**——高支持率的刚性项（如残疾赔偿金）被低估，无证据支撑的低支持率项被高估。

实测 ResAtt-MLP 在测试集上 R² 仅 0.047，预测值标准差是真实值的 51%。因此引入法定规则引擎，按法律属性将 16 项三分处理：

| 类别 | 项数 | 处理方式 |
|------|------|----------|
| 法定公式刚性类 | 4 | 直接套用法条公式，支持率 100% |
| 强证据核验类 | 4 | 证据判断题门控，无证据直接驳回 |
| ResAtt-MLP 弹性类 | 8 | 模型预测 + 证据强度软约束 |

## 二、架构

```
请求 ──► views.predict
         │
         ├─► inference/  (深度学习侧，独立可调用)
         │     build_features ──► 59 维特征
         │     scaler.transform
         │     ResAtt-MLP Top-3 Ensemble
         │     输出：案件整体支持率
         │
         └─► chat1/statutory_engine.py  (法定规则侧)
               calc_statutory_amounts        法条公式计算
               judge_evidence_items          证据链门控
               judge_elastic_items           模型率 + 证据软约束
               calc_insurance_apportionment  交强险分摊
               route_case                    繁简分流建议
               └─► 16 项逐项核定结果
```

`inference/` 与 `statutory_engine.py` 完全解耦，前者可单独 import 用于其他场景。

## 三、法定公式

### 基准常数（默认北京市口径）

| 参数 | 默认值 |
|------|--------|
| 城镇居民人均可支配收入 | 88,650 元/年 |
| 城镇居民人均消费支出 | 50,897 元/年 |
| 职工月平均工资 | 11,937 元/月 |
| 住院伙食补助费 | 100 元/天 |
| 交强险医疗费用限额 | 18,000 元 |
| 交强险死亡伤残限额 | 180,000 元 |
| 交强险财产损失限额 | 2,000 元 |

页面顶部「法定赔偿基准参数」模态框可覆盖，按受诉法院所在地调整。

### 计算公式

**住院伙食补助费** = 每日标准 × 住院天数

**残疾赔偿金** = 城镇居民人均可支配收入 × 计算年限 × 伤残系数 + 被扶养人生活费

**死亡赔偿金** = 城镇居民人均可支配收入 × 计算年限 + 被扶养人生活费

**丧葬费** = 职工月平均工资 × 6

**被扶养人生活费** = 城镇居民人均消费支出 × 扶养年限 × 伤残系数 ÷ 扶养人数

### 年限规则（法释〔2022〕14号第12条）

60 周岁以下按 20 年；60 周岁以上每增加 1 岁减少 1 年；75 周岁以上按 5 年。

### 伤残系数

1 级 = 100%，逐级递减 10%，10 级 = 10%。无伤残为 0。

### 核定规则

原告主张金额高于法定公式值时，取法定公式值；原告未主张则取 0。

## 四、证据链门控

| 项目 | 问题 | 否的后果 |
|------|------|----------|
| 医疗费 | 是否持正规医疗票据及诊断证明 | 置 0（证据缺失驳回） |
| 医疗费 | 票据中是否含无医嘱外购药 | 按比例扣减 |
| 后续治疗费 | 是否已实际发生或有"必然发生"鉴定 | 置 0，提示另行起诉 |
| 鉴定/评估费 | 是否有正式发票且结论被采信 | 置 0 |
| 财产损失 | 凭证完整度 | 完整→全额；部分→模型预测；无→置 0 |

后续治疗费依据法释〔2022〕14号第6条：可待实际发生后另行起诉；经鉴定确定必然发生的，可一并赔偿。

## 五、弹性裁量项

八项以模型输出的案件支持率为基准，叠加证据完整度软约束：

| 证据强度 | 系数 |
|----------|------|
| 完整 | 1.00 |
| 部分 | 0.85 |
| 无 | 0.65 |

**精神损害抚慰金特殊处理**：对系数开平方（无证据时降至 0.81 而非 0.65），因该项本就属法官自由裁量范畴，不受票据直接影响。

浮动区间：证据核验项 ±10%，弹性裁量项 ±15%，法定公式项无区间。

## 六、交强险分摊

```
原告获赔 = 交强险赔付（分项限额内，不区分责任）
         + (核定损失 - 交强险赔付) × (1 - 原告责任比例)
```

交强险先行赔付，分医疗费用、死亡伤残、财产损失三类限额。超出部分按侵权责任比例由商业险或侵权人承担。

法律信息缺失时不做分摊测算，仅展示损失核定总额。

## 七、繁简分流判定

依次判定：

1. 法定公式类金额占比 ≥ 55% → **【快审/调解通道】规则刚性主导**
2. 弹性项证据薄弱 ≥ 3 项且弹性类占比 ≥ 15% → **【精细审理通道】**
3. 证据薄弱 ≥ 5 项 → **【精细审理通道】**
4. 其余 → **【标准审理通道】**

## 八、⚠️ missing 与 none_or_unknown 的严格区分

这是本项目最易出错之处。训练数据中约 20.5% 的样本法律信息整体缺失，表现为责任比例、伤残等级、保险四列同时为 0。

- `none_or_unknown`：明确判定为"无保险/未知"，`insurance_coverage_none_or_unknown` 置 1
- `missing`：判决书未提取到法律信息，保险四列**全零**

两者在标准化空间相差约 2 个标准差，混淆会导致预测偏移。前端用独立的「法律信息整体缺失」开关表达。

## 九、模型性能

ResAtt-MLP 在测试集（n=292）的实测表现：

| 指标 | 值 |
|------|-----|
| MAE | 0.2466 |
| RMSE | 0.3257 |
| SMAPE | 0.5038 |
| WAPE | 0.3995 |
| R² | 0.0466 |

模型相对"永远预测全局均值"的基线（MAE 0.286）提升 13.7%，应定位为**量级参考**而非精确预测。这正是引入法定规则引擎的动机。

## 十、API 文档

### `GET /chat1/compensation-start/`

渲染赔偿预测工作台页面。

### `POST /chat1/api/predict/`

**请求：**

```json
{
  "claim_amounts": {
    "medical": 86000, "followup_treatment": 12000,
    "meal_subsidy": 2400, "nutrition": 6000, "nursing": 18000,
    "lost_wage": 45000, "transport": 3000, "accommodation": 1500,
    "disability_comp": 318570, "disability_device": 8000,
    "death_comp": 0, "funeral": 0, "solace": 50000,
    "property_loss": 12000, "appraisal": 6000, "other": 2000
  },
  "liability_ratio": 0.0,
  "accident_type": "motor_vs_nonmotor",
  "has_compulsory_insurance": 1,
  "has_commercial_insurance": 1,
  "insurance_coverage": "both",
  "legal_info_missing": false,
  "age": 42,
  "hospital_days": 24,
  "injury_grade": 8,
  "is_death": false,
  "dependents": { "count": 1, "years": 8 },
  "evidence": {
    "medical": { "has_receipt": true, "violation_ratio": 0.0 },
    "followup_treatment": { "occurred_or_certain": true },
    "appraisal": { "has_invoice": true },
    "property_loss": { "voucher_level": "full" }
  },
  "evidence_strength": { "nursing": "full", "lost_wage": "partial" },
  "benchmarks": { "urban_disposable_income": 88650 }
}
```

**响应：**

```json
{
  "success": true,
  "items": [
    {
      "key": "medical", "name": "医疗费",
      "category": "evidence", "category_label": "证据核验",
      "claim": 86000.0, "support_rate": 1.0, "award": 86000.0,
      "range_low": 77400.0, "range_high": 94600.0,
      "basis": "持正规医疗票据，按票据金额核定支持。"
    }
  ],
  "total_claim": 570470.0,
  "total_award": 520647.8,
  "hybrid_support_rate": 0.9127,
  "model_support_rate": 0.627,
  "model_band": [0.477, 0.777],
  "insurance": {
    "available": true,
    "compulsory": 200000.0,
    "excess": 320647.8,
    "plaintiff_recovery": 520647.8
  },
  "routing": {
    "tag": "【快审/调解通道】规则刚性主导",
    "reason": "法定公式类占比 61%…"
  }
}
```

### `POST /chat1/api/statutory-benchmark/`

按年龄、住院天数、伤残等级、是否死亡、被扶养人，返回 4 项法定公式项的标准金额。

### `GET /chat1/api/demo-case/?type=rigid|weak|complex`

三个预设案例：高支持率刚性案、低支持率证据缺失案、复杂伤残裁量案。

## 十一、合并到主项目

1. 复制 `chat1/`、`inference/`、`model_files/` 到主项目根目录
2. `INSTALLED_APPS` 加入 `'chat1'`
3. 主 `urls.py` 加入 `path('chat1/', include('chat1.urls'))`
4. `settings.py` 加入 `MODEL_FILES_DIR = BASE_DIR / 'model_files'`
5. 复制 `static/css/compensation.css` 和 `static/js/compensation.js`

**注意**：模板使用 `{% url 'predict' %}` 这类全局命名。若主项目有其他同名 URL 会冲突，建议给 `chat1/urls.py` 加 `app_name = 'chat1'`，模板改为 `{% url 'chat1:predict' %}`。

## 十二、法条依据

《最高人民法院关于审理人身损害赔偿案件适用法律若干问题的解释》（法释〔2022〕14号）

- 第 6 条：后续治疗费可待实际发生后另行起诉；经鉴定必然发生的可一并赔偿
- 第 10 条：住院伙食补助费参照当地国家机关一般工作人员出差伙食补助标准
- 第 12 条：残疾赔偿金按城镇居民人均可支配收入 × 年限 × 伤残系数
- 第 14 条：丧葬费按职工月平均工资 × 6 个月
- 第 15 条：死亡赔偿金按城镇居民人均可支配收入 × 年限
