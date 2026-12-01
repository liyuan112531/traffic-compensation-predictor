# API 参考

所有接口返回 JSON，UTF-8 编码。四个接口挂载在 `/chat1/` 前缀下。

> 字段级示例与设计动机见 [`technical_notes.md`](technical_notes.md)。

---

## `POST /chat1/api/predict/`

混合引擎研判。这是系统的主接口。

### 请求体

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `claim_amounts` | object | ✅ | 16 项主张金额，key 见下表，value 为数值 |
| `liability_ratio` | float | | 原告责任比例 `[0,1]`，0 = 对方全责 |
| `accident_type` | string | | `motor_vs_motor` / `motor_vs_nonmotor` / `motor_vs_pedestrian` / `unknown` |
| `has_compulsory_insurance` | 0/1 | | 是否有交强险 |
| `has_commercial_insurance` | 0/1 | | 是否有商业三者险 |
| `insurance_coverage` | string | | `both` / `compulsory_only` / `commercial_only` / `none_or_unknown` / `missing` |
| `legal_info_missing` | bool | | 为 `true` 时强制按缺失模式预测（保险 one-hot 四列全零） |
| `age` | float | | 受害人年龄，默认 40 |
| `hospital_days` | float | | 住院天数 |
| `injury_grade` | float | | 伤残等级 `1–10`，0 = 无伤残 |
| `is_death` | bool | | 是否致死 |
| `dependents` | object | | `{"count": 1, "years": 8}` |
| `evidence` | object | | 4 项强证据判断题答案，见下 |
| `evidence_strength` | object | | 8 项弹性项证据强度 `full` / `partial` / `none` |
| `benchmarks` | object | | 覆盖法定基准常数 |

**`claim_amounts` 的 16 个 key**

`medical` `followup_treatment` `meal_subsidy` `nutrition` `nursing` `lost_wage` `transport` `accommodation` `disability_comp` `disability_device` `death_comp` `funeral` `solace` `property_loss` `appraisal` `other`

**`evidence` 的结构**

```json
{
  "medical":            { "has_receipt": true, "violation_ratio": 0.05 },
  "followup_treatment": { "occurred_or_certain": true },
  "appraisal":          { "has_invoice": true },
  "property_loss":      { "voucher_level": "full" }
}
```

`property_loss.voucher_level` 取 `full` / `partial` / `none`。

### 请求示例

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
  "age": 42, "hospital_days": 24, "injury_grade": 8, "is_death": false,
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

### 响应

顶层字段：

| 字段 | 说明 |
|---|---|
| `success` | `true` 表示研判完成 |
| `items` | 16 项逐项结果，顺序与 `ITEM_META` 一致 |
| `total_claim` | 主张总额 |
| `total_award` | 核定赔偿总额 |
| `hybrid_support_rate` | 混合支持率 = `total_award / total_claim` |
| `model_support_rate` | ResAtt-MLP 输出的案件支持率 |
| `model_band` | `model_support_rate ± 0.15` 截断到 `[0,1]` |
| `statutory_amounts` | 4 项法定公式项的金额、公式与依据 |
| `insurance` | 交强险分摊测算 |
| `routing` | 繁简分流建议 |
| `method_note` | 是否按法律信息缺失模式预测 |
| `metrics_note` | 模型可靠性提示文案 |

`items` 单元：

| 字段 | 说明 |
|---|---|
| `key` / `name` | 项目标识与中文名 |
| `category` | `statutory` / `evidence` / `elastic` |
| `category_label` | `法定公式` / `证据核验` / `AI弹性裁量` |
| `claim` | 原告主张金额 |
| `support_rate` | 该项支持率 |
| `award` | 核定金额 |
| `range_low` / `range_high` | 浮动区间：证据核验项 ±10%，弹性项 ±15%，法定项无区间（上下界等于核定额） |
| `basis` | 法条依据或诊断说明 |
| `statutory_amount` / `formula` | 仅法定公式项有 |
| `evidence_strength` | 仅弹性项有 |

`insurance` 单元：

```json
{
  "available": true,
  "subtotals":          { "medical": 107400.0, "death": 401570.0, "property": 12000.0 },
  "compulsory_detail":  { "medical": 18000.0, "death": 180000.0, "property": 2000.0 },
  "compulsory":         200000.0,
  "excess":             320970.0,
  "defendant_share":    1.0,
  "commercial_or_tort": 320970.0,
  "plaintiff_recovery": 520970.0,
  "has_commercial":     true,
  "note": "交强险在分项限额内先行赔付，超出部分按侵权责任比例（被告承担 100%）由商业三者险承担。"
}
```

`legal_info_missing = true` 时 `available` 为 `false`，`plaintiff_recovery` 为 `null`，只展示损失核定总额。

### 错误响应

| 状态码 | 场景 | 响应体 |
|---|---|---|
| 400 | 请求体不是合法 JSON | `{"success": false, "error": "请求体不是有效的 JSON"}` |
| 400 | 主张总额为 0 | `{"success": false, "error": "所有赔偿项目的总金额为 0，无法研判。…"}` |
| 405 | 使用了非 POST 方法 | Django 默认 405 |
| 500 | 模型推理异常 | `{"success": false, "error": "模型推理失败：…"}` |
| 500 | 规则引擎异常 | `{"success": false, "error": "规则引擎执行失败：…"}` |

---

## `POST /chat1/api/statutory-benchmark/`

只做 4 项法定公式项的标准额试算，不涉及模型，响应快。前端「按法条公式自动测算主张额」按钮调用它。

### 请求体

```json
{
  "victim": {
    "age": 42, "hospital_days": 24, "injury_grade": 8,
    "is_death": false,
    "dependents": { "count": 1, "years": 8 }
  },
  "benchmarks": { "urban_disposable_income": 88650 }
}
```

### 响应

```json
{
  "success": true,
  "statutory": {
    "meal_subsidy":    { "amount": 2400.0, "formula": "…", "basis": "…" },
    "disability_comp": { "amount": 318570.0, "formula": "…", "basis": "…" },
    "death_comp":      { "amount": 0.0, "formula": "…", "basis": "…" },
    "funeral":         { "amount": 0.0, "formula": "…", "basis": "…" }
  }
}
```

具体金额随 `age`、`hospital_days`、`injury_grade`、`is_death`、`dependents` 与 `benchmarks` 变化。4 个 key 恒存在，不适用时 `amount` 为 0。

---

## `GET /chat1/api/demo-case/`

返回内置案例预设，供一键演示。

### 查询参数

`type`：`rigid`（高支持率刚性案）/ `weak`（低支持率证据缺失案）/ `complex`（复杂伤残裁量案）。缺省为 `rigid`。

### 响应

```json
{
  "success": true,
  "case": {
    "name": "高支持率刚性案",
    "desc": "重伤致残、证据完备、保险齐全，法定公式主导，预期进入快审通道",
    "payload": { "...": "结构与 /api/predict/ 请求体一致" }
  }
}
```

未知 `type` 返回 404 与 `{"success": false, "error": "未知的案例类型"}`。

---

## `POST /chat1/api/save-comp-field/`

把任意 JSON 字段并入当前会话的 `comp_fields`，用于兼容主项目的增量填写流程。

### 请求体

任意 JSON 对象，例如 `{"injury_grade": 8}`。

### 响应

```json
{ "rerobot": "<p>✅ 已保存字段信息。当前已收集 1 项。</p>" }
```

请求体非法时返回 400。

---

## 并发与性能

- 模型在首次请求时惰性加载，之后以模块级单例复用；首次研判约 2–5 秒（含权重读盘），后续为毫秒级。
- 推理固定使用 CPU，不占用 GPU。
- 视图中的 `_model_loader` 是进程内全局变量，多进程部署（如 gunicorn 多 worker）时每个进程各持一份，属预期行为。
