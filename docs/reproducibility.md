# 复现说明

## 一句话概括

本仓库支持**方法学复现**（methodological reproducibility）：读者可以审查并执行完整的推理与规则编排链路。本仓库**不支持**论文数值的精确复现（exact numerical reproducibility），因为训练与评测语料未随仓库分发。

这个区别很重要，请在使用本仓库的成果时如实表述。

## 复现分级

| 层级 | 能否做到 | 说明 |
|---|---|---|
| 代码可执行 | ✅ | 克隆后 `python run.py` 即可跑通完整演示 |
| 推理链路可审查 | ✅ | 59 维特征构建、scaler、ensemble 前向全部可读可调试 |
| 规则引擎行为可验证 | ✅ | 给定输入，16 项核定结果确定且可单元测试 |
| 演示案例结果可重现 | ✅ | 三个预设案例的输出在同一权重下逐位一致 |
| 论文表格数值可重算 | ❌ | 缺测试集，MAE/RMSE/SMAPE/WAPE/R² 无法重算 |
| 逐案预测/SHAP 可重现 | ❌ | 缺逐案特征矩阵 |

## 环境

开发与验证使用的环境：

| 组件 | 版本 |
|---|---|
| Python | 3.14.3 |
| Django | 5.2.18 |
| torch | 2.15.0+cpu |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |

`requirements.txt` 采用宽松下界约束（`torch>=2.2` 等），目的是兼容 Python 3.9–3.14 的较宽区间。若要尽可能贴近上述环境，请自行固定版本。

## 步骤

### 1. 安装

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 环境自检

```bash
python run.py --check
```

应当看到关键文件全部 `[OK]`，控制台打印的 `inference/` 包路径、`model_files/` 权重与 `scaler.pkl` 均存在。若 `model_files/task1_final_ens_0.pt` 缺失，说明克隆时排除了权重。

### 3. 起服务并观察结果

```bash
python run.py
```

打开 `http://127.0.0.1:8000/chat1/compensation-start/`，点击右上角「典型案例演示」→「高支持率刚性案」→「开始智能研判」。预期：

- 四个核心指标出现数值（主张总额、预测判决总额、模型基准支持率、繁简分流建议）
- 16 项对比柱状图渲染
- 逐项明细表中，法定公式类 4 项的支持率为 1.0，证据核验类在无票据时被置 0
- 分流建议落在「快审/调解通道」一侧（法定公式类占比高）

### 4. 走 API 复核

```bash
curl -X POST http://127.0.0.1:8000/chat1/api/predict/ \
  -H "Content-Type: application/json" \
  -d '{"claim_amounts":{"medical":86000,"nursing":18000},"liability_ratio":0.0,
       "insurance_coverage":"both","has_compulsory_insurance":1,
       "age":42,"hospital_days":24,"injury_grade":8,
       "evidence":{"medical":{"has_receipt":true}}}'
```

返回体中关注三个字段：`model_support_rate`（模型输出，浮点）、`hybrid_support_rate`（混合支持率）、`routing.tag`（分流建议）。

### 5. 跑测试

```bash
pip install pytest
pytest tests/ -v
```

## 为什么复现强度有限

1. **语料不可得**：判决书含个人信息，本项目无转授权权利，详见 [`data_access.md`](data_access.md)。
2. **权重是训练产物**：随仓库分发的权重是固定参数，能复现"给相同输入得到相同输出"，但无法复现"如何从数据得到这组参数"。
3. **法定基准常数为时点值**：`DEFAULT_BENCHMARKS` 取北京市某年度口径（城镇居民人均可支配收入 88,650 元/年等）。官方统计口径逐年更新，页面顶部的参数模态框允许覆盖，因此金额绝对值不应跨年度直接比较。

## 若要用自有数据重训

`inference/` 不包含训练代码，只包含推理与特征构建。要重训需要：

1. 按 `inference/feature_builder.py` 的 `FEATURE_ORDER` 构造 59 维特征（顺序必须严格一致）
2. 拟合新的 `StandardScaler` 替换 `model_files/scaler.pkl`
3. 按 `inference/resatt_mlp_net.py` 的 `ResAttMLP` 结构训练 3 个成员，各自保存为 `task1_final_ens_{0,1,2}.pt`
4. `ModelLoader` 会从 `state_dict` 键形状自动推断结构，无需改动加载代码

标签定义：案件层面的赔偿支持率，即各项实赔金额之和与各项主张金额之和的比值（截断到 `[0,1]`）。注意这个定义在主张总额为 0 时无定义，特征构建中已对 `total_claim <= 0` 做零值保护。

## 已知局限

- 模型 R² 偏低（0.0466），单靠网络输出没有实用精度，这正是引入规则引擎的原因；不要把 `model_support_rate` 当作预测值直接使用。
- 法定公式只覆盖 4 项刚性费用，其余 12 项仍依赖模型与证据规则的经验系数（1.00 / 0.85 / 0.65，精神损害抚慰金对系数开平方）。这些系数是工程先验，不是从数据估计的参数，没有置信区间。
- 交强险分摊假设事故涉及一辆机动车、一份交强险。多车事故、挂车、无责代赔等情形未建模。
- 繁简分流阈值（55%、15%、3 项、5 项）是规则设定，未经独立样本校准。
- 前端依赖 CDN，离线环境需自行本地化静态资源。
