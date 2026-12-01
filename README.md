# 交通事故赔偿智能预测系统

> A hybrid expert system for traffic-accident damage compensation prediction:
> statutory-formula rule engine + ResAtt-MLP neural predictor, served as a Django web workbench.

本仓库是一套**面向案件繁简分流的法理同构混合专家系统**的可运行实现。它把《最高人民法院关于审理人身损害赔偿案件适用法律若干问题的解释》（法释〔2022〕14号）的法定计算公式，与一个在判决书上训练的残差注意力 MLP 结合，对 16 项赔偿金逐项给出核定金额、支持率、浮动区间与法条依据。

界面为单页工作台：左侧填写案件要素与证据状态，右侧输出四项核心指标、16 项对比柱状图、交强险分摊测算与逐项明细表。

---

## ⚠️ 使用边界（请先读）

- 本仓库是**研究成果的技术演示**，不是法律意见工具，不能替代律师或法官的判断。
- 仓库**不包含任何判决书原文、案号、当事人信息或逐案数据**。训练语料因含个人信息且来源未公开，未随仓库分发。
- 因此：**本仓库无法复现论文中报告的确切数值**。它支持的是方法学复现（methodological reproducibility）——读者可以审查双引擎的编排逻辑、法定公式实现、特征构建与推理路径，并跑通所附的演示流程。
- 模型输出的定位是**量级参考**，不是精确预测。刚性赔偿项以法定公式计算结果为准。

数据可得性细节见 [`docs/data_access.md`](docs/data_access.md) 与 [`docs/privacy_and_data_policy.md`](docs/privacy_and_data_policy.md)。

---

## 快速开始

### Windows

双击 `启动系统.bat`。脚本会依次：检查依赖 → 安装缺失的包 → 迁移数据库 → 启动服务 → 打开浏览器。

### 手动启动（全平台）

```bash
pip install -r requirements.txt
python run.py
```

浏览器访问 `http://127.0.0.1:8000/chat1/compensation-start/`。

`python run.py --check` 只做环境诊断，不启动服务。

首次启动需联网下载依赖（torch 约 200 MB）。启动器会优先复用当前环境中已安装的依赖，避免重复下载；当前环境缺依赖时才创建 `.venv`。

**环境要求**

| 项目 | 要求 |
|---|---|
| Python | 3.9 – 3.14 |
| 硬件 | 无需 GPU，CPU 推理毫秒级 |
| 网络 | 首次装依赖需联网；页面样式与图表走 `cdn.jsdelivr.net` |

页面无法联网加载 CDN 时会出现无样式、图表空白。处理办法：把 Bootstrap 5.3.3 与 Chart.js 4.4.1 下载到 `static/` 并改为本地引用。

---

## 目录结构

```
.
├── manage.py                       Django 入口
├── run.py                          启动器（依赖检测 / 建库 / 起服务 / 开浏览器）
├── 启动系统.bat                     Windows 双击启动
├── requirements.txt                依赖清单
├── pyproject.toml                  打包与项目元数据
├── CITATION.cff                    引用信息
├── CHANGELOG.md                    版本记录
├── LICENSE                         MIT
├── .gitignore                      排除运行时产物
├── .gitattributes                  换行符与二进制文件规则
│
├── smartestworld/                  Django 配置
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
│
├── chat1/                          赔偿预测应用
│   ├── views.py                    页面视图 + 4 个 API
│   ├── urls.py                     路由
│   ├── statutory_engine.py         法定规则引擎（737 行）
│   └── templates/chat1/
│       └── compensation_start.html 单页工作台
│
├── inference/                      模型推理包（可独立 import）
│   ├── resatt_mlp_net.py           ResAtt-MLP 网络结构
│   ├── feature_builder.py          59 维特征构建
│   └── model_loader.py             权重加载 + Top-3 Ensemble 推理
│
├── model_files/                    模型权重（随仓库发布）
│   ├── task1_final_ens_0/1/2.pt    三个 ensemble 成员
│   ├── scaler.pkl                  特征标准化器
│   └── README.md                   权重说明与来源
│
├── static/
│   ├── css/compensation.css
│   └── js/compensation.js
│
├── docs/                           架构、公式、API、数据与复现说明
├── tests/                          单元测试与 API 契约测试
└── audit/                          公开发布审计记录
```

---

## 双引擎架构

纯神经网络直接回归 16 项赔偿金存在系统性偏差：它既无法定公式先验，也看不到发票证据的有无，结果向均值收缩——高支持率的刚性项被低估，无证据支撑的低支持率项被高估。本项目实测 ResAtt-MLP 在测试集上的决定系数偏低，预测值标准差仅为真实值的 51%，因此引入法定规则引擎，按法律属性把 16 项三分：

| 类别 | 项数 | 处理方式 |
|---|---|---|
| 法定公式刚性类 | 4 | 直接套用法条公式，支持率 100% |
| 强证据核验类 | 4 | 证据判断题门控，无证据直接驳回 |
| 弹性裁量类 | 8 | 模型支持率 + 证据强度软约束 |

请求进来后的编排：

```
POST /chat1/api/predict/
        │
        ├─► inference/         build_features → 59 维 → scaler.transform
        │                      → ResAtt-MLP Top-3 Ensemble
        │                      输出：案件整体支持率 model_support_rate
        │
        └─► chat1/statutory_engine.py
                 calc_statutory_amounts        法条公式计算
                 judge_evidence_items          证据链门控
                 judge_elastic_items           模型率 + 证据软约束
                 calc_insurance_apportionment  交强险分摊
                 route_case                    繁简分流建议
                 └─► 16 项逐项核定
```

`inference/` 与 `statutory_engine.py` 完全解耦。前者不依赖 Django，可以单独 import 用于其他场景：

```python
from inference import build_features, build_feature_array, ModelLoader

feats = build_features(
    claim_amounts={"medical": 50000, "nursing": 12000},
    liability_ratio=0.3,
    injury_grade=8,
    insurance_coverage="compulsory_only",
)
loader = ModelLoader("model_files")
loader.load()
rate = loader.predict(loader.scaler.transform(build_feature_array(feats)))
```

更细的架构说明见 [`docs/technical_notes.md`](docs/technical_notes.md)。

---

## 界面与接口

**页面**：`GET /chat1/compensation-start/`

**API**

| 方法与路径 | 作用 |
|---|---|
| `POST /chat1/api/predict/` | 混合引擎研判，返回 16 项明细、总额、支持率、交强险分摊、分流建议 |
| `POST /chat1/api/statutory-benchmark/` | 按年龄/住院天数/伤残等级试算 4 项法定标准额 |
| `GET /chat1/api/demo-case/?type=rigid\|weak\|complex` | 三个预设案例，用于一键演示 |
| `POST /chat1/api/save-comp-field/` | 会话内增量保存字段（兼容主项目既有流程） |

完整请求/响应示例见 [`docs/api_reference.md`](docs/api_reference.md)。

页面右上角「典型案例演示」内置三个案例：高支持率刚性案、低支持率证据缺失案、复杂伤残裁量案。

---

## 模型与已报道结果

ResAtt-MLP 的结构为特征注意力门控 + 3 个残差块 + Sigmoid 输出，输入 59 维、隐层 256 维，三成员 ensemble 取均值。

以下指标来自论文在测试集（n = 292）上的评测，**属于已报道结果**，本仓库不含数据，无法重算：

| 指标 | 值 |
|---|---|
| MAE | 0.2466 |
| RMSE | 0.3257 |
| SMAPE | 0.5038 |
| WAPE | 0.3995 |
| R² | 0.0466 |

相对"永远预测全局均值"的基线（MAE 0.286）提升约 13.7%。这组数字说明了为什么需要规则引擎：模型的价值在于给出案件层面的量级参考，刚性项仍然应当由法定公式决定。

上述数值同时以提示文案形式出现在研判结果的 `metrics_note` 字段中（`chat1/views.py`），用于向使用者交代模型的可靠性边界，而不是在代码中重新计算结果。

---

## 测试

测试基于标准库 `unittest`，不需要额外安装依赖：

```bash
python -m unittest discover -s tests -t .
```

如果本机有 pytest，也可以用 `pytest tests/ -v`，两种方式等价。

当前共 **102 个测试**，全部通过。覆盖范围：

- 特征构建：59 维维度与列顺序、比例归一、log 变换、`missing` 与 `none_or_unknown` 两种编码的区分
- 法定公式：赔偿年限递减边界（59/60/61/74/75 岁）、伤残系数 1–10 级、被扶养人生活费分摊、死亡案件路径
- 证据门控：票据缺失驳回、违规比例扣减与截断、后续治疗费「必然发生」判定、财产损失三档凭证
- 弹性裁量：0.85 / 0.65 系数、精神损害抚慰金开平方软化、支持率上界
- 交强险分摊：分项限额、责任比例分成、无交强险情形、法律信息缺失时关闭测算
- 繁简分流：三条判定路径与薄弱证据计数
- 推理链路：权重加载、输出落在 `[0,1]`、同输入确定性、缺文件时报错
- HTTP 契约：页面渲染、四个接口的正常与错误响应、核定金额不超过主张金额

测试不读取任何真实案件数据。

---

## 文档索引

| 文件 | 内容 |
|---|---|
| [`docs/technical_notes.md`](docs/technical_notes.md) | 架构、法定公式、证据规则、性能、API 示例的完整说明 |
| [`docs/api_reference.md`](docs/api_reference.md) | 四个接口的请求/响应字段与错误码 |
| [`docs/data_access.md`](docs/data_access.md) | 数据为何不分发、读者能复现什么 |
| [`docs/privacy_and_data_policy.md`](docs/privacy_and_data_policy.md) | 运行时数据流、本地存储、对外部署注意事项 |
| [`docs/reproducibility.md`](docs/reproducibility.md) | 复现分级、验证步骤、已知局限 |
| `audit/` | 发布前的三份审计记录：发布范围、数据泄露、路径与凭据 |

---

## 合并到已有 Django 项目

1. 复制 `chat1/`、`inference/`、`model_files/` 到目标项目根目录
2. `INSTALLED_APPS` 加入 `'chat1'`
3. 主 `urls.py` 加入 `path('chat1/', include('chat1.urls'))`
4. `settings.py` 加入 `MODEL_FILES_DIR = BASE_DIR / 'model_files'`
5. 复制 `static/css/compensation.css` 与 `static/js/compensation.js`

模板使用 `{% url 'predict' %}` 这类全局命名。若目标项目已有同名 URL，建议给 `chat1/urls.py` 加 `app_name = 'chat1'`，模板改为 `{% url 'chat1:predict' %}`。

---

## 法条依据

《最高人民法院关于审理人身损害赔偿案件适用法律若干问题的解释》（法释〔2022〕14号）

- 第 6 条：后续治疗费可待实际发生后另行起诉；经鉴定必然发生的可一并赔偿
- 第 10 条：住院伙食补助费参照当地国家机关一般工作人员出差伙食补助标准
- 第 12 条：残疾赔偿金按城镇居民人均可支配收入 × 年限 × 伤残系数
- 第 14 条：丧葬费按职工月平均工资 × 6 个月
- 第 15 条：死亡赔偿金按城镇居民人均可支配收入 × 年限

法定基准常数默认取北京市口径，页面顶部「法定赔偿基准参数」模态框可覆盖，以便按受诉法院所在地调整。

---

## 许可与引用

**License: MIT** —— 见 [`LICENSE`](LICENSE)。

作者：顾礼源（Liyuan Gu），首都经济贸易大学。

引用方式见 [`CITATION.cff`](CITATION.cff)。若用于研究或教学，请引用配套论文；论文尚未发表时，可先引用本仓库。

**仓库地址**：<https://github.com/liyuan112531/traffic-compensation-predictor>

```bibtex
@software{gu2026trafficcompensation,
  title  = {Traffic Accident Compensation Predictor: A Hybrid Statutory-Rule and
            ResAtt-MLP Expert System},
  author = {Gu, Liyuan},
  year   = {2026},
  url    = {https://github.com/liyuan112531/traffic-compensation-predictor},
  note   = {Capital University of Economics and Business}
}
```
