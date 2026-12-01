# 模型权重说明

本目录存放 ResAtt-MLP 推理所需的全部文件。权重**随仓库一同发布**，克隆后无需额外申请即可运行演示。

| 文件 | 大小 | 作用 |
|---|---|---|
| `resatt_mlp_net.py`（在 `inference/`） | — | 网络结构定义，与训练时逐行一致 |
| `task1_final_ens_0.pt` | 326 KB | Ensemble 成员 1 的 `state_dict` |
| `task1_final_ens_1.pt` | 257 KB | Ensemble 成员 2 的 `state_dict` |
| `task1_final_ens_2.pt` | 163 KB | Ensemble 成员 3 的 `state_dict` |
| `scaler.pkl` | 3.4 KB | 59 维特征的 `StandardScaler`（均值与尺度） |

推理时三个成员各自前向，输出取算术平均并截断到 `[0, 1]`。

## 权重包含什么、不包含什么

包含：

- 网络参数（线性层、批归一化、层归一化、注意力门控的权重与偏置）
- 特征标准化器的 59 个均值与 59 个尺度

不包含：

- 任何判决书原文、案号、当事人姓名、身份证号、住址、联系方式
- 逐案特征矩阵、逐案标签、逐案预测、逐案 SHAP 值
- 训练语料的索引或可回溯标识

需要注意的残余风险：模型参数在原理上可以被用于成员推断（membership inference）等攻击。由于训练语料是已公开裁判文书、且本仓库不提供任何个案查询接口的批量模式，本项目评估该风险可接受。若不希望分发权重，删除本目录下的 `.pt` 与 `.pkl` 文件即可，`run.py --check` 会提示关键文件缺失。

## 加载方式

```python
from inference import ModelLoader

loader = ModelLoader("model_files")
loader.load()          # 加载 3 个 ensemble 成员 + scaler
rate = loader.predict(loader.scaler.transform(X))   # X: (1, 59)
```

`ModelLoader` 会从 `state_dict` 的键形状反推网络结构（隐层宽度、残差块数、是否有注意力门控），因此无需手工填写超参。

## 版本兼容

权重由 PyTorch 保存，使用 `torch.load(..., map_location="cpu")` 读取，仅含张量与基础类型。不同 PyTorch 小版本之间通常可直接加载。若遇到 `state_dict` 键名不匹配，说明网络结构定义被改动过——本仓库的 `inference/resatt_mlp_net.py` 是唯一真源，不要另行修改层级命名。

## 训练数据未公开

权重是在未公开的判决书语料上训练的。因此本仓库能复现的是**推理路径与双引擎编排逻辑**，不能复现论文的确切数值。详见 [`../docs/data_access.md`](../docs/data_access.md)。
