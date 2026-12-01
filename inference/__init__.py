"""Inference 包 —— 赔偿预测推理模块。

包含：
- resatt_mlp_net: ResAtt-MLP 模型结构定义
- feature_builder: 原始数据 → 59维特征构建
- model_loader: 模型权重加载 + 预测
"""
from .feature_builder import build_features, build_feature_array, FEATURE_ORDER, CLAIM_ITEMS
from .model_loader import ModelLoader
from .resatt_mlp_net import ResAttMLP

__all__ = [
    "ResAttMLP", "ModelLoader",
    "build_features", "build_feature_array",
    "FEATURE_ORDER", "CLAIM_ITEMS",
]
