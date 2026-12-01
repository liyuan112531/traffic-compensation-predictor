"""
模型加载器 —— 负责加载 ResAtt-MLP 模型权重和 StandardScaler。

支持全局模型（3个ensemble）和场景专用模型的加载。
"""
import os
from pathlib import Path
import torch
import joblib
import numpy as np

from .resatt_mlp_net import ResAttMLP


class ModelLoader:
    """
    加载和管理 ResAtt-MLP 推理所需的全部资源。

    Usage:
        loader = ModelLoader(model_dir)
        loader.load()
        pred = loader.predict(features_array)  # features_array: (1, 59)
    """

    def __init__(self, model_dir):
        """
        Parameters
        ----------
        model_dir : str or Path
            存放 .pt 权重文件和 scaler.pkl 的目录。
        """
        self.model_dir = Path(model_dir)
        self.models = []        # List[ResAttMLP]
        self.scaler = None
        self.device = torch.device("cpu")
        self._loaded = False

    def load(self):
        """加载所有模型权重和 scaler。如已加载则跳过。"""
        if self._loaded:
            return

        # ---- 加载 scaler ----
        scaler_path = self.model_dir / "scaler.pkl"
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
        else:
            raise FileNotFoundError(f"scaler.pkl not found at {scaler_path}")

        # ---- 加载 ensemble 模型 ----
        ckpt_files = sorted(self.model_dir.glob("task1_final_ens_*.pt"))
        if not ckpt_files:
            raise FileNotFoundError(
                f"No task1_final_ens_*.pt files found in {self.model_dir}"
            )

        for ckpt_path in ckpt_files:
            sd = torch.load(ckpt_path, map_location="cpu")

            # 从权重推断模型结构参数
            hd = sd["inp.0.weight"].shape[0]
            nb = sum(
                1 for k in sd
                if k.startswith("stack.") and k.endswith(".block.0.weight")
            )
            # gate 存在 → 59 dim；否则从 inp.0.weight 推断
            if "gate.1.weight" in sd:
                idim = sd["gate.1.weight"].shape[0]
            else:
                idim = sd["inp.0.weight"].shape[1]

            use_gate = "gate.1.weight" in sd
            model = ResAttMLP(idim=idim, hd=hd, nb=nb, use_gate=use_gate)
            model.load_state_dict(sd)
            model.to(self.device)
            model.eval()
            self.models.append(model)

        self._loaded = True
        print(f"[ModelLoader] Loaded {len(self.models)} ensemble models "
              f"from {self.model_dir}")

    def predict(self, X: np.ndarray) -> float:
        """
        对单条标准化特征进行预测（三模型 ensemble 平均）。

        Parameters
        ----------
        X : np.ndarray
            形状 (1, 59)，已标准化。

        Returns
        -------
        float
            预测的支持率 [0, 1]。
        """
        if not self._loaded:
            self.load()

        X_t = torch.from_numpy(X.astype(np.float32))
        preds = []
        with torch.no_grad():
            for model in self.models:
                p = model(X_t.to(self.device)).cpu().numpy().reshape(-1)
                preds.append(p)
        ensemble = np.mean(preds, axis=0)
        return float(np.clip(ensemble[0], 0, 1))
