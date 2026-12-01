"""
模型定义模块 —— ResAtt-MLP 网络结构。

从研究项目中直接复制，保证与训练时完全一致，
使得保存的 .pt 权重可以无缝加载。
"""
import torch
import torch.nn as nn


class ResAttMLP(nn.Module):
    """
    Residual Attention MLP with feature gating, stacked residual blocks,
    and optional ablation toggles.

    Parameters
    ----------
    idim : int        Input feature dimension
    hd : int          Hidden dimension
    nb : int          Number of residual blocks
    do : float        Dropout rate
    tau : float       Temperature for gate sigmoid (higher = softer)
    use_gate : bool   Enable feature attention gate
    use_skip : bool   Enable skip connections in residual blocks
    """

    class _ResBlock(nn.Module):
        """Residual block with skip connection."""
        def __init__(self, hd, do):
            super().__init__()
            self.block = nn.Sequential(
                nn.Linear(hd, hd), nn.BatchNorm1d(hd), nn.GELU(), nn.Dropout(do)
            )

        def forward(self, x):
            return x + self.block(x)

    class _NoSkipBlock(nn.Module):
        """Plain block without skip connection (for ablation)."""
        def __init__(self, hd, do):
            super().__init__()
            self.block = nn.Sequential(
                nn.Linear(hd, hd), nn.BatchNorm1d(hd), nn.GELU(), nn.Dropout(do)
            )

        def forward(self, x):
            return self.block(x)

    def __init__(self, idim, hd=256, nb=3, do=0.1, tau=1.0,
                 use_gate=True, use_skip=True):
        super().__init__()
        self.tau = tau
        self.use_gate = use_gate

        if use_gate:
            self.gate = nn.Sequential(
                nn.LayerNorm(idim),
                nn.Linear(idim, idim),
            )

        self.inp = nn.Sequential(
            nn.Linear(idim, hd),
            nn.BatchNorm1d(hd),
            nn.GELU(),
            nn.Dropout(do),
        )

        Block = self._ResBlock if use_skip else self._NoSkipBlock
        self.stack = nn.ModuleList([Block(hd, do) for _ in range(nb)])
        self.out = nn.Linear(hd, 1)

    def forward(self, x, return_mask=False):
        if x.dim() == 1:
            x = x.unsqueeze(0)

        mask = None
        if self.use_gate:
            mask = torch.sigmoid(self.gate(x) / self.tau)
            x = x * (0.5 + mask)

        h = self.inp(x)
        for block in self.stack:
            h = block(h)
        y = torch.sigmoid(self.out(h))

        return (y, mask) if return_mask else y
