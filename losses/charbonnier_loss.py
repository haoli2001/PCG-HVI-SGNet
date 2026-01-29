# -*- coding: utf-8 -*-
"""
Charbonnier损失函数

相比L1损失，Charbonnier损失在零点附近更平滑，有助于训练稳定性。
公式: L = sqrt((pred - target)^2 + eps^2)
"""

import torch
import torch.nn as nn
from typing import Optional


class CharbonnierLoss(nn.Module):
    """
    Charbonnier损失函数

    Args:
        eps (float): 平滑系数，用于数值稳定性
        loss_weight (float): 损失权重
        reduction (str): 归约方式，'none', 'mean', 'sum'
    """

    def __init__(self, eps: float = 1e-6, loss_weight: float = 1.0,
                 reduction: str = 'mean'):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播

        Args:
            pred: 预测图像，形状为 [B, C, H, W]
            target: 目标图像，形状为 [B, C, H, W]
            weight: 可选的权重张量

        Returns:
            Charbonnier损失值
        """
        diff = pred - target
        loss = torch.sqrt(diff * diff + self.eps * self.eps)

        if weight is not None:
            loss = loss * weight

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()
        # 'none' 时不进行归约

        return self.loss_weight * loss
