# -*- coding: utf-8 -*-
"""
HVI域损失函数

在HVI颜色空间计算损失，分别约束I分量和HV分量的重建质量。
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class HVILoss(nn.Module):
    """
    HVI域损失函数

    在HVI颜色空间计算预测和目标之间的L1距离，
    可以分别设置I分量和HV分量的权重。

    Args:
        i_weight (float): I分量损失权重
        hv_weight (float): HV分量损失权重
        loss_weight (float): 总体损失权重
        reduction (str): 归约方式
    """

    def __init__(self, i_weight: float = 1.0, hv_weight: float = 1.0,
                 loss_weight: float = 1.0, reduction: str = 'mean'):
        super(HVILoss, self).__init__()
        self.i_weight = i_weight
        self.hv_weight = hv_weight
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred_hvi: torch.Tensor, target_hvi: torch.Tensor,
                return_components: bool = False) -> torch.Tensor:
        """
        前向传播

        Args:
            pred_hvi: 预测的HVI图像，形状为 [B, 3, H, W]
            target_hvi: 目标HVI图像，形状为 [B, 3, H, W]
            return_components: 是否返回各分量的损失

        Returns:
            HVI域损失值，如果 return_components=True，则返回 (total_loss, i_loss, hv_loss)
        """
        # 分离HV和I分量
        pred_hv = pred_hvi[:, :2, :, :]
        pred_i = pred_hvi[:, 2:, :, :]

        target_hv = target_hvi[:, :2, :, :]
        target_i = target_hvi[:, 2:, :, :]

        # 计算L1损失
        hv_loss = torch.abs(pred_hv - target_hv)
        i_loss = torch.abs(pred_i - target_i)

        if self.reduction == 'mean':
            hv_loss = hv_loss.mean()
            i_loss = i_loss.mean()
        elif self.reduction == 'sum':
            hv_loss = hv_loss.sum()
            i_loss = i_loss.sum()

        # 加权求和
        total_loss = self.hv_weight * hv_loss + self.i_weight * i_loss
        total_loss = self.loss_weight * total_loss

        if return_components:
            return total_loss, i_loss, hv_loss
        return total_loss


class HVICharbonnierLoss(nn.Module):
    """
    HVI域Charbonnier损失

    使用Charbonnier损失代替L1，在零点附近更平滑。

    Args:
        i_weight (float): I分量损失权重
        hv_weight (float): HV分量损失权重
        loss_weight (float): 总体损失权重
        eps (float): 平滑系数
    """

    def __init__(self, i_weight: float = 1.0, hv_weight: float = 1.0,
                 loss_weight: float = 1.0, eps: float = 1e-6):
        super(HVICharbonnierLoss, self).__init__()
        self.i_weight = i_weight
        self.hv_weight = hv_weight
        self.loss_weight = loss_weight
        self.eps = eps

    def _charbonnier(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """计算Charbonnier距离"""
        diff = x - y
        return torch.sqrt(diff * diff + self.eps * self.eps).mean()

    def forward(self, pred_hvi: torch.Tensor, target_hvi: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        """
        # 分离分量
        pred_hv = pred_hvi[:, :2, :, :]
        pred_i = pred_hvi[:, 2:, :, :]

        target_hv = target_hvi[:, :2, :, :]
        target_i = target_hvi[:, 2:, :, :]

        # 计算Charbonnier损失
        hv_loss = self._charbonnier(pred_hv, target_hv)
        i_loss = self._charbonnier(pred_i, target_i)

        total_loss = self.hv_weight * hv_loss + self.i_weight * i_loss
        return self.loss_weight * total_loss
