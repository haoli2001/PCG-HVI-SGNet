# -*- coding: utf-8 -*-
"""
边缘损失函数 (Edge Loss)

使用拉普拉斯金字塔提取边缘信息，约束预测和目标的边缘一致性。
有助于保持图像细节和锐度。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeLoss(nn.Module):
    """
    边缘损失函数

    使用拉普拉斯金字塔提取高频边缘信息，计算预测和目标的边缘一致性。

    Args:
        loss_weight (float): 损失权重
        channels (int): 图像通道数
    """

    def __init__(self, loss_weight: float = 1.0, channels: int = 3):
        super(EdgeLoss, self).__init__()
        self.loss_weight = loss_weight

        # 高斯核
        k = torch.Tensor([[.05, .25, .4, .25, .05]])
        kernel = torch.matmul(k.t(), k).unsqueeze(0).repeat(channels, 1, 1, 1)
        self.register_buffer('kernel', kernel)

    def _conv_gauss(self, img: torch.Tensor) -> torch.Tensor:
        """
        高斯滤波
        """
        n_channels, _, kw, kh = self.kernel.shape
        img = F.pad(img, (kw // 2, kh // 2, kw // 2, kh // 2), mode='replicate')
        return F.conv2d(img, self.kernel, groups=n_channels)

    def _laplacian_kernel(self, current: torch.Tensor) -> torch.Tensor:
        """
        计算拉普拉斯金字塔的高频分量
        """
        filtered = self._conv_gauss(current)
        down = filtered[:, :, ::2, ::2]
        new_filter = torch.zeros_like(filtered)
        new_filter[:, :, ::2, ::2] = down * 4
        filtered = self._conv_gauss(new_filter)
        diff = current - filtered
        return diff

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                weight: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播

        Args:
            pred: 预测图像
            target: 目标图像

        Returns:
            边缘损失值
        """
        pred_edge = self._laplacian_kernel(pred)
        target_edge = self._laplacian_kernel(target)
        diff = pred_edge - target_edge
        if weight is not None:
            diff = diff * weight
        loss = torch.mean(diff ** 2)
        return loss * self.loss_weight


class SobelEdgeLoss(nn.Module):
    """
    Sobel边缘损失

    使用Sobel算子提取边缘，更直接地约束梯度一致性。

    Args:
        loss_weight (float): 损失权重
    """

    def __init__(self, loss_weight: float = 1.0):
        super(SobelEdgeLoss, self).__init__()
        self.loss_weight = loss_weight

        # Sobel算子
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                               dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def _get_gradient(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算图像梯度幅值
        """
        # 转为灰度
        if x.shape[1] == 3:
            x = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

        grad_x = F.conv2d(x, self.sobel_x, padding=1)
        grad_y = F.conv2d(x, self.sobel_y, padding=1)
        magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        return magnitude

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                weight: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播
        """
        pred_grad = self._get_gradient(pred)
        target_grad = self._get_gradient(target)
        diff = pred_grad - target_grad
        if weight is not None:
            diff = diff * weight
        loss = torch.mean(torch.abs(diff))
        return loss * self.loss_weight
