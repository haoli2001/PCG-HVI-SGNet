# -*- coding: utf-8 -*-
"""
光度线性化模块 (Photometric Linearization Module)

将sRGB图像转换到线性空间，消除ISP管线引入的非线性影响。
这对于CIConv等需要物理光照一致性的模块非常重要。

支持两种模式:
- fixed: 使用固定的gamma=2.2进行转换
- learnable: 使用可学习的单调映射
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from typing import Literal
except ImportError:
    # Python 3.7 兼容
    from typing_extensions import Literal


class PhotometricLinearization(nn.Module):
    """
    光度线性化模块

    将sRGB图像转换到线性光照空间，消除相机ISP管线的非线性影响。

    Args:
        mode (str): 线性化模式
            - 'fixed': X_lin = X^gamma (默认gamma=2.2)
            - 'learnable': 使用可学习的单调映射
        gamma (float): 固定模式下的gamma值，默认2.2
        num_bins (int): 可学习模式下的LUT采样点数，默认64
    """

    def __init__(self, mode: Literal['fixed', 'learnable'] = 'fixed',
                 gamma: float = 2.2, num_bins: int = 64):
        super(PhotometricLinearization, self).__init__()
        self.mode = mode
        self.gamma = gamma
        self.num_bins = num_bins

        if mode == 'learnable':
            # 初始化为近似gamma曲线的LUT
            init_lut = torch.linspace(0, 1, num_bins) ** gamma
            self.lut = nn.Parameter(init_lut)

            # 用于确保单调性的softplus
            self.softplus = nn.Softplus()

    def _apply_learnable(self, x: torch.Tensor) -> torch.Tensor:
        """
        应用可学习的单调映射

        使用分段线性插值实现平滑的单调映射

        Args:
            x: 输入图像，值域 [0, 1]

        Returns:
            线性化后的图像
        """
        # 确保LUT是单调递增的
        # 通过累积softplus实现
        deltas = self.softplus(self.lut[1:] - self.lut[:-1])
        monotonic_lut = torch.zeros_like(self.lut)
        monotonic_lut[0] = self.lut[0].clamp(min=0, max=0.1)  # 起点接近0
        monotonic_lut[1:] = monotonic_lut[0] + torch.cumsum(deltas, dim=0)

        # 归一化到 [0, 1]
        monotonic_lut = (monotonic_lut - monotonic_lut.min()) / (monotonic_lut.max() - monotonic_lut.min() + 1e-8)

        # 分段线性插值
        x_flat = x.flatten()
        x_idx = x_flat * (self.num_bins - 1)
        x_idx_floor = x_idx.floor().long().clamp(0, self.num_bins - 2)
        x_idx_ceil = (x_idx_floor + 1).clamp(0, self.num_bins - 1)
        t = x_idx - x_idx_floor.float()

        # 插值
        y_floor = monotonic_lut[x_idx_floor]
        y_ceil = monotonic_lut[x_idx_ceil]
        y = y_floor + t * (y_ceil - y_floor)

        return y.view_as(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入sRGB图像，形状为 [B, C, H, W]，值域 [0, 1]

        Returns:
            线性化后的图像，形状不变，值域 [0, 1]
        """
        # 确保输入在有效范围内
        x = torch.clamp(x, 0, 1)

        if self.mode == 'fixed':
            # 固定gamma校正
            return torch.pow(x + 1e-8, self.gamma)
        else:
            # 可学习的单调映射
            return self._apply_learnable(x)


class InversePhotometricLinearization(nn.Module):
    """
    逆光度线性化模块

    将线性空间图像转换回sRGB空间

    Args:
        mode (str): 线性化模式，需与正向模块一致
        gamma (float): 固定模式下的gamma值
    """

    def __init__(self, mode: Literal['fixed', 'learnable'] = 'fixed',
                 gamma: float = 2.2):
        super(InversePhotometricLinearization, self).__init__()
        self.mode = mode
        self.gamma = gamma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入线性图像，形状为 [B, C, H, W]，值域 [0, 1]

        Returns:
            sRGB图像，形状不变，值域 [0, 1]
        """
        x = torch.clamp(x, 0, 1)

        if self.mode == 'fixed':
            return torch.pow(x + 1e-8, 1.0 / self.gamma)
        else:
            raise NotImplementedError("可学习模式的逆变换需要配合正向模块使用")
