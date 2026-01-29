# -*- coding: utf-8 -*-
"""
噪声感知门控模块 (Noise-Aware Gate)

基于图像的局部统计特性计算门控权重，自适应地调整结构先验的注入强度。
在极暗区域（高噪声）自动降低结构先验的权重，避免放大噪声。

门控特征:
- 低频强度 I_lf: 反映局部平均亮度
- 局部方差 σ²_I: 反映噪声水平
- 低频梯度 |∇I_lf|: 反映真实边缘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class NoiseAwareGate(nn.Module):
    """
    噪声感知门控模块

    根据输入I分量的局部统计特性，计算 g ∈ (0, 1) 的门控权重。
    在极暗区域（低信噪比区域）自动降低门控权重。

    Args:
        kernel_size (int): 局部统计计算的窗口大小，默认7
        hidden_dim (int): 隐藏层维度，默认32
        use_variance (bool): 是否使用局部方差特征，默认True
        use_gradient (bool): 是否使用低频梯度特征，默认True
    """

    def __init__(self, kernel_size: int = 7, hidden_dim: int = 32,
                 use_variance: bool = True, use_gradient: bool = True):
        super(NoiseAwareGate, self).__init__()

        self.kernel_size = kernel_size
        self.use_variance = use_variance
        self.use_gradient = use_gradient

        # 计算输入特征维度
        num_features = 1  # 低频强度 I_lf
        if use_variance:
            num_features += 1  # 局部方差 σ²_I
        if use_gradient:
            num_features += 1  # 低频梯度幅值 |∇I_lf|

        # 门控网络
        self.gate_net = nn.Sequential(
            nn.Conv2d(num_features, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.PReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.PReLU(),
            nn.Conv2d(hidden_dim, 1, 1, bias=True),
            nn.Sigmoid()
        )

        # 初始化最后一层偏置，使初始门控值接近0.5
        nn.init.constant_(self.gate_net[-2].bias, 0.0)

        # Sobel算子用于计算梯度
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                               dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def _compute_local_mean(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算局部均值 (低频分量)

        Args:
            x: 输入张量，形状为 [B, 1, H, W]

        Returns:
            局部均值，形状为 [B, 1, H, W]
        """
        padding = self.kernel_size // 2
        kernel = torch.ones(1, 1, self.kernel_size, self.kernel_size,
                           device=x.device, dtype=x.dtype)
        kernel = kernel / (self.kernel_size ** 2)
        return F.conv2d(x, kernel, padding=padding)

    def _compute_local_variance(self, x: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        """
        计算局部方差

        Args:
            x: 输入张量
            mean: 局部均值

        Returns:
            局部方差
        """
        padding = self.kernel_size // 2
        kernel = torch.ones(1, 1, self.kernel_size, self.kernel_size,
                           device=x.device, dtype=x.dtype)
        kernel = kernel / (self.kernel_size ** 2)
        mean_sq = F.conv2d(x ** 2, kernel, padding=padding)
        variance = mean_sq - mean ** 2
        return torch.clamp(variance, min=0)  # 确保非负

    def _compute_gradient_magnitude(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算梯度幅值

        Args:
            x: 输入张量

        Returns:
            梯度幅值
        """
        grad_x = F.conv2d(x, self.sobel_x, padding=1)
        grad_y = F.conv2d(x, self.sobel_y, padding=1)
        magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        return magnitude

    def forward(self, intensity: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            intensity: HVI空间的I分量，形状为 [B, 1, H, W]，值域 [0, 1]

        Returns:
            门控权重 g，形状为 [B, 1, H, W]，值域 (0, 1)
        """
        # 计算低频强度
        i_lf = self._compute_local_mean(intensity)

        features = [i_lf]

        # 可选: 计算局部方差
        if self.use_variance:
            variance = self._compute_local_variance(intensity, i_lf)
            # 归一化方差到合理范围
            variance_norm = torch.log(variance + 1e-6) / 10.0 + 0.5
            variance_norm = torch.clamp(variance_norm, 0, 1)
            features.append(variance_norm)

        # 可选: 计算低频梯度
        if self.use_gradient:
            grad_mag = self._compute_gradient_magnitude(i_lf)
            # 归一化梯度到合理范围
            grad_norm = grad_mag / (grad_mag.max() + 1e-8)
            features.append(grad_norm)

        # 拼接特征
        gate_input = torch.cat(features, dim=1)

        # 计算门控权重
        gate = self.gate_net(gate_input)

        return gate


class MultiScaleNoiseAwareGate(nn.Module):
    """
    多尺度噪声感知门控

    在多个尺度上计算门控权重，适配结构金字塔的各个层级。

    Args:
        num_scales (int): 尺度数量
        kernel_size (int): 局部统计计算的窗口大小
        hidden_dim (int): 隐藏层维度
    """

    def __init__(self, num_scales: int = 4, kernel_size: int = 7,
                 hidden_dim: int = 32):
        super(MultiScaleNoiseAwareGate, self).__init__()

        self.num_scales = num_scales

        # 每个尺度使用独立的门控网络
        self.gates = nn.ModuleList([
            NoiseAwareGate(kernel_size=kernel_size, hidden_dim=hidden_dim)
            for _ in range(num_scales)
        ])

    def forward(self, intensity: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        前向传播

        Args:
            intensity: I分量，形状为 [B, 1, H, W]

        Returns:
            各尺度的门控权重元组
        """
        gates = []
        current_intensity = intensity

        for i in range(self.num_scales):
            gate = self.gates[i](current_intensity)
            gates.append(gate)

            # 下采样到下一尺度
            if i < self.num_scales - 1:
                current_intensity = F.interpolate(
                    current_intensity, scale_factor=0.5,
                    mode='bilinear', align_corners=False
                )

        return tuple(gates)
