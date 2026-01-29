# -*- coding: utf-8 -*-
"""
评估指标模块

实现PSNR、SSIM、LPIPS等图像质量评估指标。
"""

import torch
import torch.nn.functional as F
import numpy as np
from math import exp
from typing import Optional, Tuple


def compute_psnr(pred: torch.Tensor, target: torch.Tensor,
                 data_range: float = 1.0) -> float:
    """
    计算PSNR (Peak Signal-to-Noise Ratio)

    Args:
        pred: 预测图像，形状为 [B, C, H, W] 或 [C, H, W]
        target: 目标图像，形状同上
        data_range: 数据范围，通常为1.0或255

    Returns:
        PSNR值 (dB)
    """
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    mse = F.mse_loss(pred, target, reduction='mean')
    if mse == 0:
        return float('inf')

    psnr = 10 * torch.log10(data_range ** 2 / mse)
    return psnr.item()


def compute_psnr_batch(pred: torch.Tensor, target: torch.Tensor,
                       data_range: float = 1.0) -> torch.Tensor:
    """
    批量计算PSNR

    Args:
        pred: 预测图像，形状为 [B, C, H, W]
        target: 目标图像，形状同上

    Returns:
        每个样本的PSNR，形状为 [B]
    """
    mse = F.mse_loss(pred, target, reduction='none')
    mse = mse.mean(dim=[1, 2, 3])
    psnr = 10 * torch.log10(data_range ** 2 / (mse + 1e-10))
    return psnr


def _gaussian_window(window_size: int, sigma: float = 1.5) -> torch.Tensor:
    """创建1D高斯窗口"""
    gauss = torch.Tensor([
        exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
        for x in range(window_size)
    ])
    return gauss / gauss.sum()


def _create_window(window_size: int, channel: int) -> torch.Tensor:
    """创建2D高斯窗口"""
    _1D_window = _gaussian_window(window_size).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def compute_ssim(pred: torch.Tensor, target: torch.Tensor,
                 window_size: int = 11, data_range: float = 1.0) -> float:
    """
    计算SSIM (Structural Similarity Index)

    Args:
        pred: 预测图像，形状为 [B, C, H, W] 或 [C, H, W]
        target: 目标图像
        window_size: 滑动窗口大小
        data_range: 数据范围

    Returns:
        SSIM值
    """
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    _, channel, _, _ = pred.size()

    window = _create_window(window_size, channel)
    window = window.to(pred.device).type_as(pred)

    padding = window_size // 2

    mu1 = F.conv2d(pred, window, padding=padding, groups=channel)
    mu2 = F.conv2d(target, window, padding=padding, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=padding, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=padding, groups=channel) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=padding, groups=channel) - mu1_mu2

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim_map.mean().item()


def compute_ssim_batch(pred: torch.Tensor, target: torch.Tensor,
                       window_size: int = 11, data_range: float = 1.0) -> torch.Tensor:
    """
    批量计算SSIM

    Returns:
        每个样本的SSIM，形状为 [B]
    """
    _, channel, _, _ = pred.size()

    window = _create_window(window_size, channel)
    window = window.to(pred.device).type_as(pred)

    padding = window_size // 2

    mu1 = F.conv2d(pred, window, padding=padding, groups=channel)
    mu2 = F.conv2d(target, window, padding=padding, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=padding, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=padding, groups=channel) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=padding, groups=channel) - mu1_mu2

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim_map.mean(dim=[1, 2, 3])


class LPIPS:
    """
    LPIPS (Learned Perceptual Image Patch Similarity) 计算器

    使用预训练的VGG网络计算感知距离。

    注意: 需要安装 lpips 包
    """

    def __init__(self, net: str = 'alex'):
        """
        Args:
            net: 使用的网络，'alex' 或 'vgg'
        """
        try:
            import lpips
            self.loss_fn = lpips.LPIPS(net=net)
            self.loss_fn.eval()
            self.available = True
        except ImportError:
            print("警告: lpips包未安装，LPIPS指标不可用")
            self.available = False

    def to(self, device):
        """移动到指定设备"""
        if self.available:
            self.loss_fn = self.loss_fn.to(device)
        return self

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        """
        计算LPIPS距离

        Args:
            pred: 预测图像，值域 [0, 1]
            target: 目标图像，值域 [0, 1]

        Returns:
            LPIPS值 (越小越好)
        """
        if not self.available:
            return 0.0

        # LPIPS期望输入范围为 [-1, 1]
        pred = pred * 2 - 1
        target = target * 2 - 1

        with torch.no_grad():
            lpips_val = self.loss_fn(pred, target)

        return lpips_val.mean().item()


def compute_lpips(pred: torch.Tensor, target: torch.Tensor,
                  lpips_fn: Optional[LPIPS] = None) -> float:
    """
    计算LPIPS

    Args:
        pred: 预测图像
        target: 目标图像
        lpips_fn: LPIPS计算器实例

    Returns:
        LPIPS值
    """
    if lpips_fn is None:
        lpips_fn = LPIPS()
        if pred.is_cuda:
            lpips_fn = lpips_fn.to(pred.device)

    return lpips_fn(pred, target)
