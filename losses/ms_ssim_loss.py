# -*- coding: utf-8 -*-
"""
MS-SSIM和SSIM损失函数

SSIM (Structural Similarity Index) 用于衡量图像结构相似性。
MS-SSIM (Multi-Scale SSIM) 在多个尺度上计算SSIM，更好地捕获不同频率的结构信息。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp
from typing import List, Optional


def gaussian_window(window_size: int, sigma: float = 1.5) -> torch.Tensor:
    """
    创建1D高斯窗口

    Args:
        window_size: 窗口大小
        sigma: 高斯标准差

    Returns:
        归一化的1D高斯窗口
    """
    gauss = torch.Tensor([
        exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
        for x in range(window_size)
    ])
    return gauss / gauss.sum()


def create_window(window_size: int, channel: int) -> torch.Tensor:
    """
    创建2D高斯窗口

    Args:
        window_size: 窗口大小
        channel: 通道数

    Returns:
        形状为 [channel, 1, window_size, window_size] 的2D高斯窗口
    """
    _1D_window = gaussian_window(window_size).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def ssim(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor,
         window_size: int, channel: int, size_average: bool = True) -> torch.Tensor:
    """
    计算SSIM

    Args:
        img1: 图像1
        img2: 图像2
        window: 高斯窗口
        window_size: 窗口大小
        channel: 通道数
        size_average: 是否取平均

    Returns:
        SSIM值
    """
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


class SSIM_Loss(nn.Module):
    """
    SSIM损失函数

    损失值 = 1 - SSIM

    Args:
        window_size (int): 高斯窗口大小
        loss_weight (float): 损失权重
        size_average (bool): 是否取平均
    """

    def __init__(self, window_size: int = 11, loss_weight: float = 1.0,
                 size_average: bool = True):
        super(SSIM_Loss, self).__init__()
        self.window_size = window_size
        self.loss_weight = loss_weight
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            pred: 预测图像
            target: 目标图像

        Returns:
            SSIM损失值 (1 - SSIM)
        """
        _, channel, _, _ = pred.size()

        if channel == self.channel and self.window.data.type() == pred.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)
            if pred.is_cuda:
                window = window.cuda(pred.get_device())
            window = window.type_as(pred)
            self.window = window
            self.channel = channel

        ssim_val = ssim(pred, target, window, self.window_size, channel, self.size_average)
        return (1. - ssim_val) * self.loss_weight


class MS_SSIM_Loss(nn.Module):
    """
    Multi-Scale SSIM损失函数

    在多个尺度上计算SSIM，更好地捕获不同频率的结构信息。

    Args:
        window_size (int): 高斯窗口大小
        loss_weight (float): 损失权重
        size_average (bool): 是否取平均
        weights (List[float]): 各尺度的权重，默认 [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    """

    def __init__(self, window_size: int = 11, loss_weight: float = 1.0,
                 size_average: bool = True, weights: Optional[List[float]] = None):
        super(MS_SSIM_Loss, self).__init__()
        self.window_size = window_size
        self.loss_weight = loss_weight
        self.size_average = size_average

        if weights is None:
            # 默认的MS-SSIM权重
            weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
        self.register_buffer('weights', torch.tensor(weights))

        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def _ssim_per_scale(self, img1: torch.Tensor, img2: torch.Tensor,
                        window: torch.Tensor) -> tuple:
        """
        计算单个尺度的SSIM分量

        Returns:
            (contrast_sensitivity, structure_comparison)
        """
        _, channel, _, _ = img1.size()
        padding = self.window_size // 2

        mu1 = F.conv2d(img1, window, padding=padding, groups=channel)
        mu2 = F.conv2d(img2, window, padding=padding, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, window, padding=padding, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=padding, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=padding, groups=channel) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        # 亮度比较
        l = (2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)
        # 对比度-结构比较
        cs = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)

        return l.mean(), cs.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            pred: 预测图像
            target: 目标图像

        Returns:
            MS-SSIM损失值 (1 - MS_SSIM)
        """
        _, channel, _, _ = pred.size()

        if channel == self.channel and self.window.data.type() == pred.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)
            if pred.is_cuda:
                window = window.cuda(pred.get_device())
            window = window.type_as(pred)
            self.window = window
            self.channel = channel

        levels = self.weights.size(0)
        mcs = []

        for i in range(levels):
            l, cs = self._ssim_per_scale(pred, target, window)

            if i < levels - 1:
                mcs.append(cs)
                # 下采样
                pred = F.avg_pool2d(pred, 2, 2)
                target = F.avg_pool2d(target, 2, 2)

        mcs.append(l)  # 最后一个尺度使用亮度

        # 计算MS-SSIM
        mcs = torch.stack(mcs)
        ms_ssim = torch.prod(mcs ** self.weights[:len(mcs)].to(mcs.device))

        return (1. - ms_ssim) * self.loss_weight
