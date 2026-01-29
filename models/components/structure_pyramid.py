# -*- coding: utf-8 -*-
"""
多尺度结构金字塔模块 (Structure Pyramid)

将CIConv提取的颜色不变结构特征构建成多尺度金字塔，
用于在编解码器的不同尺度上提供结构引导信息。

支持的尺度: 1/1, 1/2, 1/4, 1/8 (原始分辨率)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class StructurePyramid(nn.Module):
    """
    多尺度结构金字塔

    将输入的结构特征图下采样到多个尺度，并通过卷积层提取多尺度结构特征。

    Args:
        in_channels (int): 输入通道数 (CIConv输出通常为1)
        out_channels (List[int]): 各尺度输出通道数，例如 [32, 64, 128, 256]
        num_scales (int): 金字塔层数，默认4
    """

    def __init__(self, in_channels: int = 1, out_channels: List[int] = None,
                 num_scales: int = 4):
        super(StructurePyramid, self).__init__()

        if out_channels is None:
            out_channels = [32, 64, 128, 256]
        assert len(out_channels) == num_scales, \
            f"out_channels长度({len(out_channels)})必须等于num_scales({num_scales})"

        self.num_scales = num_scales
        self.out_channels = out_channels

        # 各尺度的特征提取器
        self.scale_convs = nn.ModuleList()
        for i, out_ch in enumerate(out_channels):
            if i == 0:
                # 第一尺度直接从输入提取
                conv = nn.Sequential(
                    nn.Conv2d(in_channels, out_ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.PReLU()
                )
            else:
                # 后续尺度从上一尺度下采样后提取
                conv = nn.Sequential(
                    nn.Conv2d(out_channels[i-1], out_ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.PReLU()
                )
            self.scale_convs.append(conv)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入结构特征图，形状为 [B, 1, H, W]

        Returns:
            多尺度结构特征列表:
            - scale_0: [B, C0, H, W] (原始分辨率)
            - scale_1: [B, C1, H/2, W/2]
            - scale_2: [B, C2, H/4, W/4]
            - scale_3: [B, C3, H/8, W/8]
        """
        pyramid = []
        feat = x

        for i in range(self.num_scales):
            if i == 0:
                # 第一尺度
                feat = self.scale_convs[i](feat)
            else:
                # 下采样并提取特征
                feat = F.avg_pool2d(feat, kernel_size=2, stride=2)
                feat = self.scale_convs[i](feat)

            pyramid.append(feat)

        return pyramid


class LightweightStructurePyramid(nn.Module):
    """
    轻量级结构金字塔

    使用深度可分离卷积减少参数量，适合资源受限场景。

    Args:
        in_channels (int): 输入通道数
        out_channels (List[int]): 各尺度输出通道数
        num_scales (int): 金字塔层数
    """

    def __init__(self, in_channels: int = 1, out_channels: List[int] = None,
                 num_scales: int = 4):
        super(LightweightStructurePyramid, self).__init__()

        if out_channels is None:
            out_channels = [32, 64, 128, 256]
        assert len(out_channels) == num_scales

        self.num_scales = num_scales
        self.out_channels = out_channels

        # 各尺度的深度可分离卷积
        self.scale_convs = nn.ModuleList()
        for i, out_ch in enumerate(out_channels):
            in_ch = in_channels if i == 0 else out_channels[i-1]
            conv = nn.Sequential(
                # 深度卷积
                nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.PReLU(),
                # 点卷积
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.PReLU()
            )
            self.scale_convs.append(conv)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入结构特征图

        Returns:
            多尺度结构特征列表
        """
        pyramid = []
        feat = x

        for i in range(self.num_scales):
            if i > 0:
                feat = F.avg_pool2d(feat, kernel_size=2, stride=2)
            feat = self.scale_convs[i](feat)
            pyramid.append(feat)

        return pyramid
