# -*- coding: utf-8 -*-
"""
共享编码器模块 (Shared Encoder)

实现U-Net风格的编码器，分别处理I分量和HV分量，
在各尺度上通过LCA进行信息交互。
"""

import torch
import torch.nn as nn
from typing import List, Tuple

from .basic_blocks import (
    LayerNorm, NormDownsample, I_LCA, HV_LCA
)


class SharedEncoder(nn.Module):
    """
    共享编码器

    分别处理HVI空间的I分量(1通道)和HV分量(2通道)，
    通过轻量级交叉注意力(LCA)在各尺度上进行信息交互。

    Args:
        channels (List[int]): 各层通道数，例如 [36, 36, 72, 144]
        heads (List[int]): 各层注意力头数，例如 [1, 2, 4, 8]
        use_norm (bool): 是否在下采样时使用归一化
    """

    def __init__(self, channels: List[int] = None, heads: List[int] = None,
                 use_norm: bool = False):
        super(SharedEncoder, self).__init__()

        if channels is None:
            channels = [36, 36, 72, 144]
        if heads is None:
            heads = [1, 2, 4, 8]

        assert len(channels) == len(heads), "channels和heads长度必须相同"

        self.num_levels = len(channels)
        ch1, ch2, ch3, ch4 = channels
        head1, head2, head3, head4 = heads

        # HV分支编码器
        self.HVE_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(3, ch1, 3, stride=1, padding=0, bias=False)  # HV+I: 3通道输入
        )
        self.HVE_block1 = NormDownsample(ch1, ch2, use_norm=use_norm)
        self.HVE_block2 = NormDownsample(ch2, ch3, use_norm=use_norm)
        self.HVE_block3 = NormDownsample(ch3, ch4, use_norm=use_norm)

        # I分支编码器
        self.IE_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(1, ch1, 3, stride=1, padding=0, bias=False)  # I: 1通道输入
        )
        self.IE_block1 = NormDownsample(ch1, ch2, use_norm=use_norm)
        self.IE_block2 = NormDownsample(ch2, ch3, use_norm=use_norm)
        self.IE_block3 = NormDownsample(ch3, ch4, use_norm=use_norm)

        # 轻量级交叉注意力 (编码阶段)
        self.HV_LCA1 = HV_LCA(ch2, head2)
        self.HV_LCA2 = HV_LCA(ch3, head3)
        self.HV_LCA3 = HV_LCA(ch4, head4)

        self.I_LCA1 = I_LCA(ch2, head2)
        self.I_LCA2 = I_LCA(ch3, head3)
        self.I_LCA3 = I_LCA(ch4, head4)

        self.channels = channels

    def forward(self, hv: torch.Tensor, i: torch.Tensor) -> Tuple[
        List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor
    ]:
        """
        前向传播

        Args:
            hv: HV分量，形状为 [B, 2, H, W]
            i: I分量，形状为 [B, 1, H, W]

        Returns:
            hv_skips: HV分支的跳跃连接特征列表
            i_skips: I分支的跳跃连接特征列表
            hv_bottleneck: HV分支瓶颈特征
            i_bottleneck: I分支瓶颈特征
        """
        hv_skips = []
        i_skips = []

        # Level 0: 初始特征提取
        i_enc0 = self.IE_block0(i)
        hv_0 = self.HVE_block0(hv)
        i_skips.append(i_enc0)
        hv_skips.append(hv_0)

        # Level 1: 下采样 + LCA
        i_enc1 = self.IE_block1(i_enc0)
        hv_1 = self.HVE_block1(hv_0)

        i_enc1 = self.I_LCA1(i_enc1, hv_1)
        hv_1 = self.HV_LCA1(hv_1, i_enc1)
        i_skips.append(i_enc1)
        hv_skips.append(hv_1)

        # Level 2: 下采样 + LCA
        i_enc2 = self.IE_block2(i_enc1)
        hv_2 = self.HVE_block2(hv_1)

        i_enc2 = self.I_LCA2(i_enc2, hv_2)
        hv_2 = self.HV_LCA2(hv_2, i_enc2)
        i_skips.append(i_enc2)
        hv_skips.append(hv_2)

        # Level 3: 下采样到瓶颈 + LCA
        i_enc3 = self.IE_block3(i_enc2)
        hv_3 = self.HVE_block3(hv_2)

        i_bottleneck = self.I_LCA3(i_enc3, hv_3)
        hv_bottleneck = self.HV_LCA3(hv_3, i_enc3)

        return hv_skips, i_skips, hv_bottleneck, i_bottleneck


class LightweightSharedEncoder(nn.Module):
    """
    轻量级共享编码器

    使用更少的参数实现编码功能。

    Args:
        base_channels (int): 基础通道数
        num_levels (int): 编码器层数
    """

    def __init__(self, base_channels: int = 32, num_levels: int = 4):
        super(LightweightSharedEncoder, self).__init__()

        self.num_levels = num_levels

        # 计算各层通道数
        channels = [base_channels * (2 ** i) for i in range(num_levels)]

        # I分支
        self.i_stem = nn.Sequential(
            nn.Conv2d(1, channels[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.PReLU()
        )

        self.i_downs = nn.ModuleList()
        for i in range(num_levels - 1):
            self.i_downs.append(nn.Sequential(
                nn.Conv2d(channels[i], channels[i+1], 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(channels[i+1]),
                nn.PReLU()
            ))

        # HV分支
        self.hv_stem = nn.Sequential(
            nn.Conv2d(2, channels[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.PReLU()
        )

        self.hv_downs = nn.ModuleList()
        for i in range(num_levels - 1):
            self.hv_downs.append(nn.Sequential(
                nn.Conv2d(channels[i], channels[i+1], 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(channels[i+1]),
                nn.PReLU()
            ))

        self.channels = channels

    def forward(self, hv: torch.Tensor, i: torch.Tensor) -> Tuple[
        List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor
    ]:
        """
        前向传播

        Returns:
            hv_skips, i_skips, hv_bottleneck, i_bottleneck
        """
        hv_skips = []
        i_skips = []

        # Stem
        i_feat = self.i_stem(i)
        hv_feat = self.hv_stem(hv)
        i_skips.append(i_feat)
        hv_skips.append(hv_feat)

        # 下采样
        for i_down, hv_down in zip(self.i_downs, self.hv_downs):
            i_feat = i_down(i_feat)
            hv_feat = hv_down(hv_feat)
            i_skips.append(i_feat)
            hv_skips.append(hv_feat)

        return hv_skips[:-1], i_skips[:-1], hv_skips[-1], i_skips[-1]
