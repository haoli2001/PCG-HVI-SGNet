# -*- coding: utf-8 -*-
"""
双分支解码器模块 (Dual Branch Decoder)

实现U-Net风格的解码器，分别处理I分量和HV分量，
支持SGCA结构引导交叉注意力的注入。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional

from .basic_blocks import (
    LayerNorm, NormUpsample, I_LCA, HV_LCA
)
from .sgca import SGCA


class DualBranchDecoder(nn.Module):
    """
    双分支解码器

    分别解码I分量和HV分量，支持在指定尺度上注入结构引导信息。

    Args:
        channels (List[int]): 各层通道数，例如 [36, 36, 72, 144]
        heads (List[int]): 各层注意力头数，例如 [1, 2, 4, 8]
        use_norm (bool): 是否在上采样时使用归一化
        sgca_scales (List[int]): 启用SGCA的尺度索引，例如 [2, 3] 表示在1/4和1/8分辨率启用
        structure_channels (List[int]): 结构金字塔各尺度通道数
    """

    def __init__(self, channels: List[int] = None, heads: List[int] = None,
                 use_norm: bool = False, sgca_scales: List[int] = None,
                 structure_channels: List[int] = None):
        super(DualBranchDecoder, self).__init__()

        if channels is None:
            channels = [36, 36, 72, 144]
        if heads is None:
            heads = [1, 2, 4, 8]
        if sgca_scales is None:
            sgca_scales = [2, 3]  # 默认在1/4和1/8分辨率启用
        if structure_channels is None:
            structure_channels = [32, 64, 128, 256]

        self.sgca_scales = sgca_scales

        ch1, ch2, ch3, ch4 = channels
        head1, head2, head3, head4 = heads

        # HV分支解码器
        self.HVD_block3 = NormUpsample(ch4, ch3, use_norm=use_norm)
        self.HVD_block2 = NormUpsample(ch3, ch2, use_norm=use_norm)
        self.HVD_block1 = NormUpsample(ch2, ch1, use_norm=use_norm)
        self.HVD_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 2, 3, stride=1, padding=0, bias=False)  # HV: 2通道输出
        )

        # I分支解码器
        self.ID_block3 = NormUpsample(ch4, ch3, use_norm=use_norm)
        self.ID_block2 = NormUpsample(ch3, ch2, use_norm=use_norm)
        self.ID_block1 = NormUpsample(ch2, ch1, use_norm=use_norm)
        self.ID_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 1, 3, stride=1, padding=0, bias=False)  # I: 1通道输出
        )

        # 轻量级交叉注意力 (解码阶段)
        self.HV_LCA4 = HV_LCA(ch4, head4)
        self.HV_LCA5 = HV_LCA(ch3, head3)
        self.HV_LCA6 = HV_LCA(ch2, head2)

        self.I_LCA4 = I_LCA(ch4, head4)
        self.I_LCA5 = I_LCA(ch3, head3)
        self.I_LCA6 = I_LCA(ch2, head2)

        # SGCA模块 (仅在指定尺度启用)
        self.sgca_i_modules = nn.ModuleDict()
        self.sgca_hv_modules = nn.ModuleDict()

        # 结构特征投影 (将结构金字塔特征映射到解码器通道)
        self.struct_projections = nn.ModuleDict()

        for scale_idx in sgca_scales:
            if scale_idx == 3:  # 瓶颈层 (1/8分辨率)
                self.sgca_i_modules['scale3'] = SGCA(ch4, heads[-1])
                self.sgca_hv_modules['scale3'] = SGCA(ch4, heads[-1])
                self.struct_projections['scale3'] = nn.Conv2d(
                    structure_channels[3], ch4, 1, bias=False
                )
            elif scale_idx == 2:  # 1/4分辨率
                self.sgca_i_modules['scale2'] = SGCA(ch3, heads[-2])
                self.sgca_hv_modules['scale2'] = SGCA(ch3, heads[-2])
                self.struct_projections['scale2'] = nn.Conv2d(
                    structure_channels[2], ch3, 1, bias=False
                )
            elif scale_idx == 1:  # 1/2分辨率
                self.sgca_i_modules['scale1'] = SGCA(ch2, heads[-3])
                self.sgca_hv_modules['scale1'] = SGCA(ch2, heads[-3])
                self.struct_projections['scale1'] = nn.Conv2d(
                    structure_channels[1], ch2, 1, bias=False
                )
            elif scale_idx == 0:  # 原始分辨率
                self.sgca_i_modules['scale0'] = SGCA(ch1, heads[-4])
                self.sgca_hv_modules['scale0'] = SGCA(ch1, heads[-4])
                self.struct_projections['scale0'] = nn.Conv2d(
                    structure_channels[0], ch1, 1, bias=False
                )

    def forward(self, hv_bottleneck: torch.Tensor, i_bottleneck: torch.Tensor,
                hv_skips: List[torch.Tensor], i_skips: List[torch.Tensor],
                structure_pyramid: Optional[List[torch.Tensor]] = None,
                gates: Optional[List[torch.Tensor]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            hv_bottleneck: HV分支瓶颈特征
            i_bottleneck: I分支瓶颈特征
            hv_skips: HV分支跳跃连接列表 [level0, level1, level2]
            i_skips: I分支跳跃连接列表 [level0, level1, level2]
            structure_pyramid: 多尺度结构特征列表 (可选)
            gates: 多尺度门控权重列表 (可选)

        Returns:
            hv_out: HV分量输出，形状为 [B, 2, H, W]
            i_out: I分量输出，形状为 [B, 1, H, W]
        """
        # 瓶颈层交互
        i_dec4 = self.I_LCA4(i_bottleneck, hv_bottleneck)
        hv_4 = self.HV_LCA4(hv_bottleneck, i_bottleneck)

        # SGCA注入 (瓶颈层, scale=3)
        if 3 in self.sgca_scales and structure_pyramid is not None:
            struct_feat = self.struct_projections['scale3'](structure_pyramid[3])
            gate = gates[3] if gates is not None else None
            i_dec4 = self.sgca_i_modules['scale3'](i_dec4, struct_feat, gate)
            hv_4 = self.sgca_hv_modules['scale3'](hv_4, struct_feat, gate)

        # Level 3 -> Level 2 上采样
        hv_3 = self.HVD_block3(hv_4, hv_skips[2])
        i_dec3 = self.ID_block3(i_dec4, i_skips[2])

        i_dec3 = self.I_LCA5(i_dec3, hv_3)
        hv_3 = self.HV_LCA5(hv_3, i_dec3)

        # SGCA注入 (scale=2)
        if 2 in self.sgca_scales and structure_pyramid is not None:
            struct_feat = self.struct_projections['scale2'](structure_pyramid[2])
            gate = gates[2] if gates is not None else None
            i_dec3 = self.sgca_i_modules['scale2'](i_dec3, struct_feat, gate)
            hv_3 = self.sgca_hv_modules['scale2'](hv_3, struct_feat, gate)

        # Level 2 -> Level 1 上采样
        hv_2 = self.HVD_block2(hv_3, hv_skips[1])
        i_dec2 = self.ID_block2(i_dec3, i_skips[1])

        i_dec2 = self.I_LCA6(i_dec2, hv_2)
        hv_2 = self.HV_LCA6(hv_2, i_dec2)

        # SGCA注入 (scale=1) - 可选
        if 1 in self.sgca_scales and structure_pyramid is not None:
            struct_feat = self.struct_projections['scale1'](structure_pyramid[1])
            gate = gates[1] if gates is not None else None
            i_dec2 = self.sgca_i_modules['scale1'](i_dec2, struct_feat, gate)
            hv_2 = self.sgca_hv_modules['scale1'](hv_2, struct_feat, gate)

        # Level 1 -> Level 0 上采样
        i_dec1 = self.ID_block1(i_dec2, i_skips[0])
        hv_1 = self.HVD_block1(hv_2, hv_skips[0])

        # SGCA注入 (scale=0) - 可选
        if 0 in self.sgca_scales and structure_pyramid is not None:
            struct_feat = self.struct_projections['scale0'](structure_pyramid[0])
            gate = gates[0] if gates is not None else None
            i_dec1 = self.sgca_i_modules['scale0'](i_dec1, struct_feat, gate)
            hv_1 = self.sgca_hv_modules['scale0'](hv_1, struct_feat, gate)

        # 输出层
        i_out = self.ID_block0(i_dec1)
        hv_out = self.HVD_block0(hv_1)

        return hv_out, i_out


class SimpleDualBranchDecoder(nn.Module):
    """
    简化版双分支解码器

    不包含LCA交互，仅用于消融实验。

    Args:
        channels (List[int]): 各层通道数
        use_norm (bool): 是否使用归一化
    """

    def __init__(self, channels: List[int] = None, use_norm: bool = False):
        super(SimpleDualBranchDecoder, self).__init__()

        if channels is None:
            channels = [36, 36, 72, 144]

        ch1, ch2, ch3, ch4 = channels

        # HV分支
        self.hv_ups = nn.ModuleList([
            NormUpsample(ch4, ch3, use_norm=use_norm),
            NormUpsample(ch3, ch2, use_norm=use_norm),
            NormUpsample(ch2, ch1, use_norm=use_norm)
        ])
        self.hv_out = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 2, 3, stride=1, padding=0, bias=False)
        )

        # I分支
        self.i_ups = nn.ModuleList([
            NormUpsample(ch4, ch3, use_norm=use_norm),
            NormUpsample(ch3, ch2, use_norm=use_norm),
            NormUpsample(ch2, ch1, use_norm=use_norm)
        ])
        self.i_out = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 1, 3, stride=1, padding=0, bias=False)
        )

    def forward(self, hv_bottleneck: torch.Tensor, i_bottleneck: torch.Tensor,
                hv_skips: List[torch.Tensor], i_skips: List[torch.Tensor],
                structure_pyramid: Optional[List[torch.Tensor]] = None,
                gates: Optional[List[torch.Tensor]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        """
        # HV分支
        hv = hv_bottleneck
        for idx, up in enumerate(self.hv_ups):
            skip_idx = len(hv_skips) - 1 - idx
            hv = up(hv, hv_skips[skip_idx])
        hv_out = self.hv_out(hv)

        # I分支
        i = i_bottleneck
        for idx, up in enumerate(self.i_ups):
            skip_idx = len(i_skips) - 1 - idx
            i = up(i, i_skips[skip_idx])
        i_out = self.i_out(i)

        return hv_out, i_out
