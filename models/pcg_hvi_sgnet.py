# -*- coding: utf-8 -*-
"""
PCG-HVI-SGNet: PLM-CIConv门控结构引导的HVI双分支增强网络

主网络实现，整合所有组件:
- HVI变换: RGB ↔ HVI 双向转换
- PLM: 光度线性化模块
- CIConv: 颜色不变结构提取
- Structure Pyramid: 多尺度结构金字塔
- Noise-Aware Gate: 噪声感知门控
- SGCA: 结构引导交叉注意力
- Dual-Branch Encoder/Decoder: 双分支编解码器

训练阶段:
- Phase 1: 主干预训练，SGCA关闭
- Phase 2: 引入结构注入，门控固定为1
- Phase 3: 启用完整方案，训练门控网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from .components.hvi_transform import RGB_HVI
from .components.plm import PhotometricLinearization
from .components.ciconv import CIConv2d
from .components.structure_pyramid import StructurePyramid
from .components.noise_aware_gate import MultiScaleNoiseAwareGate
from .components.encoder import SharedEncoder
from .components.decoder import DualBranchDecoder


class PCG_HVI_SGNet(nn.Module):
    """
    PLM-CIConv门控结构引导的HVI双分支增强网络

    Args:
        channels (List[int]): 编解码器各层通道数
        heads (List[int]): 各层注意力头数
        use_norm (bool): 是否在上下采样时使用归一化
        plm_mode (str): PLM模式，'fixed' 或 'learnable'
        plm_gamma (float): PLM的gamma值
        ciconv_invariant (str): CIConv不变量类型，推荐 'W'
        ciconv_scale (float): CIConv初始尺度
        structure_channels (List[int]): 结构金字塔各尺度通道数
        sgca_scales (List[int]): 启用SGCA的尺度索引
        gate_kernel_size (int): 门控网络的窗口大小
        gate_hidden_dim (int): 门控网络的隐藏层维度
        training_phase (int): 训练阶段 (1, 2, 3)
    """

    def __init__(
        self,
        channels: List[int] = None,
        heads: List[int] = None,
        use_norm: bool = False,
        plm_mode: str = 'fixed',
        plm_gamma: float = 2.2,
        ciconv_invariant: str = 'W',
        ciconv_scale: float = 0.0,
        structure_channels: List[int] = None,
        sgca_scales: List[int] = None,
        gate_kernel_size: int = 7,
        gate_hidden_dim: int = 32,
        training_phase: int = 1,
        structure_norm: str = 'tanh',
        structure_norm_alpha: float = 1.0
    ):
        super(PCG_HVI_SGNet, self).__init__()

        if channels is None:
            channels = [36, 36, 72, 144]
        if heads is None:
            heads = [1, 2, 4, 8]
        if structure_channels is None:
            structure_channels = [32, 64, 128, 256]
        if sgca_scales is None:
            sgca_scales = [2, 3]  # 默认在1/4和1/8分辨率启用

        self.channels = channels
        self.heads = heads
        self.sgca_scales = sgca_scales
        self.training_phase = training_phase
        self.structure_norm = structure_norm
        self.structure_norm_alpha = structure_norm_alpha

        # HVI变换
        self.hvi_transform = RGB_HVI()

        # PLM光度线性化
        self.plm = PhotometricLinearization(mode=plm_mode, gamma=plm_gamma)

        # CIConv结构提取
        self.ciconv = CIConv2d(invariant=ciconv_invariant, scale=ciconv_scale)

        # 多尺度结构金字塔
        self.structure_pyramid = StructurePyramid(
            in_channels=1,
            out_channels=structure_channels,
            num_scales=4
        )

        # 噪声感知门控
        self.noise_gate = MultiScaleNoiseAwareGate(
            num_scales=4,
            kernel_size=gate_kernel_size,
            hidden_dim=gate_hidden_dim
        )

        # 共享编码器
        self.encoder = SharedEncoder(
            channels=channels,
            heads=heads,
            use_norm=use_norm
        )

        # 双分支解码器
        self.decoder = DualBranchDecoder(
            channels=channels,
            heads=heads,
            use_norm=use_norm,
            sgca_scales=sgca_scales,
            structure_channels=structure_channels
        )

    def set_training_phase(self, phase: int):
        """
        设置训练阶段

        Args:
            phase: 训练阶段
                1 - 主干预训练，SGCA关闭
                2 - 引入结构注入，门控固定为1
                3 - 完整方案，训练门控网络
        """
        assert phase in [1, 2, 3], f"无效的训练阶段: {phase}"
        self.training_phase = phase

        # 根据阶段冻结/解冻相应模块
        if phase == 1:
            # 冻结结构相关模块
            for param in self.plm.parameters():
                param.requires_grad = False
            for param in self.ciconv.parameters():
                param.requires_grad = False
            for param in self.structure_pyramid.parameters():
                param.requires_grad = False
            for param in self.noise_gate.parameters():
                param.requires_grad = False
            for name, module in self.decoder.sgca_i_modules.items():
                for param in module.parameters():
                    param.requires_grad = False
            for name, module in self.decoder.sgca_hv_modules.items():
                for param in module.parameters():
                    param.requires_grad = False

        elif phase == 2:
            # 解冻结构提取模块，冻结门控
            for param in self.plm.parameters():
                param.requires_grad = True
            for param in self.ciconv.parameters():
                param.requires_grad = True
            for param in self.structure_pyramid.parameters():
                param.requires_grad = True
            for param in self.noise_gate.parameters():
                param.requires_grad = False  # 门控仍然冻结
            for name, module in self.decoder.sgca_i_modules.items():
                for param in module.parameters():
                    param.requires_grad = True
            for name, module in self.decoder.sgca_hv_modules.items():
                for param in module.parameters():
                    param.requires_grad = True

        else:  # phase == 3
            # 解冻所有模块
            for param in self.parameters():
                param.requires_grad = True

    def extract_structure(self, rgb: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        提取多尺度结构特征

        Args:
            rgb: 输入RGB图像，形状为 [B, 3, H, W]

        Returns:
            structure_pyramid: 多尺度结构特征列表
            ciconv_out: CIConv原始输出 (用于可视化)
        """
        # 光度线性化
        rgb_linear = self.plm(rgb)

        # CIConv结构提取
        ciconv_out = self.ciconv(rgb_linear)

        # 结构图归一化/限幅
        if self.structure_norm == 'tanh':
            ciconv_out = torch.tanh(self.structure_norm_alpha * ciconv_out)
        elif self.structure_norm == 'none':
            pass
        else:
            raise ValueError(f"未知的structure_norm类型: {self.structure_norm}")

        # 构建多尺度金字塔
        structure_pyramid = self.structure_pyramid(ciconv_out)

        return structure_pyramid, ciconv_out

    def compute_gates(self, intensity: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        计算多尺度门控权重

        Args:
            intensity: I分量，形状为 [B, 1, H, W]

        Returns:
            gates: 各尺度门控权重元组
        """
        return self.noise_gate(intensity)

    def forward(self, x: torch.Tensor, return_intermediate: bool = False) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入低光RGB图像，形状为 [B, 3, H, W]，值域 [0, 1]
            return_intermediate: 是否返回中间结果 (用于可视化/调试)

        Returns:
            output_dict: 包含以下键:
                - 'rgb': 增强后的RGB图像
                - 'hvi': 增强后的HVI图像 (可选)
                - 'structure': CIConv结构图 (可选)
                - 'gates': 门控权重列表 (可选)
        """
        output_dict = {}

        # RGB -> HVI 变换
        hvi = self.hvi_transform.HVIT(x)
        hv = hvi[:, :2, :, :]  # H, V 分量
        i = hvi[:, 2:, :, :]   # I 分量
        hv_in = torch.cat([hv, i], dim=1)  # HV分支输入拼接I

        # 根据训练阶段决定是否使用结构引导
        structure_pyramid = None
        gates = None

        if self.training_phase >= 2:
            # 提取多尺度结构
            structure_pyramid, ciconv_out = self.extract_structure(x)

            if return_intermediate:
                output_dict['structure'] = ciconv_out

            if self.training_phase == 2:
                # Phase 2: 门控固定为1，需要匹配各尺度的空间分辨率
                gates = []
                current_i = i
                for scale_idx in range(4):
                    gates.append(torch.ones_like(current_i))
                    if scale_idx < 3:
                        current_i = F.interpolate(current_i, scale_factor=0.5,
                                                  mode='bilinear', align_corners=False)
                gates = tuple(gates)
            else:
                # Phase 3: 使用噪声感知门控
                gates = self.compute_gates(i)

                if return_intermediate:
                    output_dict['gates'] = gates

        # 编码
        hv_skips, i_skips, hv_bottleneck, i_bottleneck = self.encoder(hv_in, i)

        # 解码 (带结构引导)
        hv_out, i_out = self.decoder(
            hv_bottleneck, i_bottleneck,
            hv_skips, i_skips,
            structure_pyramid, gates
        )

        # 残差连接
        enhanced_hvi = torch.cat([hv_out, i_out], dim=1) + hvi

        # HVI -> RGB 变换
        enhanced_rgb = self.hvi_transform.PHVIT(enhanced_hvi)

        output_dict['rgb'] = enhanced_rgb

        if return_intermediate:
            output_dict['hvi'] = enhanced_hvi
            output_dict['input_hvi'] = hvi

        return output_dict


class PCG_HVI_SGNet_Lite(PCG_HVI_SGNet):
    """
    轻量级版本的PCG-HVI-SGNet

    减少通道数和注意力头数，适合资源受限场景。
    """

    def __init__(self, **kwargs):
        # 覆盖默认参数
        kwargs.setdefault('channels', [24, 24, 48, 96])
        kwargs.setdefault('heads', [1, 1, 2, 4])
        kwargs.setdefault('structure_channels', [16, 32, 64, 128])
        super(PCG_HVI_SGNet_Lite, self).__init__(**kwargs)


def build_model(config: Dict) -> PCG_HVI_SGNet:
    """
    根据配置构建模型

    Args:
        config: 配置字典

    Returns:
        model: 构建的模型实例
    """
    model_type = config.get('model_type', 'default')

    if model_type == 'lite':
        return PCG_HVI_SGNet_Lite(**config.get('model', {}))
    else:
        return PCG_HVI_SGNet(**config.get('model', {}))


if __name__ == '__main__':
    # 测试模型
    model = PCG_HVI_SGNet(training_phase=3)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 测试前向传播
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        output = model(x, return_intermediate=True)

    print(f"输入形状: {x.shape}")
    print(f"输出RGB形状: {output['rgb'].shape}")
    if 'structure' in output:
        print(f"结构图形状: {output['structure'].shape}")
