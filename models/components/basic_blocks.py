# -*- coding: utf-8 -*-
"""
基础模块定义

包含网络中使用的基础构建块:
- LayerNorm: 通道优先的LayerNorm
- NormDownsample/NormUpsample: 带归一化的上下采样
- CAB: 交叉注意力块
- IEL: 强度增强层
- LCA: 轻量级交叉注意力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Optional


class LayerNorm(nn.Module):
    """
    支持两种数据格式的LayerNorm

    channels_last: 输入形状 (B, H, W, C)
    channels_first: 输入形状 (B, C, H, W)

    Args:
        normalized_shape: 归一化的维度
        eps: 数值稳定性常数
        data_format: 数据格式，'channels_last' 或 'channels_first'
    """

    def __init__(self, normalized_shape: int, eps: float = 1e-6,
                 data_format: str = "channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError(f"不支持的数据格式: {data_format}")
        self.normalized_shape = (normalized_shape,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class NormDownsample(nn.Module):
    """
    带归一化的下采样模块

    Args:
        in_ch: 输入通道数
        out_ch: 输出通道数
        scale: 下采样比例，默认0.5
        use_norm: 是否使用LayerNorm，默认False
    """

    def __init__(self, in_ch: int, out_ch: int, scale: float = 0.5,
                 use_norm: bool = False):
        super(NormDownsample, self).__init__()
        self.use_norm = use_norm
        if self.use_norm:
            self.norm = LayerNorm(out_ch)
        self.prelu = nn.PReLU()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        x = self.prelu(x)
        if self.use_norm:
            x = self.norm(x)
        return x


class NormUpsample(nn.Module):
    """
    带归一化的上采样模块 (带跳跃连接)

    Args:
        in_ch: 输入通道数
        out_ch: 输出通道数
        scale: 上采样比例，默认2
        use_norm: 是否使用LayerNorm，默认False
    """

    def __init__(self, in_ch: int, out_ch: int, scale: int = 2,
                 use_norm: bool = False):
        super(NormUpsample, self).__init__()
        self.use_norm = use_norm
        if self.use_norm:
            self.norm = LayerNorm(out_ch)
        self.prelu = nn.PReLU()
        self.up_scale = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale)
        )
        self.up = nn.Conv2d(out_ch * 2, out_ch, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 主特征
            skip: 跳跃连接特征

        Returns:
            融合后的上采样特征
        """
        x = self.up_scale(x)
        x = torch.cat([x, skip], dim=1)
        x = self.up(x)
        x = self.prelu(x)
        if self.use_norm:
            return self.norm(x)
        return x


class CAB(nn.Module):
    """
    交叉注意力块 (Cross Attention Block)

    实现轻量级的交叉注意力，用于I和HV分支之间的信息交互。

    Args:
        dim: 特征维度
        num_heads: 注意力头数
        bias: 是否使用偏置
    """

    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super(CAB, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1,
                                  padding=1, groups=dim, bias=bias)
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, stride=1,
                                   padding=1, groups=dim * 2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Query来源特征
            y: Key/Value来源特征

        Returns:
            注意力输出
        """
        b, c, h, w = x.shape

        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                       head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out


class IEL(nn.Module):
    """
    强度增强层 (Intensity Enhancement Layer)

    使用门控机制增强特征表示。

    Args:
        dim: 特征维度
        ffn_expansion_factor: 扩展因子
        bias: 是否使用偏置
    """

    def __init__(self, dim: int, ffn_expansion_factor: float = 2.66,
                 bias: bool = False):
        super(IEL, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features * 2, bias=bias)
        self.dwconv1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3,
                                 stride=1, padding=1, groups=hidden_features, bias=bias)
        self.dwconv2 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3,
                                 stride=1, padding=1, groups=hidden_features, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x1 = self.tanh(self.dwconv1(x1)) + x1
        x2 = self.tanh(self.dwconv2(x2)) + x2
        x = x1 * x2
        x = self.project_out(x)
        return x


class HV_LCA(nn.Module):
    """
    HV分支的轻量级交叉注意力

    Args:
        dim: 特征维度
        num_heads: 注意力头数
        bias: 是否使用偏置
    """

    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super(HV_LCA, self).__init__()
        self.gdfn = IEL(dim)
        self.norm = LayerNorm(dim)
        self.ffn = CAB(dim, num_heads, bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x + self.ffn(self.norm(x), self.norm(y))
        x = self.gdfn(self.norm(x))
        return x


class I_LCA(nn.Module):
    """
    I分支的轻量级交叉注意力

    Args:
        dim: 特征维度
        num_heads: 注意力头数
        bias: 是否使用偏置
    """

    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super(I_LCA, self).__init__()
        self.norm = LayerNorm(dim)
        self.gdfn = IEL(dim)
        self.ffn = CAB(dim, num_heads, bias=bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x + self.ffn(self.norm(x), self.norm(y))
        x = x + self.gdfn(self.norm(x))
        return x


class ConvBlock(nn.Module):
    """
    基础卷积块

    Args:
        in_ch: 输入通道数
        out_ch: 输出通道数
        kernel_size: 卷积核大小
        use_bn: 是否使用BatchNorm
        activation: 激活函数类型
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3,
                 use_bn: bool = True, activation: str = 'prelu'):
        super(ConvBlock, self).__init__()

        padding = kernel_size // 2
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=not use_bn)
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))

        if activation == 'prelu':
            layers.append(nn.PReLU())
        elif activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        elif activation == 'gelu':
            layers.append(nn.GELU())
        elif activation == 'none':
            pass
        else:
            raise ValueError(f"未知的激活函数: {activation}")

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """
    残差块

    Args:
        channels: 通道数
        use_bn: 是否使用BatchNorm
    """

    def __init__(self, channels: int, use_bn: bool = True):
        super(ResidualBlock, self).__init__()
        self.conv1 = ConvBlock(channels, channels, use_bn=use_bn)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=not use_bn)
        if use_bn:
            self.bn = nn.BatchNorm2d(channels)
        else:
            self.bn = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.bn(self.conv2(out))
        return out + residual
