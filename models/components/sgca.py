# -*- coding: utf-8 -*-
"""
结构引导交叉注意力模块 (Structure-Guided Cross Attention)

将门控后的结构先验注入主网络特征中，通过交叉注意力机制实现
结构信息的自适应融合。

设计要点:
- Q 来自主特征 F
- K, V 来自门控结构先验 E_gated
- 可学习的 β 控制注入强度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Optional


class SGCA(nn.Module):
    """
    结构引导交叉注意力

    通过交叉注意力机制将结构先验信息注入主特征流。

    Args:
        dim (int): 特征维度
        num_heads (int): 注意力头数
        bias (bool): 是否使用偏置
        dim_head (int): 每个头的维度，默认为 dim // num_heads
        dropout (float): Dropout比率
    """

    def __init__(self, dim: int, num_heads: int = 8, bias: bool = False,
                 dim_head: Optional[int] = None, dropout: float = 0.0):
        super(SGCA, self).__init__()

        self.num_heads = num_heads
        self.dim = dim
        self.dim_head = dim_head if dim_head else dim // num_heads

        # 温度参数 (可学习)
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        # Q来自主特征
        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1,
                                  padding=1, groups=dim, bias=bias)

        # K, V来自结构先验
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, stride=1,
                                   padding=1, groups=dim * 2, bias=bias)

        # 输出投影
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        # 可学习的注入强度参数 β = sigmoid(beta_raw)
        self.beta_raw = nn.Parameter(torch.zeros(1))

        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    @property
    def beta(self) -> torch.Tensor:
        """获取注入强度 β ∈ (0, 1)"""
        return torch.sigmoid(self.beta_raw)

    def forward(self, x: torch.Tensor, structure: torch.Tensor,
                gate: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 主特征，形状为 [B, C, H, W]
            structure: 结构先验特征，形状为 [B, C, H, W]
            gate: 可选的门控权重，形状为 [B, 1, H, W]，值域 (0, 1)

        Returns:
            注入结构信息后的特征，形状为 [B, C, H, W]
        """
        b, c, h, w = x.shape

        # 应用门控
        if gate is not None:
            structure_gated = structure * gate
        else:
            structure_gated = structure

        # 计算Q (来自主特征)
        q = self.q_dwconv(self.q(x))

        # 计算K, V (来自门控结构)
        kv = self.kv_dwconv(self.kv(structure_gated))
        k, v = kv.chunk(2, dim=1)

        # 重排为多头格式
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        # 归一化Q和K
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # 计算注意力
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        # 应用注意力
        out = attn @ v

        # 重排回原始格式
        out = rearrange(out, 'b head c (h w) -> b (head c) h w',
                       head=self.num_heads, h=h, w=w)

        out = self.project_out(out)

        # 使用可学习的β进行残差连接
        # output = x + β * attention_output
        return x + self.beta * out


class SGCA_Block(nn.Module):
    """
    结构引导交叉注意力块

    包含SGCA和前馈网络，形成完整的Transformer风格块。

    Args:
        dim (int): 特征维度
        num_heads (int): 注意力头数
        ffn_expansion_factor (float): FFN扩展因子
        bias (bool): 是否使用偏置
        dropout (float): Dropout比率
    """

    def __init__(self, dim: int, num_heads: int = 8,
                 ffn_expansion_factor: float = 2.66,
                 bias: bool = False, dropout: float = 0.0):
        super(SGCA_Block, self).__init__()

        # LayerNorm
        self.norm1 = nn.LayerNorm(dim)
        self.norm_s = nn.LayerNorm(dim)  # 结构特征的归一化

        # SGCA
        self.sgca = SGCA(dim, num_heads, bias, dropout=dropout)

        # FFN
        self.norm2 = nn.LayerNorm(dim)
        hidden_features = int(dim * ffn_expansion_factor)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hidden_features, 1, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_features, hidden_features, 3, 1, 1,
                     groups=hidden_features, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden_features, dim, 1, bias=bias)
        )

    def forward(self, x: torch.Tensor, structure: torch.Tensor,
                gate: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 主特征，形状为 [B, C, H, W]
            structure: 结构先验特征，形状为 [B, C, H, W]
            gate: 可选的门控权重

        Returns:
            处理后的特征
        """
        b, c, h, w = x.shape

        # SGCA with LayerNorm
        x_norm = rearrange(x, 'b c h w -> b h w c')
        x_norm = self.norm1(x_norm)
        x_norm = rearrange(x_norm, 'b h w c -> b c h w')

        s_norm = rearrange(structure, 'b c h w -> b h w c')
        s_norm = self.norm_s(s_norm)
        s_norm = rearrange(s_norm, 'b h w c -> b c h w')

        x = self.sgca(x_norm, s_norm, gate)

        # FFN with LayerNorm
        x_norm = rearrange(x, 'b c h w -> b h w c')
        x_norm = self.norm2(x_norm)
        x_norm = rearrange(x_norm, 'b h w c -> b c h w')

        x = x + self.ffn(x_norm)

        return x
