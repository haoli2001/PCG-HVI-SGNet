# -*- coding: utf-8 -*-
"""
HVI颜色空间变换模块

基于HVI-CIDNet实现，实现RGB与HVI颜色空间之间的双向转换。
HVI空间将颜色分解为色调(H)、浓度(V)和强度(I)三个分量，
其中I分量与亮度直接相关，适合低光图像增强任务。

参考: HVI-CIDNet/net/HVI_transform.py
"""

import torch
import torch.nn as nn

PI = 3.141592653589793


class RGB_HVI(nn.Module):
    """
    RGB与HVI颜色空间双向转换模块

    HVI空间特点:
    - H (Hue): 色调分量，编码为cos(2πh)
    - V (Value): 浓度分量，编码为sin(2πh)
    - I (Intensity): 强度分量，即RGB的最大值

    可学习参数:
    - density_k: 颜色敏感度系数，控制饱和度的亮度依赖性

    Args:
        init_k (float): density_k的初始值，默认0.2
    """

    def __init__(self, init_k: float = 0.2):
        super(RGB_HVI, self).__init__()
        self.density_k = nn.Parameter(torch.full([1], init_k))
        self.gated = False
        self.gated2 = False
        self.alpha = 1.0
        self.alpha_s = 1.3
        self.this_k = 0

    def HVIT(self, img: torch.Tensor) -> torch.Tensor:
        """
        RGB转HVI变换 (正向变换)

        Args:
            img: 输入RGB图像，形状为 [B, 3, H, W]，值域 [0, 1]

        Returns:
            HVI图像，形状为 [B, 3, H, W]
            - 通道0: H分量 (色调余弦编码)
            - 通道1: V分量 (色调正弦编码)
            - 通道2: I分量 (强度)
        """
        eps = 1e-8
        device = img.device
        dtypes = img.dtype

        # 计算HSV分量
        hue = torch.zeros(img.shape[0], img.shape[2], img.shape[3],
                         device=device, dtype=dtypes)
        value = img.max(1)[0]
        img_min = img.min(1)[0]

        # 根据最大通道计算色调
        hue[img[:, 2] == value] = 4.0 + (
            (img[:, 0] - img[:, 1]) / (value - img_min + eps)
        )[img[:, 2] == value]
        hue[img[:, 1] == value] = 2.0 + (
            (img[:, 2] - img[:, 0]) / (value - img_min + eps)
        )[img[:, 1] == value]
        hue[img[:, 0] == value] = (
            0.0 + ((img[:, 1] - img[:, 2]) / (value - img_min + eps))[img[:, 0] == value]
        ) % 6

        # 处理灰度像素
        hue[img.min(1)[0] == value] = 0.0
        hue = hue / 6.0

        # 计算饱和度
        saturation = (value - img_min) / (value + eps)
        saturation[value == 0] = 0

        # 调整维度
        hue = hue.unsqueeze(1)
        saturation = saturation.unsqueeze(1)
        value = value.unsqueeze(1)

        # 应用可学习的颜色敏感度
        k = self.density_k
        self.this_k = k.item()

        color_sensitive = ((value * 0.5 * PI).sin() + eps).pow(k)

        # 计算HVI分量
        ch = (2.0 * PI * hue).cos()
        cv = (2.0 * PI * hue).sin()
        H = color_sensitive * saturation * ch
        V = color_sensitive * saturation * cv
        I = value

        hvi = torch.cat([H, V, I], dim=1)
        return hvi

    def PHVIT(self, img: torch.Tensor) -> torch.Tensor:
        """
        HVI转RGB变换 (逆向变换)

        Args:
            img: 输入HVI图像，形状为 [B, 3, H, W]

        Returns:
            RGB图像，形状为 [B, 3, H, W]，值域 [0, 1]
        """
        eps = 1e-8
        H, V, I = img[:, 0, :, :], img[:, 1, :, :], img[:, 2, :, :]

        # 裁剪到有效范围
        H = torch.clamp(H, -1, 1)
        V = torch.clamp(V, -1, 1)
        I = torch.clamp(I, 0, 1)

        v = I
        k = self.this_k
        color_sensitive = ((v * 0.5 * PI).sin() + eps).pow(k)

        # 反解H和V
        H = H / (color_sensitive + eps)
        V = V / (color_sensitive + eps)
        H = torch.clamp(H, -1, 1)
        V = torch.clamp(V, -1, 1)

        # 计算色调和饱和度
        h = torch.atan2(V + eps, H + eps) / (2 * PI)
        h = h % 1
        s = torch.sqrt(H**2 + V**2 + eps)

        if self.gated:
            s = s * self.alpha_s

        s = torch.clamp(s, 0, 1)
        v = torch.clamp(v, 0, 1)

        # HSV转RGB
        r = torch.zeros_like(h)
        g = torch.zeros_like(h)
        b = torch.zeros_like(h)

        hi = torch.floor(h * 6.0)
        f = h * 6.0 - hi
        p = v * (1. - s)
        q = v * (1. - (f * s))
        t = v * (1. - ((1. - f) * s))

        hi0 = hi == 0
        hi1 = hi == 1
        hi2 = hi == 2
        hi3 = hi == 3
        hi4 = hi == 4
        hi5 = hi == 5

        r[hi0] = v[hi0]
        g[hi0] = t[hi0]
        b[hi0] = p[hi0]

        r[hi1] = q[hi1]
        g[hi1] = v[hi1]
        b[hi1] = p[hi1]

        r[hi2] = p[hi2]
        g[hi2] = v[hi2]
        b[hi2] = t[hi2]

        r[hi3] = p[hi3]
        g[hi3] = q[hi3]
        b[hi3] = v[hi3]

        r[hi4] = t[hi4]
        g[hi4] = p[hi4]
        b[hi4] = v[hi4]

        r[hi5] = v[hi5]
        g[hi5] = p[hi5]
        b[hi5] = q[hi5]

        r = r.unsqueeze(1)
        g = g.unsqueeze(1)
        b = b.unsqueeze(1)
        rgb = torch.cat([r, g, b], dim=1)

        if self.gated2:
            rgb = rgb * self.alpha

        return rgb

    def forward(self, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入图像
            reverse: 是否执行逆变换 (HVI->RGB)

        Returns:
            变换后的图像
        """
        if reverse:
            return self.PHVIT(x)
        else:
            return self.HVIT(x)
