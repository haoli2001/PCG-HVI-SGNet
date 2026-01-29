# -*- coding: utf-8 -*-
"""
颜色不变卷积模块 (Color Invariant Convolution)

实现基于高斯滤波器的颜色不变特征提取，用于提取与光照无关的结构信息。
支持多种颜色不变量: E (边缘), W (Weber), C (色度), N (归一化), H (色调)

对于低光图像增强任务，推荐使用 'W' (Weber不变量)，因为它对光照变化具有良好的鲁棒性。

参考: imagine/Enhancement/test/ciconv2d0.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def gaussian_basis_filters(scale: torch.Tensor, gpu: Optional[int], k: int = 3) -> torch.Tensor:
    """
    生成高斯基滤波器组

    Args:
        scale: 尺度参数 (可学习)
        gpu: GPU设备ID
        k: 滤波器截断系数，滤波器大小为 2 * ceil(k * sigma) + 1

    Returns:
        滤波器组，形状为 [3, 1, H, W]，包含:
        - g: 高斯平滑滤波器
        - dgdx: x方向高斯导数滤波器
        - dgdy: y方向高斯导数滤波器
    """
    std = torch.pow(2, scale)

    # 计算滤波器大小
    filtersize = torch.ceil(k * std + 0.5)
    x = torch.arange(start=-filtersize.item(), end=filtersize.item() + 1)
    if gpu is not None:
        x = x.cuda(gpu)
        std = std.cuda(gpu)
    x = torch.meshgrid([x, x], indexing='ij')

    # 高斯滤波器
    g = torch.exp(-(x[0] / std)**2 / 2) * torch.exp(-(x[1] / std)**2 / 2)
    g = g / torch.sum(g)  # 归一化

    # x方向高斯导数滤波器
    dgdx = -x[0] / (std**3 * 2 * math.pi) * torch.exp(-(x[0] / std)**2 / 2) * torch.exp(-(x[1] / std)**2 / 2)
    dgdx = dgdx / torch.sum(torch.abs(dgdx))  # 归一化

    # y方向高斯导数滤波器
    dgdy = -x[1] / (std**3 * 2 * math.pi) * torch.exp(-(x[1] / std)**2 / 2) * torch.exp(-(x[0] / std)**2 / 2)
    dgdy = dgdy / torch.sum(torch.abs(dgdy))  # 归一化

    # 堆叠并扩展维度
    basis_filter = torch.stack([g, dgdx, dgdy], dim=0)[:, None, :, :]

    return basis_filter


# 颜色不变量计算函数
EPS = 1e-5


def E_inv(E, Ex, Ey, El, Elx, Ely, Ell, Ellx, Elly):
    """边缘强度不变量"""
    E_out = Ex**2 + Ey**2 + Elx**2 + Ely**2 + Ellx**2 + Elly**2
    return E_out


def W_inv(E, Ex, Ey, El, Elx, Ely, Ell, Ellx, Elly):
    """Weber不变量 - 对光照变化鲁棒"""
    Wx = Ex / (E + EPS)
    Wlx = Elx / (E + EPS)
    Wllx = Ellx / (E + EPS)
    Wy = Ey / (E + EPS)
    Wly = Ely / (E + EPS)
    Wlly = Elly / (E + EPS)

    W = Wx**2 + Wy**2 + Wlx**2 + Wly**2 + Wllx**2 + Wlly**2
    return W


def C_inv(E, Ex, Ey, El, Elx, Ely, Ell, Ellx, Elly):
    """色度不变量"""
    Clx = (Elx * E - El * Ex) / (E**2 + EPS)
    Cly = (Ely * E - El * Ey) / (E**2 + EPS)
    Cllx = (Ellx * E - Ell * Ex) / (E**2 + EPS)
    Clly = (Elly * E - Ell * Ey) / (E**2 + EPS)

    C = Cllx**2 + Clly**2 + Clx**2 + Cly**2
    return C


def N_inv(E, Ex, Ey, El, Elx, Ely, Ell, Ellx, Elly):
    """归一化不变量"""
    Nlx = (Elx * E - El * Ex) / (E**2 + EPS)
    Nly = (Ely * E - El * Ey) / (E**2 + EPS)
    Nllx = (Ellx * E**2 - Ell * Ex * E - 2 * Elx * El * E + 2 * El**2 * Ex) / (E**3 + EPS)
    Nlly = (Elly * E**2 - Ell * Ey * E - 2 * Ely * El * E + 2 * El**2 * Ey) / (E**3 + EPS)

    N = Nlx**2 + Nly**2 + Nllx**2 + Nlly**2
    return N


def H_inv(E, Ex, Ey, El, Elx, Ely, Ell, Ellx, Elly):
    """色调不变量"""
    Hx = (Ell * Elx - El * Ellx) / (El**2 + Ell**2 + EPS)
    Hy = (Ell * Ely - El * Elly) / (El**2 + Ell**2 + EPS)
    H = Hx**2 + Hy**2
    return H


# 不变量函数映射
INV_SWITCHER = {
    'E': E_inv,
    'W': W_inv,
    'C': C_inv,
    'N': N_inv,
    'H': H_inv
}


class CIConv2d(nn.Module):
    """
    颜色不变卷积层

    将RGB图像转换为颜色不变特征图，用于提取与光照无关的结构信息。

    Args:
        invariant (str): 不变量类型，可选 'E', 'W', 'C', 'N', 'H'
            - 'E': 边缘强度
            - 'W': Weber不变量 (推荐用于低光增强)
            - 'C': 色度
            - 'N': 归一化
            - 'H': 色调
        k (int): 高斯滤波器截断系数
        scale (float): 初始尺度参数
        input_clamp (float): 输入下限截断，用于数值稳定性
    """

    def __init__(self, invariant: str = 'W', k: int = 3, scale: float = 0.0,
                 input_clamp: float = 1e-3):
        super(CIConv2d, self).__init__()
        assert invariant in ['E', 'H', 'N', 'W', 'C'], f'无效的不变量类型: {invariant}'
        self.inv_function = INV_SWITCHER[invariant]
        self.invariant_type = invariant
        self.input_clamp = input_clamp

        self.use_cuda = torch.cuda.is_available()
        self.gpu = torch.cuda.current_device() if self.use_cuda else None

        # 高斯颜色模型矩阵 (RGB到E, El, Ell的转换)
        self.register_buffer('gcm', torch.tensor([
            [0.06, 0.63, 0.27],
            [0.30, 0.04, -0.35],
            [0.34, -0.60, 0.17]
        ]))
        self.k = k

        # 可学习的尺度参数
        self.scale = nn.Parameter(torch.tensor([scale]), requires_grad=True)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            batch: 输入RGB图像，形状为 [B, 3, H, W]，值域 [0, 1]

        Returns:
            颜色不变特征图，形状为 [B, 1, H, W]
        """
        # 输入下限截断，确保数值稳定性
        batch = torch.clamp(batch, min=self.input_clamp)

        # 限制尺度参数范围
        self.scale.data = torch.clamp(self.scale.data, min=-2.5, max=2.5)

        # 通过高斯颜色模型计算 E, El, Ell
        in_shape = batch.shape  # [B, C, H, W]
        batch_flat = batch.view((in_shape[:2] + (-1,)))  # [B, C, H*W]
        batch_gcm = torch.matmul(self.gcm.to(batch.device), batch_flat)  # [B, 3, H*W]
        batch_gcm = batch_gcm.view((in_shape[0],) + (3,) + in_shape[2:])  # [B, 3, H, W]
        E, El, Ell = torch.split(batch_gcm, 1, dim=1)

        # 生成高斯滤波器
        w = gaussian_basis_filters(scale=self.scale, gpu=self.gpu if batch.is_cuda else None)
        w = w.to(batch.device).to(batch.dtype)

        # 卷积计算导数
        padding = int(w.shape[2] // 2)
        E_out = F.conv2d(input=E, weight=w, padding=padding)
        El_out = F.conv2d(input=El, weight=w, padding=padding)
        Ell_out = F.conv2d(input=Ell, weight=w, padding=padding)

        # 分离各分量
        E_val, Ex, Ey = torch.split(E_out, 1, dim=1)
        El_val, Elx, Ely = torch.split(El_out, 1, dim=1)
        Ell_val, Ellx, Elly = torch.split(Ell_out, 1, dim=1)

        # 计算不变量
        inv_out = self.inv_function(E_val, Ex, Ey, El_val, Elx, Ely, Ell_val, Ellx, Elly)

        # Instance Normalization + Log变换，确保输出稳定
        inv_out = F.instance_norm(torch.log(inv_out + EPS))

        return inv_out
