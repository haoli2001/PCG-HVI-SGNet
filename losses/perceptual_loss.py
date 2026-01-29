# -*- coding: utf-8 -*-
"""
感知损失函数 (Perceptual Loss)

使用预训练的VGG网络提取特征，计算特征空间的距离。
感知损失能够捕获更高层次的语义和结构信息。
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from typing import Dict, List, Optional
from torchvision.models import vgg19, VGG19_Weights


# VGG层名称映射
VGG19_NAMES = [
    'conv1_1', 'relu1_1', 'conv1_2', 'relu1_2', 'pool1',
    'conv2_1', 'relu2_1', 'conv2_2', 'relu2_2', 'pool2',
    'conv3_1', 'relu3_1', 'conv3_2', 'relu3_2', 'conv3_3', 'relu3_3', 'conv3_4', 'relu3_4', 'pool3',
    'conv4_1', 'relu4_1', 'conv4_2', 'relu4_2', 'conv4_3', 'relu4_3', 'conv4_4', 'relu4_4', 'pool4',
    'conv5_1', 'relu5_1', 'conv5_2', 'relu5_2', 'conv5_3', 'relu5_3', 'conv5_4', 'relu5_4', 'pool5'
]


class VGGFeatureExtractor(nn.Module):
    """
    VGG特征提取器

    使用预训练的VGG网络提取指定层的特征。

    Args:
        layer_name_list (List[str]): 要提取特征的层名称列表
        use_input_norm (bool): 是否对输入进行ImageNet归一化
        range_norm (bool): 是否将 [-1, 1] 归一化到 [0, 1]
        requires_grad (bool): 是否需要梯度
    """

    def __init__(self, layer_name_list: List[str] = None,
                 use_input_norm: bool = True,
                 range_norm: bool = False,
                 requires_grad: bool = False):
        super(VGGFeatureExtractor, self).__init__()

        if layer_name_list is None:
            layer_name_list = ['relu1_2', 'relu2_2', 'relu3_4', 'relu4_4', 'relu5_4']

        self.layer_name_list = layer_name_list
        self.use_input_norm = use_input_norm
        self.range_norm = range_norm
        self.names = VGG19_NAMES

        # 找到最深需要的层
        max_idx = 0
        for name in layer_name_list:
            idx = self.names.index(name)
            if idx > max_idx:
                max_idx = idx

        # 加载预训练VGG
        vgg_net = vgg19(weights=VGG19_Weights.IMAGENET1K_V1)
        features = vgg_net.features[:max_idx + 1]

        # 构建网络
        modified_net = OrderedDict()
        for k, v in zip(self.names, features):
            modified_net[k] = v

        self.vgg_net = nn.Sequential(modified_net)

        if not requires_grad:
            self.vgg_net.eval()
            for param in self.parameters():
                param.requires_grad = False

        if self.use_input_norm:
            # ImageNet归一化参数
            self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入图像，形状为 [B, 3, H, W]，值域 [0, 1] 或 [-1, 1]

        Returns:
            各层特征的字典
        """
        if self.range_norm:
            x = (x + 1) / 2
        if self.use_input_norm:
            x = (x - self.mean.to(x.device)) / self.std.to(x.device)

        output = {}
        for key, layer in self.vgg_net._modules.items():
            x = layer(x)
            if key in self.layer_name_list:
                output[key] = x.clone()

        return output


class PerceptualLoss(nn.Module):
    """
    感知损失函数

    使用VGG特征计算预测和目标之间的距离。

    Args:
        layer_weights (Dict[str, float]): 各层的权重
        use_input_norm (bool): 是否对输入进行归一化
        range_norm (bool): 输入是否在 [-1, 1] 范围
        perceptual_weight (float): 感知损失权重
        style_weight (float): 风格损失权重
        criterion (str): 距离度量，'l1' 或 'l2'
    """

    def __init__(self,
                 layer_weights: Dict[str, float] = None,
                 use_input_norm: bool = True,
                 range_norm: bool = False,
                 perceptual_weight: float = 1.0,
                 style_weight: float = 0.0,
                 criterion: str = 'l1'):
        super(PerceptualLoss, self).__init__()

        if layer_weights is None:
            layer_weights = {
                'relu1_2': 0.1,
                'relu2_2': 0.1,
                'relu3_4': 1.0,
                'relu4_4': 1.0,
                'relu5_4': 1.0
            }

        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight
        self.layer_weights = layer_weights

        self.vgg = VGGFeatureExtractor(
            layer_name_list=list(layer_weights.keys()),
            use_input_norm=use_input_norm,
            range_norm=range_norm,
            requires_grad=False
        )

        if criterion == 'l1':
            self.criterion = nn.L1Loss(reduction='mean')
        elif criterion == 'l2':
            self.criterion = nn.MSELoss(reduction='mean')
        else:
            raise ValueError(f"未知的criterion: {criterion}")

    def _gram_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算Gram矩阵 (用于风格损失)
        """
        b, c, h, w = x.size()
        features = x.view(b, c, h * w)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (c * h * w)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            pred: 预测图像
            target: 目标图像

        Returns:
            感知损失值
        """
        # 提取特征
        pred_features = self.vgg(pred)
        target_features = self.vgg(target.detach())

        # 计算感知损失
        percep_loss = 0
        if self.perceptual_weight > 0:
            for k in pred_features.keys():
                percep_loss += self.criterion(
                    pred_features[k], target_features[k]
                ) * self.layer_weights[k]
            percep_loss *= self.perceptual_weight

        # 计算风格损失 (可选)
        style_loss = 0
        if self.style_weight > 0:
            for k in pred_features.keys():
                style_loss += self.criterion(
                    self._gram_matrix(pred_features[k]),
                    self._gram_matrix(target_features[k])
                ) * self.layer_weights[k]
            style_loss *= self.style_weight

        return percep_loss + style_loss
