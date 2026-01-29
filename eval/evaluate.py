# -*- coding: utf-8 -*-
"""
评估脚本

提供完整的模型评估功能。
"""

import os
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List
from tqdm import tqdm
from PIL import Image
import torchvision.transforms.functional as TF

from .metrics import compute_psnr, compute_ssim, LPIPS


class Evaluator:
    """
    模型评估器

    Args:
        model: 待评估模型
        device: 计算设备
        use_lpips: 是否计算LPIPS
    """

    def __init__(self, model: torch.nn.Module, device: torch.device = None,
                 use_lpips: bool = True):
        self.model = model
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()

        self.use_lpips = use_lpips
        if use_lpips:
            self.lpips_fn = LPIPS(net='alex').to(self.device)
        else:
            self.lpips_fn = None

    @torch.no_grad()
    def evaluate_batch(self, low: torch.Tensor, high: torch.Tensor) -> Dict[str, float]:
        """
        评估一个批次

        Args:
            low: 低光图像
            high: 正常光图像

        Returns:
            指标字典
        """
        low = low.to(self.device)
        high = high.to(self.device)

        # 前向传播
        output = self.model(low)
        pred = output['rgb']

        # 确保值域正确
        pred = torch.clamp(pred, 0, 1)

        # 计算指标
        metrics = {
            'psnr': compute_psnr(pred, high),
            'ssim': compute_ssim(pred, high)
        }

        if self.use_lpips and self.lpips_fn:
            metrics['lpips'] = self.lpips_fn(pred, high)

        return metrics

    @torch.no_grad()
    def evaluate_dataset(self, dataloader, save_dir: Optional[str] = None,
                         verbose: bool = True) -> Dict[str, float]:
        """
        评估整个数据集

        Args:
            dataloader: 数据加载器
            save_dir: 结果保存目录
            verbose: 是否显示进度

        Returns:
            平均指标字典
        """
        all_metrics = {'psnr': [], 'ssim': [], 'lpips': []}

        if save_dir:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)

        iterator = tqdm(dataloader, desc='评估中') if verbose else dataloader

        for batch in iterator:
            low = batch['low'].to(self.device)
            high = batch['high'].to(self.device)
            names = batch.get('name', ['unknown'])

            # 前向传播
            output = self.model(low)
            pred = output['rgb']
            pred = torch.clamp(pred, 0, 1)

            # 计算每个样本的指标
            for i in range(pred.shape[0]):
                metrics = {
                    'psnr': compute_psnr(pred[i:i+1], high[i:i+1]),
                    'ssim': compute_ssim(pred[i:i+1], high[i:i+1])
                }
                if self.use_lpips and self.lpips_fn:
                    metrics['lpips'] = self.lpips_fn(pred[i:i+1], high[i:i+1])

                for k, v in metrics.items():
                    all_metrics[k].append(v)

                # 保存结果
                if save_dir:
                    name = names[i] if i < len(names) else f'{i}.png'
                    self._save_image(pred[i], save_path / name)

        # 计算平均值
        avg_metrics = {}
        for k, v in all_metrics.items():
            if v:
                avg_metrics[k] = np.mean(v)
                if verbose:
                    print(f'{k.upper()}: {avg_metrics[k]:.4f}')

        return avg_metrics

    def _save_image(self, tensor: torch.Tensor, path: Path):
        """保存张量为图像"""
        img = tensor.cpu().clamp(0, 1)
        img = TF.to_pil_image(img)
        img.save(path)


def evaluate_single_image(model: torch.nn.Module, image_path: str,
                          output_path: Optional[str] = None,
                          device: torch.device = None) -> torch.Tensor:
    """
    评估单张图像

    Args:
        model: 模型
        image_path: 输入图像路径
        output_path: 输出图像路径
        device: 计算设备

    Returns:
        增强后的图像张量
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)
    model.eval()

    # 读取图像
    img = Image.open(image_path).convert('RGB')
    img_tensor = TF.to_tensor(img).unsqueeze(0).to(device)

    # 前向传播
    with torch.no_grad():
        output = model(img_tensor)
        pred = output['rgb']
        pred = torch.clamp(pred, 0, 1)

    # 保存结果
    if output_path:
        result_img = TF.to_pil_image(pred[0].cpu())
        result_img.save(output_path)

    return pred
