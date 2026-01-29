# -*- coding: utf-8 -*-
"""
训练器模块

实现PCG-HVI-SGNet的训练逻辑。
"""

import os
import time
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from typing import Dict, Optional, Callable
from pathlib import Path

from utils.logger import AverageMeter, MetricTracker, get_logger
from utils.checkpoint import save_checkpoint, load_checkpoint
from eval.metrics import compute_psnr, compute_ssim
from models.components.hvi_transform import RGB_HVI


class Trainer:
    """
    PCG-HVI-SGNet训练器

    支持:
    - 混合精度训练
    - 梯度裁剪
    - 学习率调度
    - 分阶段训练
    - 检查点保存/恢复

    Args:
        model: 模型实例
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        criterion: 损失函数
        optimizer: 优化器
        scheduler: 学习率调度器
        config: 训练配置
        device: 计算设备
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        config: Dict = None,
        device: torch.device = None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config or {}
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 移动到设备
        self.model.to(self.device)
        self.criterion.to(self.device)

        # HVI变换 (用于计算HVI域损失)
        self.hvi_transform = RGB_HVI().to(self.device)

        # 混合精度训练
        self.use_amp = self.config.get('use_amp', True)
        self.scaler = GradScaler() if self.use_amp else None

        # 梯度裁剪
        self.grad_clip = self.config.get('grad_clip', 0.01)

        # 训练状态
        self.current_epoch = 0
        self.best_psnr = 0
        self.best_ssim = 0

        # 日志
        self.logger = get_logger()

        # 保存路径
        self.save_dir = Path(self.config.get('save_dir', 'experiments'))
        self.save_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _normalize_structure(structure: torch.Tensor) -> torch.Tensor:
        """
        将结构图归一化到[0,1]并停止梯度，用于边缘加权
        """
        s_min = structure.amin(dim=(2, 3), keepdim=True)
        s_max = structure.amax(dim=(2, 3), keepdim=True)
        weight = (structure - s_min) / (s_max - s_min + 1e-8)
        return weight.detach()

    def train_epoch(self) -> Dict[str, float]:
        """
        训练一个epoch

        Returns:
            训练指标字典
        """
        self.model.train()

        loss_meter = AverageMeter('Loss')
        psnr_meter = AverageMeter('PSNR')
        batch_time = AverageMeter('Time')

        num_batches = len(self.train_loader)
        start_time = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            batch_start = time.time()

            low = batch['low'].to(self.device)
            high = batch['high'].to(self.device)

            # 计算目标HVI
            with torch.no_grad():
                target_hvi = self.hvi_transform.HVIT(high)

            self.optimizer.zero_grad()

            # 前向传播 (混合精度)
            if self.use_amp:
                with autocast():
                    output = self.model(low, return_intermediate=True)
                    pred_rgb = output['rgb']

                    # 计算预测HVI
                    pred_hvi = output.get('hvi', self.hvi_transform.HVIT(pred_rgb))

                    # 结构引导的边缘权重
                    edge_weight = None
                    if 'structure' in output:
                        edge_weight = self._normalize_structure(output['structure'])

                    # 计算损失
                    loss = self.criterion(
                        pred_rgb, high,
                        pred_hvi=pred_hvi, target_hvi=target_hvi,
                        edge_weight=edge_weight
                    )

                # 反向传播
                self.scaler.scale(loss).backward()

                # 梯度裁剪
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                output = self.model(low, return_intermediate=True)
                pred_rgb = output['rgb']
                pred_hvi = output.get('hvi', self.hvi_transform.HVIT(pred_rgb))

                edge_weight = None
                if 'structure' in output:
                    edge_weight = self._normalize_structure(output['structure'])

                loss = self.criterion(
                    pred_rgb, high,
                    pred_hvi=pred_hvi, target_hvi=target_hvi,
                    edge_weight=edge_weight
                )

                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            # 计算PSNR
            with torch.no_grad():
                pred_rgb = torch.clamp(pred_rgb, 0, 1)
                psnr = compute_psnr(pred_rgb, high)

            # 更新统计
            batch_size = low.size(0)
            loss_meter.update(loss.item(), batch_size)
            psnr_meter.update(psnr, batch_size)
            batch_time.update(time.time() - batch_start)

            # 打印进度
            if (batch_idx + 1) % self.config.get('log_interval', 50) == 0:
                lr = self.optimizer.param_groups[0]['lr']
                self.logger.info(
                    f'Epoch [{self.current_epoch}][{batch_idx + 1}/{num_batches}] '
                    f'Loss: {loss_meter.avg:.4f} PSNR: {psnr_meter.avg:.2f} '
                    f'LR: {lr:.6f} Time: {batch_time.avg:.3f}s'
                )

        # 学习率更新
        if self.scheduler is not None:
            self.scheduler.step()

        return {
            'loss': loss_meter.avg,
            'psnr': psnr_meter.avg,
            'time': time.time() - start_time
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        验证模型

        Returns:
            验证指标字典
        """
        self.model.eval()

        psnr_list = []
        ssim_list = []

        for batch in self.val_loader:
            low = batch['low'].to(self.device)
            high = batch['high'].to(self.device)

            # 前向传播
            output = self.model(low)
            pred = output['rgb']
            pred = torch.clamp(pred, 0, 1)

            # 计算指标
            for i in range(pred.size(0)):
                psnr = compute_psnr(pred[i:i+1], high[i:i+1])
                ssim = compute_ssim(pred[i:i+1], high[i:i+1])
                psnr_list.append(psnr)
                ssim_list.append(ssim)

        avg_psnr = sum(psnr_list) / len(psnr_list)
        avg_ssim = sum(ssim_list) / len(ssim_list)

        return {
            'psnr': avg_psnr,
            'ssim': avg_ssim
        }

    def train(self, num_epochs: int, start_epoch: int = 0):
        """
        完整训练流程

        Args:
            num_epochs: 总训练epoch数
            start_epoch: 起始epoch
        """
        self.logger.info(f'开始训练，共 {num_epochs} 个epoch')

        for epoch in range(start_epoch, num_epochs):
            self.current_epoch = epoch + 1

            # 训练
            train_metrics = self.train_epoch()
            self.logger.info(
                f'Epoch {self.current_epoch} 训练完成 - '
                f'Loss: {train_metrics["loss"]:.4f} PSNR: {train_metrics["psnr"]:.2f} '
                f'Time: {train_metrics["time"]:.1f}s'
            )

            # 验证
            if (epoch + 1) % self.config.get('val_interval', 1) == 0:
                val_metrics = self.validate()
                self.logger.info(
                    f'Epoch {self.current_epoch} 验证结果 - '
                    f'PSNR: {val_metrics["psnr"]:.2f} SSIM: {val_metrics["ssim"]:.4f}'
                )

                # 检查是否为最佳
                is_best = val_metrics['psnr'] > self.best_psnr
                if is_best:
                    self.best_psnr = val_metrics['psnr']
                    self.best_ssim = val_metrics['ssim']
                    self.logger.info(f'新的最佳模型! PSNR: {self.best_psnr:.2f}')

                # 保存检查点
                if (epoch + 1) % self.config.get('save_interval', 10) == 0 or is_best:
                    self.save(epoch + 1, is_best)

        self.logger.info(f'训练完成! 最佳 PSNR: {self.best_psnr:.2f} SSIM: {self.best_ssim:.4f}')

    def save(self, epoch: int, is_best: bool = False):
        """
        保存检查点

        Args:
            epoch: 当前epoch
            is_best: 是否为最佳模型
        """
        state = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_psnr': self.best_psnr,
            'best_ssim': self.best_ssim,
            'config': self.config
        }

        if self.scheduler is not None:
            state['scheduler_state_dict'] = self.scheduler.state_dict()

        save_path = self.save_dir / 'weights' / f'epoch_{epoch}.pth'
        save_checkpoint(state, str(save_path), is_best)
        self.logger.info(f'检查点已保存: {save_path}')

    def load(self, checkpoint_path: str):
        """
        加载检查点

        Args:
            checkpoint_path: 检查点路径
        """
        info = load_checkpoint(
            checkpoint_path, self.model,
            self.optimizer, self.scheduler
        )
        self.current_epoch = info['epoch']
        self.best_psnr = info.get('best_metric', 0)
        self.logger.info(f'从 {checkpoint_path} 恢复训练，epoch {self.current_epoch}')

    def set_training_phase(self, phase: int):
        """
        设置训练阶段

        Args:
            phase: 训练阶段 (1, 2, 3)
        """
        self.model.set_training_phase(phase)
        self.logger.info(f'设置训练阶段为 Phase {phase}')
