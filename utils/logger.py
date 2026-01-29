# -*- coding: utf-8 -*-
"""
日志工具模块
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


def setup_logger(name: str = 'PCG-HVI-SGNet',
                 log_file: Optional[str] = None,
                 level: int = logging.INFO) -> logging.Logger:
    """
    设置日志记录器

    Args:
        name: 日志器名称
        log_file: 日志文件路径，如果为None则只输出到控制台
        level: 日志级别

    Returns:
        配置好的日志器
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 避免重复添加handler
    if logger.handlers:
        return logger

    # 日志格式
    formatter = logging.Formatter(
        fmt='[%(asctime)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 控制台Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件Handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = 'PCG-HVI-SGNet') -> logging.Logger:
    """
    获取已存在的日志器

    Args:
        name: 日志器名称

    Returns:
        日志器实例
    """
    return logging.getLogger(name)


class AverageMeter:
    """
    计算并存储平均值和当前值

    用于跟踪训练过程中的指标。
    """

    def __init__(self, name: str = '', fmt: str = ':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        """重置所有统计值"""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1):
        """
        更新统计值

        Args:
            val: 当前值
            n: 样本数量
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self) -> str:
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class MetricTracker:
    """
    指标跟踪器

    跟踪多个指标的历史记录。
    """

    def __init__(self, metrics: list):
        """
        Args:
            metrics: 要跟踪的指标名称列表
        """
        self.metrics = {m: AverageMeter(m) for m in metrics}
        self.history = {m: [] for m in metrics}

    def reset(self):
        """重置所有指标"""
        for m in self.metrics.values():
            m.reset()

    def update(self, values: dict, n: int = 1):
        """
        更新多个指标

        Args:
            values: 指标值字典
            n: 样本数量
        """
        for name, val in values.items():
            if name in self.metrics:
                self.metrics[name].update(val, n)

    def log_epoch(self):
        """记录当前epoch的平均值到历史"""
        for name, meter in self.metrics.items():
            self.history[name].append(meter.avg)

    def get_averages(self) -> dict:
        """获取所有指标的平均值"""
        return {name: meter.avg for name, meter in self.metrics.items()}

    def __str__(self) -> str:
        return ' | '.join([str(m) for m in self.metrics.values()])
