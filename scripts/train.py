#!/usr/bin/env python3
"""
猫种类分类模型训练脚本

功能说明：
1. 加载预训练的MobileNetV2模型
2. 修改最后一层适配猫种类分类
3. 实现训练循环和验证
4. 保存最佳模型

理论说明：
- MobileNetV2: 轻量级卷积神经网络，专为移动和嵌入式设备设计
- 迁移学习: 使用预训练权重，加速收敛并提高准确率
- 数据增强: 增加数据多样性，提高模型泛化能力

作者：AI助手
日期：2026-05-13
"""

import os
import sys
import time
import copy
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class CatClassifierTrainer:
    """猫种类分类器训练器"""

    def __init__(self, args):
        """
        初始化训练器

        Args:
            args: 命令行参数
        """
        self.args = args
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.use_gpu = torch.cuda.is_available()

        # 创建输出目录
        self.checkpoint_dir = PROJECT_ROOT / 'checkpoints'
        self.checkpoint_dir.mkdir(exist_ok=True)

        print(f"使用设备: {self.device}")
        if self.use_gpu:
            print(f"GPU型号: {torch.cuda.get_device_name(0)}")

    def load_data(self) -> Tuple[DataLoader, DataLoader, int]:
        """
        加载训练和验证数据

        数据增强说明：
        - 训练集：随机水平翻转、随机旋转、颜色抖动（增加数据多样性）
        - 验证集：只做Resize和CenterCrop（保持数据原貌）

        Returns:
            (训练数据加载器, 验证数据加载器, 类别数量)
        """
        data_dir = PROJECT_ROOT / self.args.data_dir / 'processed'

        # ImageNet标准化参数（因为使用预训练模型）
        # mean和std是从ImageNet数据集计算得到的
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # RGB各通道均值
            std=[0.229, 0.224, 0.225]     # RGB各通道标准差
        )

        # 训练数据变换（包含数据增强）
        train_transform = transforms.Compose([
            transforms.Resize(256),              # 先缩放到256
            transforms.RandomResizedCrop(224),   # 随机裁剪到224x224
            transforms.RandomHorizontalFlip(),   # 随机水平翻转（50%概率）
            transforms.RandomRotation(15),       # 随机旋转±15度
            transforms.ColorJitter(              # 颜色抖动
                brightness=0.2,                  # 亮度变化±20%
                contrast=0.2,                    # 对比度变化±20%
                saturation=0.2                   # 饱和度变化±20%
            ),
            transforms.ToTensor(),                # 转换为Tensor（值域[0,1]）
            normalize                            # 标准化（值域变为近似标准正态分布）
        ])

        # 验证数据变换（不进行数据增强）
        val_transform = transforms.Compose([
            transforms.Resize(256),              # 缩放到256
            transforms.CenterCrop(224),          # 中心裁剪到224x224
            transforms.ToTensor(),
            normalize
        ])

        # 加载数据集
        print("加载数据集...")
        train_dataset = datasets.ImageFolder(
            data_dir / 'train',
            transform=train_transform
        )
        val_dataset = datasets.ImageFolder(
            data_dir / 'val',
            transform=val_transform
        )

        # 获取类别信息
        self.class_names = train_dataset.classes
        num_classes = len(train_dataset.classes)

        print(f"类别数量: {num_classes}")
        print(f"训练样本数: {len(train_dataset)}")
        print(f"验证样本数: {len(val_dataset)}")
        print(f"类别列表: {self.class_names}")

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,           # 训练时打乱数据
            num_workers=4,          # 使用4个子进程加载数据
            pin_memory=True if self.use_gpu else False  # GPU训练时锁定内存
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,          # 验证时不打乱
            num_workers=4,
            pin_memory=True if self.use_gpu else False
        )

        return train_loader, val_loader, num_classes

    def create_model(self, num_classes: int) -> nn.Module:
        """
        创建模型（迁移学习）

        迁移学习原理：
        1. 加载在ImageNet上预训练的MobileNetV2
        2. 冻结特征提取层（前面所有层）
        3. 替换最后的分类层，适配我们的猫种类数

        Args:
            num_classes: 分类类别数

        Returns:
            模型
        """
        print("\n创建模型（迁移学习）...")

        # 加载预训练的MobileNetV2
        # pretrained=True 表示加载ImageNet预训练权重
        model = models.mobilenet_v2(pretrained=True)

        # MobileNetV2结构：
        # - Features: 特征提取层（卷积层）
        # - Classifier: 分类层（全连接层）

        # 冻结特征提取层（不更新参数）
        for param in model.features.parameters():
            param.requires_grad = False  # 设置为不需要梯度

        print("✓ 已冻结特征提取层参数")

        # 获取最后一层的输入特征数
        num_features = model.classifier[1].in_features

        # 替换最后的分类层
        # 原始: Linear(in_features=1280, out_features=1000)  # ImageNet有1000类
        # 新的: Linear(in_features=1280, out_features=num_classes)
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),           # Dropout防止过拟合（20%概率丢弃）
            nn.Linear(num_features, num_classes)
        )

        print(f"✓ 已修改分类层: {num_features} -> {num_classes}")

        # 将模型移动到GPU/CPU
        model = model.to(self.device)

        return model

    def create_optimizer_and_scheduler(self, model: nn.Module):
        """
        创建优化器和学习率调度器

        优化器说明：
        - Adam: 自适应矩估计优化器，结合了 momentum 和 RMSprop 的优点
        - 学习率：控制参数更新步长的超参数

        学习率调度器：
        - StepLR: 每隔几个epoch将学习率乘以gamma
        - 例如：每7个epoch，学习率×0.1（降低到原来的1/10）

        Args:
            model: 模型

        Returns:
            (优化器, 学习率调度器)
        """
        # 只优化分类层参数（特征层被冻结了）
        optimizer = optim.Adam(
            model.classifier.parameters(),
            lr=self.args.lr
        )

        # 学习率调度器：每7个epoch，学习率×0.1
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=7,      # 每7个epoch调整一次
            gamma=0.1         # 学习率乘以0.1
        )

        return optimizer, scheduler

    def train_epoch(self, model: nn.Module, train_loader: DataLoader,
                   optimizer: optim.Optimizer, criterion: nn.Module,
                   epoch: int) -> float:
        """
        训练一个epoch

        Epoch: 所有数据都训练一遍称为一个epoch

        训练步骤：
        1. 前向传播：输入数据通过网络得到预测
        2. 计算损失：预测与真实标签的差距
        3. 反向传播：计算梯度
        4. 参数更新：根据梯度更新参数

        Args:
            model: 模型
            train_loader: 训练数据加载器
            optimizer: 优化器
            criterion: 损失函数
            epoch: 当前epoch数

        Returns:
            平均损失
        """
        model.train()  # 设置为训练模式（启用Dropout、BatchNorm等）

        running_loss = 0.0
        correct = 0
        total = 0

        # 进度条
        try:
            from tqdm import tqdm
            batch_iter = tqdm(enumerate(train_loader), total=len(train_loader),
                             desc=f'Epoch {epoch+1}/{self.args.epochs}')
        except ImportError:
            batch_iter = enumerate(train_loader)

        for batch_idx, (inputs, labels) in batch_iter:
            # 将数据移动到GPU/CPU
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)

            # ===== 梯度清零 =====
            # PyTorch会累积梯度，所以每次更新前需要清零
            optimizer.zero_grad()

            # ===== 前向传播 =====
            # outputs shape: [batch_size, num_classes]
            # 例如: [32, 10] 表示32个样本，每个10个类别的预测分数
            outputs = model(inputs)

            # ===== 计算损失 =====
            # CrossEntropyLoss: 交叉熵损失，用于多分类问题
            # 它会内部应用softmax，然后计算交叉熵
            loss = criterion(outputs, labels)

            # ===== 反向传播 =====
            # 计算梯度（计算图反向传播）
            loss.backward()

            # ===== 参数更新 =====
            # 根据梯度更新参数
            optimizer.step()

            # 统计
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)  # 获取预测类别（最大分数的索引）
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        # 计算平均损失和准确率
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def validate(self, model: nn.Module, val_loader: DataLoader,
                criterion: nn.Module) -> Tuple[float, float]:
        """
        验证模型

        验证与训练的区别：
        - 不计算梯度（节省内存和计算）
        - 不更新参数
        - 使用验证集评估模型性能

        Args:
            model: 模型
            val_loader: 验证数据加载器
            criterion: 损失函数

        Returns:
            (平均损失, 准确率)
        """
        model.eval()  # 设置为评估模式（禁用Dropout、BatchNorm使用运行统计）

        running_loss = 0.0
        correct = 0
        total = 0

        # 不计算梯度上下文
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                # 前向传播
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                # 统计
                running_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        # 计算平均损失和准确率
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def save_checkpoint(self, model: nn.Module, optimizer: optim.Optimizer,
                       epoch: int, best_acc: float, is_best: bool = False):
        """
        保存检查点

        检查点包含：
        - 模型参数
        - 优化器状态
        - 当前epoch
        - 最佳准确率

        Args:
            model: 模型
            optimizer: 优化器
            epoch: 当前epoch
            best_acc: 最佳准确率
            is_best: 是否是最佳模型
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc': best_acc,
            'class_names': self.class_names
        }

        # 保存最新检查点
        latest_path = self.checkpoint_dir / 'latest_model.pth'
        torch.save(checkpoint, latest_path)

        # 保存最佳模型
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"  ✓ 保存最佳模型: {best_path}")

    def train(self):
        """
        完整训练流程

        训练循环：
        for epoch in range(epochs):
            train()     # 训练一个epoch
            validate()  # 验证
            save()      # 保存模型
        """
        print("\n" + "=" * 60)
        print("开始训练猫种类分类模型")
        print("=" * 60)

        # 1. 加载数据
        train_loader, val_loader, num_classes = self.load_data()

        # 2. 创建模型
        model = self.create_model(num_classes)

        # 3. 定义损失函数
        # CrossEntropyLoss 用于多分类问题
        # 它内部会应用 softmax，然后计算交叉熵
        criterion = nn.CrossEntropyLoss()

        # 4. 创建优化器和学习率调度器
        optimizer, scheduler = self.create_optimizer_and_scheduler(model)

        # 5. 训练循环
        best_acc = 0.0
        train_history = {'loss': [], 'acc': []}
        val_history = {'loss': [], 'acc': []}

        print(f"\n开始训练...")
        print(f"Epochs: {self.args.epochs}")
        print(f"Batch Size: {self.args.batch_size}")
        print(f"Learning Rate: {self.args.lr}")
        print("-" * 60)

        start_time = time.time()

        for epoch in range(self.args.epochs):
            # 训练
            train_loss, train_acc = self.train_epoch(
                model, train_loader, optimizer, criterion, epoch
            )

            # 验证
            val_loss, val_acc = self.validate(model, val_loader, criterion)

            # 更新学习率
            scheduler.step()

            # 记录历史
            train_history['loss'].append(train_loss)
            train_history['acc'].append(train_acc)
            val_history['loss'].append(val_loss)
            val_history['acc'].append(val_acc)

            # 打印结果
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch+1}/{self.args.epochs}] "
                  f"Train Loss: {train_loss:.4f} Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.2f}% | "
                  f"LR: {current_lr:.6f}")

            # 保存检查点
            is_best = val_acc > best_acc
            if is_best:
                best_acc = val_acc
                print(f"  ★ 新的最佳准确率: {best_acc:.2f}%")

            self.save_checkpoint(model, optimizer, epoch, best_acc, is_best)

        # 训练完成
        total_time = time.time() - start_time
        print("\n" + "=" * 60)
        print("训练完成！")
        print(f"总耗时: {total_time/60:.2f} 分钟")
        print(f"最佳验证准确率: {best_acc:.2f}%")
        print(f"模型保存在: {self.checkpoint_dir}")
        print("=" * 60)


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='训练猫种类分类模型')
    parser.add_argument('--data-dir', type=str, default='./data',
                       help='数据目录（默认：./data）')
    parser.add_argument('--epochs', type=int, default=30,
                       help='训练轮数（默认：30）')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='批次大小（默认：32）')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='学习率（默认：0.001）')
    parser.add_argument('--num-classes', type=int, default=10,
                       help='猫种类数量（默认：10）')

    args = parser.parse_args()

    # 设置随机种子（保证可复现）
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    # 创建训练器并开始训练
    trainer = CatClassifierTrainer(args)
    trainer.train()


if __name__ == '__main__':
    main()
