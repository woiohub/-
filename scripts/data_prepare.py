#!/usr/bin/env python3
"""
数据准备脚本 - 猫种类分类数据集

功能说明：
1. 下载Kaggle Cats or公开数据集
2. 解压并整理数据
3. 划分训练集和验证集
4. 创建数据增强配置

作者：AI助手
日期：2026-05-13
"""

import os
import sys
import shutil
import random
import zipfile
from pathlib import Path
from urllib.request import urlretrieve
from typing import Tuple, List

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class CatDatasetPreparer:
    """猫种类分类数据集准备器"""

    # 猫种类列表（10种常见猫）
    CAT_CLASSES = [
        'Abyssinian',      # 阿比西尼亚猫
        'Bengal',          # 孟加拉猫
        'Birman',          # 缅甸猫
        'Bombay',          # 孟买猫
        'British_Shorthair', # 英国短毛猫
        'Maine_Coon',      # 缅因猫
        'Persian',         # 波斯猫
        'Ragdoll',         # 布偶猫
        'Siamese',         # 暹罗猫
        'Sphynx'           # 斯芬克斯猫（无毛猫）
    ]

    # 数据集URL（使用Oxford-IIIT Pet Dataset的子集）
    DATASET_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"

    def __init__(self, data_dir: str = None):
        """
        初始化数据准备器

        Args:
            data_dir: 数据根目录
        """
        if data_dir is None:
            data_dir = PROJECT_ROOT / 'data'
        else:
            data_dir = Path(data_dir)

        self.raw_dir = data_dir / 'raw'
        self.processed_dir = data_dir / 'processed'
        self.train_dir = self.processed_dir / 'train'
        self.val_dir = self.processed_dir / 'val'

        # 创建所需目录
        self._create_directories()

    def _create_directories(self):
        """创建所需的目录结构"""
        for dir_path in [self.raw_dir, self.processed_dir, self.train_dir, self.val_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # 为每个类别创建子目录
        for cat_class in self.CAT_CLASSES:
            (self.train_dir / cat_class).mkdir(exist_ok=True)
            (self.val_dir / cat_class).mkdir(exist_ok=True)

        print(f"✓ 目录结构已创建")

    def download_dataset(self) -> bool:
        """
        下载原始数据集

        Returns:
            下载是否成功
        """
        print(f"正在下载数据集...")
        print(f"URL: {self.DATASET_URL}")
        print(f"保存到: {self.raw_dir}")

        try:
            # 下载文件
            tar_path = self.raw_dir / 'images.tar.gz'
            if tar_path.exists():
                print(f"✓ 文件已存在，跳过下载")
                return True

            # 使用 tqdm 显示下载进度
            try:
                from tqdm import tqdm

                class DownloadProgressBar(tqdm):
                    """下载进度条"""

                    def update_to(self, b=1, bsize=1, tsize=None):
                        if tsize is not None:
                            self.total = tsize
                        self.update(b * bsize - self.n)

                with DownloadProgressBar(unit='B', unit_scale=True,
                                        miniters=1, desc='下载进度') as t:
                    urlretrieve(self.DATASET_URL, tar_path,
                               reporthook=t.update_to)
            except ImportError:
                # 如果没有 tqdm，直接下载
                urlretrieve(self.DATASET_URL, tar_path)

            print(f"✓ 下载完成: {tar_path}")
            return True

        except Exception as e:
            print(f"✗ 下载失败: {e}")
            print(f"\n提示：您可以手动下载数据集")
            print(f"1. 访问: {self.DATASET_URL}")
            print(f"2. 解压到: {self.raw_dir}")
            return False

    def extract_dataset(self) -> bool:
        """
        解压数据集

        Returns:
            解压是否成功
        """
        print(f"\n正在解压数据集...")

        tar_path = self.raw_dir / 'images.tar.gz'

        if not tar_path.exists():
            print(f"✗ 找不到压缩文件: {tar_path}")
            return False

        try:
            import tarfile
            with tarfile.open(tar_path, 'r:gz') as tar:
                tar.extractall(self.raw_dir)

            print(f"✓ 解压完成")
            return True

        except Exception as e:
            print(f"✗ 解压失败: {e}")
            return False

    def organize_dataset(self, val_split: float = 0.2) -> bool:
        """
        整理数据集到训练/验证目录

        Args:
            val_split: 验证集比例（默认0.2，即20%）

        Returns:
            整理是否成功
        """
        print(f"\n正在整理数据集...")
        print(f"验证集比例: {val_split*100}%")

        # 查找原始图片
        images_dir = self.raw_dir / 'images'
        if not images_dir.exists():
            # 尝试其他可能的位置
            images_dir = self.raw_dir

        # 收集所有猫的图片
        cat_images = self._collect_cat_images(images_dir)

        if not cat_images:
            print(f"✗ 未找到任何猫的图片")
            print(f"请检查: {images_dir}")
            return False

        print(f"找到 {len(cat_images)} 张猫的图片")

        # 按类别组织图片
        organized = self._organize_by_class(cat_images, val_split)

        print(f"✓ 数据集整理完成:")
        print(f"  - 训练集: {organized['train_count']} 张")
        print(f"  - 验证集: {organized['val_count']} 张")
        print(f"  - 类别数: {len([c for c in organized['classes'] if organized['classes'][c] > 0])}")

        return True

    def _collect_cat_images(self, images_dir: Path) -> List[Tuple[str, Path]]:
        """
        收集所有猫的图片

        Args:
            images_dir: 图片目录

        Returns:
            (类别名, 图片路径)列表
        """
        cat_images = []

        # 遍历所有图片文件
        for img_path in images_dir.rglob('*.jpg'):
            filename = img_path.stem  # 获取文件名（不含扩展名）

            # Oxford Pet Dataset文件名格式：ClassName_XX.jpg
            # 需要提取类别名
            parts = filename.split('_')
            if len(parts) < 2:
                continue

            # 类别名首字母大写
            class_name = '_'.join(parts[:-1]).title()

            # 检查是否在我们的类别列表中
            if class_name.replace('_', ' ') in [c.replace('_', ' ') for c in self.CAT_CLASSES]:
                # 标准化类别名
                class_name = class_name.replace(' ', '_')
                cat_images.append((class_name, img_path))

        return cat_images

    def _organize_by_class(self, cat_images: List[Tuple[str, Path]],
                          val_split: float) -> dict:
        """
        按类别组织图片到训练/验证集

        Args:
            cat_images: (类别名, 图片路径)列表
            val_split: 验证集比例

        Returns:
            统计信息字典
        """
        stats = {
            'train_count': 0,
            'val_count': 0,
            'classes': {c: 0 for c in self.CAT_CLASSES}
        }

        # 按类别分组
        class_images = {}
        for class_name, img_path in cat_images:
            if class_name not in class_images:
                class_images[class_name] = []
            class_images[class_name].append(img_path)

        # 为每个类别划分训练/验证集
        for class_name, images in class_images.items():
            # 随机打乱
            random.shuffle(images)

            # 计算划分点
            split_idx = int(len(images) * (1 - val_split))
            train_images = images[:split_idx]
            val_images = images[split_idx:]

            # 复制文件（训练集）
            for img_path in train_images:
                dest = self.train_dir / class_name / img_path.name
                shutil.copy2(img_path, dest)
                stats['train_count'] += 1
                stats['classes'][class_name] = stats['classes'].get(class_name, 0) + 1

            # 复制文件（验证集）
            for img_path in val_images:
                dest = self.val_dir / class_name / img_path.name
                shutil.copy2(img_path, dest)
                stats['val_count'] += 1

        return stats

    def create_data_info(self):
        """创建数据集信息文件"""
        info = {
            'classes': self.CAT_CLASSES,
            'num_classes': len(self.CAT_CLASSES),
            'train_dir': str(self.train_dir),
            'val_dir': str(self.val_dir),
        }

        import json
        info_path = self.processed_dir / 'dataset_info.json'
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2, ensure_ascii=False)

        print(f"✓ 数据集信息已保存: {info_path}")

    def run(self, val_split: float = 0.2) -> bool:
        """
        执行完整的数据准备流程

        Args:
            val_split: 验证集比例

        Returns:
            是否成功完成
        """
        print("=" * 60)
        print("猫种类分类数据集准备")
        print("=" * 60)

        # 1. 下载
        if not self.download_dataset():
            print("\n提示：如果自动下载失败，请手动下载数据集")
            return False

        # 2. 解压
        if not self.extract_dataset():
            return False

        # 3. 整理
        if not self.organize_dataset(val_split):
            return False

        # 4. 创建信息文件
        self.create_data_info()

        print("\n" + "=" * 60)
        print("✓ 数据准备完成！")
        print("=" * 60)
        print(f"\n数据目录结构:")
        print(f"  训练集: {self.train_dir}")
        print(f"  验证集: {self.val_dir}")

        return True


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='准备猫种类分类数据集')
    parser.add_argument('--data-dir', type=str, default=None,
                       help='数据根目录（默认：./data）')
    parser.add_argument('--val-split', type=float, default=0.2,
                       help='验证集比例（默认：0.2，即20%%）')

    args = parser.parse_args()

    # 设置随机种子
    random.seed(42)

    # 创建准备器并运行
    preparer = CatDatasetPreparer(args.data_dir)
    success = preparer.run(val_split=args.val_split)

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
