#!/usr/bin/env python3
"""
ONNX模型导出脚本

功能说明：
1. 加载训练好的PyTorch模型
2. 导出为ONNX格式
3. 验证ONNX模型正确性

ONNX (Open Neural Network Exchange):
- 开放的神经网络交换格式
- 允许模型在不同框架之间转换
- 支持多种推理引擎（ONNX Runtime, TensorRT, OpenVINO等）
- 适合边缘部署

作者：AI助手
日期：2026-05-13
"""

import os
import sys
from pathlib import Path

import torch
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np
from torchvision import transforms, models

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class ONNXExporter:
    """ONNX模型导出器"""

    def __init__(self, checkpoint_path: str, output_path: str = None):
        """
        初始化导出器

        Args:
            checkpoint_path: PyTorch模型检查点路径
            output_path: ONNX模型输出路径
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device("cpu")  # 导出时使用CPU

        # 设置输出路径
        if output_path is None:
            output_dir = PROJECT_ROOT / 'cpp_inference' / 'models'
            output_dir.mkdir(parents=True, exist_ok=True)
            self.output_path = output_dir / 'cat_classifier.onnx'
        else:
            self.output_path = Path(output_path)

        # 模型参数
        self.input_size = 224  # MobileNetV2输入尺寸
        self.num_classes = 10  # 默认类别数

        print(f"检查点路径: {self.checkpoint_path}")
        print(f"输出路径: {self.output_path}")

    def load_model(self) -> torch.nn.Module:
        """
        加载PyTorch模型

        Returns:
            加载好的模型
        """
        print("\n加载PyTorch模型...")

        # 创建MobileNetV2模型
        model = models.mobilenet_v2(pretrained=False)

        # 修改分类层
        num_features = model.classifier[1].in_features
        model.classifier = torch.nn.Sequential(
            torch.nn.Dropout(p=0.2),
            torch.nn.Linear(num_features, self.num_classes)
        )

        # 加载检查点
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"找不到检查点文件: {self.checkpoint_path}")

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        # 加载模型权重
        model.load_state_dict(checkpoint['model_state_dict'])

        # 保存类别名称
        self.class_names = checkpoint.get('class_names', [f'Class_{i}' for i in range(self.num_classes)])

        # 设置为评估模式
        model.eval()

        print(f"✓ 模型加载成功")
        print(f"  类别数: {self.num_classes}")
        print(f"  类别: {self.class_names}")
        print(f"  训练Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  最佳准确率: {checkpoint.get('best_acc', 'N/A')}")

        return model

    def export_to_onnx(self, model: torch.nn.Module):
        """
        导出模型为ONNX格式

        ONNX导出参数说明：
        - dynamic_axes: 指定动态维度（允许batch size变化）
        - opset_version: ONNX算子集版本（越高支持的操作越多）
        - input_names/output_names: 输入输出节点名称（C++推理时需要）

        Args:
            model: PyTorch模型
        """
        print("\n导出ONNX模型...")

        # 创建示例输入
        # shape: [1, 3, 224, 224] = [batch_size, channels, height, width]
        dummy_input = torch.randn(1, 3, self.input_size, self.input_size)

        # 导出选项
        export_options = {
            'export_params': True,           # 导出参数权重
            'opset_version': 14,             # ONNX算子集版本
            'do_constant_folding': True,     # 常量折叠优化（计算常量表达式）
            'input_names': ['input'],        # 输入节点名称
            'output_names': ['output'],      # 输出节点名称
            'dynamic_axes': {                # 动态维度设置
                'input': {0: 'batch_size'},   # batch_size可变
                'output': {0: 'batch_size'}
            }
        }

        # 导出ONNX
        torch.onnx.export(
            model,                          # 模型
            dummy_input,                    # 示例输入
            self.output_path,               # 输出路径
            **export_options
        )

        print(f"✓ ONNX模型已导出: {self.output_path}")

    def verify_onnx_model(self):
        """
        验证ONNX模型

        验证步骤：
        1. 检查ONNX模型结构
        2. 使用ONNX Runtime运行推理
        3. 与PyTorch模型输出对比
        """
        print("\n验证ONNX模型...")

        # 1. 检查ONNX模型结构
        print("检查ONNX模型结构...")
        onnx_model = onnx.load(str(self.output_path))
        onnx.checker.check_model(onnx_model)
        print("✓ ONNX模型结构有效")

        # 打印模型信息
        print(f"\n模型信息:")
        print(f"  IR版本: {onnx_model.ir_version}")
        print(f"  生产者: {onnx_model.producer_name}")
        print(f"  输入: {[i.name for i in onnx_model.graph.input]}")
        print(f"  输出: {[o.name for o in onnx_model.graph.output]}")

        # 2. 创建ONNX Runtime推理会话
        print("\n创建ONNX Runtime推理会话...")
        sess = ort.InferenceSession(str(self.output_path))

        # 获取输入输出信息
        input_name = sess.get_inputs()[0].name
        output_name = sess.get_outputs()[0].name

        input_shape = sess.get_inputs()[0].shape
        output_shape = sess.get_outputs()[0].shape

        print(f"  输入: {input_name}, shape={input_shape}")
        print(f"  输出: {output_name}, shape={output_shape}")

        # 3. 对比PyTorch和ONNX输出
        print("\n对比PyTorch和ONNX输出...")

        # 创建随机输入
        dummy_input = torch.randn(1, 3, self.input_size, self.input_size)

        # PyTorch推理
        model = self.load_model()
        with torch.no_grad():
            pytorch_output = model(dummy_input)

        # ONNX推理
        onnx_output = sess.run([output_name], {input_name: dummy_input.numpy()})[0]
        onnx_output = torch.from_numpy(onnx_output)

        # 比较输出
        max_diff = (pytorch_output - onnx_output).abs().max().item()

        print(f"  PyTorch输出shape: {pytorch_output.shape}")
        print(f"  ONNX输出shape: {onnx_output.shape}")
        print(f"  最大差异: {max_diff}")

        if max_diff < 1e-5:
            print("✓ ONNX模型验证成功（输出一致）")
        else:
            print(f"⚠ 警告: 输出差异较大 ({max_diff})")

    def create_label_file(self):
        """创建标签文件（供C++推理使用）"""
        import json

        label_info = {
            'classes': self.class_names,
            'num_classes': len(self.class_names)
        }

        label_path = self.output_path.parent / 'cat_labels.json'
        with open(label_path, 'w', encoding='utf-8') as f:
            json.dump(label_info, f, indent=2, ensure_ascii=False)

        print(f"\n✓ 标签文件已创建: {label_path}")

    def run(self):
        """执行完整的导出流程"""
        print("=" * 60)
        print("ONNX模型导出")
        print("=" * 60)

        # 1. 加载PyTorch模型
        model = self.load_model()

        # 2. 导出ONNX
        self.export_to_onnx(model)

        # 3. 验证ONNX模型
        self.verify_onnx_model()

        # 4. 创建标签文件
        self.create_label_file()

        print("\n" + "=" * 60)
        print("✓ 导出完成！")
        print("=" * 60)
        print(f"\nONNX模型: {self.output_path}")
        print(f"文件大小: {self.output_path.stat().st_size / 1024 / 1024:.2f} MB")
        print(f"\n您可以使用以下命令在C++中推理:")
        print(f"  ./cat_classifier {self.output_path.name} <image_path>")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='导出PyTorch模型为ONNX格式')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='PyTorch模型检查点路径')
    parser.add_argument('--output', type=str, default=None,
                       help='ONNX模型输出路径（默认：./cpp_inference/models/cat_classifier.onnx）')
    parser.add_argument('--num-classes', type=int, default=10,
                       help='类别数量（默认：10）')

    args = parser.parse_args()

    # 创建导出器并运行
    exporter = ONNXExporter(args.checkpoint, args.output)
    exporter.num_classes = args.num_classes
    exporter.run()


if __name__ == '__main__':
    main()
