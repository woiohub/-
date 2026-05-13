# 端侧部署学习指南

本指南面向AI模型端侧部署的学习者，从零开始讲解环境配置、核心概念和实际操作。

## 目录

1. [什么是端侧部署](#1-什么是端侧部署)
2. [环境配置](#2-环境配置)
3. [核心概念讲解](#3-核心概念讲解)
4. [实战操作步骤](#4-实战操作步骤)
5. [常见问题与解决](#5-常见问题与解决)
6. [进阶学习资源](#6-进阶学习资源)

---

## 1. 什么是端侧部署

### 1.1 定义

**端侧部署**（Edge Deployment）是指将AI模型部署在离数据产生源较近的设备上，这些设备包括：

| 设备类型 | 示例 | 特点 |
|----------|------|------|
| 移动设备 | 手机、平板 | 电池供电，算力有限 |
| 嵌入式设备 | 树莓派、Jetson | 低功耗，特定用途 |
| IoT设备 | 摄像头、传感器 | 极低功耗，专用芯片 |
| 边缘服务器 | 工控机、边缘网关 | 接近数据源 |

### 1.2 端侧部署 vs 云端部署

```
云端部署（传统方式）
数据 → 上传 → 云服务器推理 → 返回结果
      ❌ 延迟高  ❌ 隐私风险  ❌ 需要网络

端侧部署（本方案）
数据 → 本地推理 → 直接结果
      ✅ 低延迟  ✅ 隐私保护  ✅ 离线工作
```

**对比表：**
| 维度 | 云端部署 | 端侧部署 |
|------|----------|----------|
| 响应延迟 | 100-500ms | 10-50ms |
| 网络依赖 | 必须 | 无需 |
| 隐私安全 | 数据上传 | 数据不离开设备 |
| 成本 | 按使用付费 | 一次性部署 |
| 可扩展性 | 弹性扩展 | 受设备限制 |
| 模型大小 | 无限制 | 需要优化 |

### 1.3 端侧部署的挑战

1. **算力有限**：移动设备CPU/GPU性能远低于服务器
2. **内存限制**：手机通常只有4-8GB内存
3. **功耗敏感**：推理耗电影响设备续航
4. **存储空间**：模型文件需要占用存储空间

**解决方案：**
- 选择轻量级模型（MobileNet、EfficientNet-Lite）
- 模型量化（FP16、INT8）
- 模型剪枝（移除冗余参数）
- 使用专用芯片（NPU、TPU）

---

## 2. 环境配置

### 2.1 Python环境（训练）

#### 安装Python 3.8+

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install python3.8 python3-pip python3-venv

# macOS (使用Homebrew)
brew install python@3.8

# Windows
# 从 python.org 下载安装程序
```

#### 创建虚拟环境

```bash
# 创建项目目录
cd pictest

# 创建虚拟环境
python3 -m venv venv

# 激活虚拟环境
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

#### 安装PyTorch（GPU支持可选）

```bash
# CPU版本（任何人都可以用）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# GPU版本（需要NVIDIA GPU + CUDA）
pip install torch torchvision
# 访问 https://pytorch.org 获取具体安装命令
```

### 2.2 C++环境（推理）

#### 安装编译工具

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install build-essential cmake git

# 验证安装
gcc --version  # 应该显示9.0+
cmake --version  # 应该显示3.16+
```

#### 安装OpenCV

```bash
# 方法1：使用apt（简单）
sudo apt install libopencv-dev

# 验证安装
pkg-config --modversion opencv4
```

#### 安装ONNX Runtime

**方法1：使用预编译版本（推荐）**

```bash
# 下载预编译版本（以Linux CPU为例）
cd /opt
sudo mkdir onnxruntime
cd onnxruntime

# 下载（从GitHub Releases）
# 版本：1.15.0 或更新版本
wget https://github.com/microsoft/onnxruntime/releases/download/v1.15.0/onnxruntime-linux-x64-1.15.0.tgz

# 解压
tar -xzf onnxruntime-linux-x64-1.15.0.tgz
sudo mv onnxruntime-linux-x64-1.15.0/* .

# 设置环境变量
echo 'export LD_LIBRARY_PATH=/opt/onnxruntime/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

**方法2：从源码编译**

```bash
# 克隆仓库
git clone https://github.com/microsoft/onnxruntime.git
cd onnxruntime

# 编译（需要较长时间）
./build.sh --config Release --build_shared_lib

# 安装
sudo ./build/Linux/Release/dist/install.sh
```

### 2.3 验证环境

```bash
# Python环境
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"
python3 -c "import onnx; print(f'ONNX: {onnx.__version__}')"

# C++环境
echo 'int main() { return 0; }' | g++ -x c++ - -o /tmp/test && /tmp/test
echo $?  # 应该输出0

# OpenCV
pkg-config --cflags opencv4  # 应该显示包含路径

# ONNX Runtime
ldconfig -p | grep onnxruntime  # 应该找到库文件
```

---

## 3. 核心概念讲解

### 3.1 深度学习基础

**神经网络是什么？**

神经网络是一种受人脑启发的计算模型，由多个相互连接的"神经元"组成。

```
输入层 → 隐藏层 → 输出层
  ↓       (特征提取)   ↓
图像    卷积层+池化层  分类结果
```

**卷积神经网络（CNN）**

CNN特别适合处理图像，核心操作：

1. **卷积层**：提取特征（边缘、纹理、形状）
2. **池化层**：降维（减少计算量）
3. **全连接层**：分类

```
猫图片(224x224x3)
    ↓
卷积层（提取特征）
    ↓
池化层（降维）
    ↓
...（重复多次）
    ↓
全连接层（分类）
    ↓
输出：[波斯猫:0.8, 暹罗猫:0.15, ...]
```

### 3.2 迁移学习

**什么是迁移学习？**

迁移学习是将一个任务上学到的知识应用到另一个相关任务上。

**通俗理解：**
- 会骑自行车 → 更容易学骑摩托车
- 识别人脸 → 更容易识别人脸表情

**在深度学习中：**

```
ImageNet预训练模型（识别1000类物体）
    ↓
提取通用特征（边缘、纹理、形状）
    ↓
迁移到猫分类（只需修改分类层）
    ↓
少量数据即可训练出好模型
```

**为什么有效？**
- 低层特征通用（边缘、颜色）
- 高层特征可迁移（物体部件）
- 只需微调最后一层

### 3.3 模型格式转换

**ONNX是什么？**

ONNX（Open Neural Network Exchange）是开放的神经网络交换格式。

```
PyTorch模型  ──导出──>  ONNX模型  ──推理──>  结果
TensorFlow模型 ──导出──>  ↑
                         │
                    中间格式
                    (跨框架通用)
```

**为什么需要ONNX？**
- 训练用Python（开发效率高）
- 推理用C++（性能好、易部署）
- ONNX是中间桥梁

### 3.4 图像预处理

**为什么需要预处理？**

1. **统一尺寸**：模型期望固定大小输入（如224×224）
2. **数值归一化**：将[0,255]像素值转为标准分布
3. **格式转换**：OpenCV用BGR，模型期望RGB

**预处理步骤：**

```cpp
// 原图: BGR, 任意尺寸, [0,255]
cv::Mat img = cv::imread("cat.jpg");

// 步骤1: BGR → RGB
cv::cvtColor(img, img, COLOR_BGR2RGB);

// 步骤2: Resize到224×224
cv::resize(img, img, Size(224, 224));

// 步骤3: 归一化到[0,1]
img.convertTo(img, CV_32F, 1.0/255.0);

// 步骤4: ImageNet标准化
pixel = (pixel - mean) / std;

// 步骤5: HWC → CHW
// [H,W,C] → [C,H,W]
```

### 3.5 Softmax函数

**Softmax的作用**

将模型输出的任意实数转换为概率分布（和为1）。

**公式：**

```
softmax(x_i) = exp(x_i) / sum(exp(x_j))

例如：
模型输出: [2.0, 1.0, 0.1]
exp(2.0) / (e^2 + e^1 + e^0.1) ≈ 0.66  →  66%
exp(1.0) / (e^2 + e^1 + e^0.1) ≈ 0.24  →  24%
exp(0.1) / (e^2 + e^1 + e^0.1) ≈ 0.10  →  10%
                                    和=100%
```

**为什么需要Softmax？**
- 模型输出是"logits"（任意实数）
- Softmax转换为可解释的概率
- 概率最大的就是预测结果

---

## 4. 实战操作步骤

### 4.1 准备数据

```bash
# 激活环境
source venv/bin/activate

# 下载数据集
python scripts/data_prepare.py --val-split 0.2

# 输出：
# ✓ 下载完成: data/raw/images.tar.gz
# ✓ 解压完成
# ✓ 数据集整理完成:
#   - 训练集: 5600 张
#   - 验证集: 1400 张
```

### 4.2 训练模型

```bash
# 开始训练
python scripts/train.py --epochs 30 --batch-size 32

# 训练输出示例：
# Epoch [1/30] Train Loss: 0.8234 Train Acc: 75.20% | Val Loss: 0.6543 Val Acc: 80.50%
#   ★ 新的最佳准确率: 80.50%
#   ✓ 保存最佳模型: checkpoints/best_model.pth
#
# ...
#
# Epoch [30/30] Train Loss: 0.1234 Train Acc: 95.80% | Val Loss: 0.2345 Val Acc: 92.30%
# ========================================================================
# 训练完成！
# 总耗时: 45.32 分钟
# 最佳验证准确率: 93.50%
# ========================================================================
```

### 4.3 导出ONNX

```bash
# 导出模型
python scripts/export_onnx.py --checkpoint checkpoints/best_model.pth

# 输出：
# ========================================================================
# ONNX模型导出
# ========================================================================
# 加载PyTorch模型...
# ✓ 模型加载成功
#   类别数: 10
#   最佳准确率: 93.50
#
# 导出ONNX模型...
# ✓ ONNX模型已导出: cpp_inference/models/cat_classifier.onnx
#
# 验证ONNX模型...
# ✓ ONNX模型结构有效
# ✓ ONNX模型验证成功（输出一致）
#
# ========================================================================
# ✓ 导出完成！
# ONNX模型: cpp_inference/models/cat_classifier.onnx
# 文件大小: 14.23 MB
# ========================================================================
```

### 4.4 编译C++程序

```bash
cd cpp_inference

# 创建构建目录
mkdir build && cd build

# 配置CMake
cmake ..

# 如果找不到ONNX Runtime，指定路径：
cmake -DONNXRUNTIME_ROOT=/opt/onnxruntime ..

# 编译
make -j4  # 使用4个核心编译

# 输出：
# [ 50%] Building CXX object CMakeFiles/cat_classifier.dir/src/cat_classifier.cpp.o
# [100%] Building CXX object CMakeFiles/cat_classifier.dir/src/main.cpp.o
# [100%] Linking CXX executable cat_classifier
```

### 4.5 运行推理

```bash
# 准备测试图片
wget https://example.com/test_cat.jpg -O test_cat.jpg

# 运行推理
./cat_classifier ../models/cat_classifier.onnx test_cat.jpg

# 输出：
# ========================================================================
# 配置信息
# ========================================================================
# 模型路径: ../models/cat_classifier.onnx
# 图像路径: test_cat.jpg
# Top-K:    5
# ========================================================================
#
# ✓ 模型加载成功: ../models/cat_classifier.onnx
# 输入 [0]: input shape=[1, 3, 224, 224]
# 输出 [0]: output shape=[1, 10]
# ✓ 加载了 10 个类别标签
#
# ========== 推理开始 ==========
# 图像路径: test_cat.jpg
# 预处理图像...
# ✓ 预处理完成
# 运行ONNX推理...
# 推理耗时: 45 ms
# ✓ 推理完成
# ========== 推理完成 ==========
#
# ========================================================================
#   分类结果
# ========================================================================
#
# 图像: test_cat.jpg
#
# Top-5 预测:
#
# 排名  类别                 置信度
# ----------------------------------------
# 1     Persian             85.3200%
# 2     Maine_Coon           8.2100%
# 3     Siamese              3.1500%
# 4     Bengal              1.9800%
# 5     Sphynx              0.8900%
#
# ========================================================================
```

---

## 5. 常见问题与解决

### 5.1 Python相关问题

**Q1: ImportError: No module named 'torch'**

```bash
# 解决：激活虚拟环境后安装
source venv/bin/activate
pip install torch torchvision
```

**Q2: CUDA out of memory**

```bash
# 解决：减小batch size
python scripts/train.py --batch-size 16  # 或更小
```

**Q3: 下载速度慢**

```bash
# 解决：使用国内镜像
pip install torch torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 5.2 C++相关问题

**Q1: fatal error: onnxruntime_cxx_api.h**

```bash
# 解决：设置ONNX Runtime路径
export CPATH=/opt/onnxruntime/include:$CPATH
# 或在CMake中指定
cmake -DONNXRUNTIME_ROOT=/opt/onnxruntime ..
```

**Q2: error while loading shared libraries: libonnxruntime.so**

```bash
# 解决：添加库路径
export LD_LIBRARY_PATH=/opt/onnxruntime/lib:$LD_LIBRARY_PATH

# 或永久添加
echo '/opt/onnxruntime/lib' | sudo tee /etc/ld.so.conf.d/onnxruntime.conf
sudo ldconfig
```

**Q3: OpenCV找不到**

```bash
# 解决：安装OpenCV开发库
sudo apt install libopencv-dev
```

### 5.3 推理相关问题

**Q1: 推理结果全是一个类别**

可能原因：
- 模型加载失败（检查模型路径）
- 预处理错误（检查归一化参数）
- 输入图像格式错误（检查RGB/BGR）

**Q2: 推理速度慢**

优化方案：
```cpp
// 使用单线程（避免线程开销）
session_options_->SetIntraOpNumThreads(1);

// 启用图优化
session_options_->SetGraphOptimizationLevel(
    GraphOptimizationLevel::ORT_ENABLE_ALL
);
```

**Q3: 内存占用高**

```cpp
// 释放不需要的资源
allocator.Free(input_name);
```

### 5.4 模型相关问题

**Q: 如何提高模型准确率？**

1. 增加训练数据
2. 数据增强（增加多样性）
3. 调整学习率
4. 增加训练epoch
5. 使用更大的模型

---

## 6. 进阶学习资源

### 6.1 在线资源

- **PyTorch官方教程**: https://pytorch.org/tutorials/
- **ONNX Runtime文档**: https://onnxruntime.ai/docs/
- **OpenCV教程**: https://docs.opencv.org/4.x/

### 6.2 推荐书籍

- 《深度学习》（花书）- Ian Goodfellow
- 《动手学深度学习》- 李沐
- 《C++ Primer》- Stanley Lippman

### 6.3 实战项目

1. **目标检测**：使用YOLOv5/ONNX
2. **语义分割**：使用DeepLabV3+
3. **移动部署**：使用CoreML（iOS）或TFLite（Android）
4. **实时推理**：摄像头实时分类

### 6.4 社区

- Stack Overflow（问题解答）
- GitHub（开源项目）
- Reddit r/MachineLearning（讨论）

---

**祝你学习顺利！如有问题，欢迎随时提问。**
