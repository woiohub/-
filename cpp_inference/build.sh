#!/bin/bash
# C++推理程序构建脚本

set -e  # 遇到错误立即退出

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  猫种类分类 - C++推理程序构建${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# 检查依赖
echo -e "${YELLOW}检查依赖...${NC}"

# 检查CMake
if ! command -v cmake &> /dev/null; then
    echo -e "${RED}错误: 未找到 cmake${NC}"
    echo "请安装: sudo apt install cmake"
    exit 1
fi
echo -e "  ✓ cmake: $(cmake --version | head -n1)"

# 检查g++
if ! command -v g++ &> /dev/null; then
    echo -e "${RED}错误: 未找到 g++${NC}"
    echo "请安装: sudo apt install build-essential"
    exit 1
fi
echo -e "  ✓ g++: $(g++ --version | head -n1)"

# 检查OpenCV
if ! pkg-config --exists opencv4; then
    echo -e "${RED}错误: 未找到 OpenCV${NC}"
    echo "请安装: sudo apt install libopencv-dev"
    exit 1
fi
echo -e "  ✓ OpenCV: $(pkg-config --modversion opencv4)"

# 检查ONNX Runtime
ONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-/opt/onnxruntime}"
if [ ! -d "$ONNXRUNTIME_ROOT" ]; then
    echo -e "${YELLOW}警告: 未找到 ONNX Runtime${NC}"
    echo "  默认路径: $ONNXRUNTIME_ROOT"
    echo "  请设置环境变量: export ONNXRUNTIME_ROOT=/path/to/onnxruntime"
    echo ""
    read -p "是否继续构建? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo -e "  ✓ ONNX Runtime: $ONNXRUNTIME_ROOT"
fi

echo ""
echo -e "${GREEN}依赖检查完成！${NC}"
echo ""

# 创建构建目录
BUILD_DIR="build"
echo -e "${YELLOW}创建构建目录: $BUILD_DIR${NC}"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# 配置CMake
echo -e "${YELLOW}配置 CMake...${NC}"
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT"

# 编译
echo ""
echo -e "${YELLOW}编译项目...${NC}"
make -j$(nproc)

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  ✓ 构建完成！${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "可执行文件: $BUILD_DIR/cat_classifier"
echo ""
echo "使用方法:"
echo "  cd $BUILD_DIR"
echo "  ./cat_classifier ../models/cat_classifier.onnx <图片路径>"
echo ""
