# CMake配置文件 - 猫种类分类C++推理程序
#
# CMake是一个跨平台的构建系统生成工具
# 它可以生成不同平台下的构建文件（如Makefile、Visual Studio项目等）

cmake_minimum_required(VERSION 3.16)
project(cat_classifier VERSION 1.0 LANGUAGES CXX)

# 设置C++标准
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 编译选项
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra)
endif()

# 查找依赖库
# ============

# OpenCV - 用于图像读取和预处理
# 如果没有安装，可以使用: sudo apt install libopencv-dev
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libs: ${OpenCV_LIBS}")

# ONNX Runtime - 用于ONNX模型推理
# 需要手动安装: https://github.com/microsoft/onnxruntime
# 这里假设安装在 /opt/onnxruntime
set(ONNXRUNTIME_ROOT "/opt/onnxruntime" CACHE PATH "ONNX Runtime installation directory")

if(NOT EXISTS ${ONNXRUNTIME_ROOT})
    message(WARNING "ONNX Runtime not found at ${ONNXRUNTIME_ROOT}")
    message(WARNING "Please install ONNX Runtime or set ONNXRUNTIME_ROOT")
    message(WARNING "Download from: https://github.com/microsoft/onnxruntime/releases")
endif()

# 包含目录
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_ROOT}/include
)

# 链接目录
link_directories(
    ${ONNXRUNTIME_ROOT}/lib
)

# 源文件
set(SOURCES
    src/main.cpp
    src/cat_classifier.cpp
)

# 头文件
set(HEADERS
    include/cat_classifier.h
)

# 创建可执行文件
add_executable(cat_classifier ${SOURCES} ${HEADERS})

# 链接库
target_link_libraries(cat_classifier
    ${OpenCV_LIBS}
    onnxruntime     # ONNX Runtime库
)

# 安装规则
install(TARGETS cat_classifier
    RUNTIME DESTINATION bin
)

# 打印配置信息
message(STATUS "")
message(STATUS "Configuration Summary:")
message(STATUS "  C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  OpenCV: ${OpenCV_VERSION}")
message(STATUS "  ONNX Runtime: ${ONNXRUNTIME_ROOT}")
message(STATUS "")
