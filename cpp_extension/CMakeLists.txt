# 指定最低 CMake 版本为 3.10，如果版本低于此会报错。
# 确保使用的 CMake 支持后续命令和现代 C++ 项目特性。
cmake_minimum_required(VERSION 3.10)

# 定义项目名为 attention_ext，并指定该项目使用 C++ 语言。
project(attention_ext)

# 设置 C++ 标准为 C++17，保证支持现代语法（如 auto、lambda、shared_ptr 等）。
set(CMAKE_CXX_STANDARD 17)

# 使用当前 Conda 环境下的 Python。
set(Python3_EXECUTABLE "$ENV{CONDA_PREFIX}/bin/python")

# 手动指定 Python 头文件和库的位置，保证编译时使用 Conda Python 而非系统 Python。
# INCLUDE_DIRS：Python.h 等头文件路径
# LIBRARIES：libpython3.12.so 动态库路径
set(Python3_INCLUDE_DIRS "$ENV{CONDA_PREFIX}/include/python3.12")
set(Python3_LIBRARIES "$ENV{CONDA_PREFIX}/lib/libpython3.12.so")

# 告诉 CMake 在 Conda 环境中查找 pybind11 的 CMake 配置文件。
set(CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}/lib/python3.12/site-packages/pybind11/share/cmake/pybind11")

# find_package(pybind11 REQUIRED) 会找到 pybind11 并提供 include 目录等信息。
# REQUIRED 表示如果没找到会报错，保证 pybind11 可用。
find_package(pybind11 REQUIRED)

# 添加 pybind11 的头文件路径到编译器搜索路径。
# 这样在 C++ 文件中可以直接使用 #include <pybind11/pybind11.h>。
include_directories(${pybind11_INCLUDE_DIRS})

# 添加一个库 target，类型是 MODULE（生成 Python 可加载的动态库）
# attention.cpp：实现核心算法
# bindings.cpp：pybind11 封装，将 C++ 函数暴露给 Python
add_library(attention_ext MODULE attention.cpp bindings.cpp)

# 移除默认 lib 前缀，生成的文件名为 attention_ext.so 而不是 libattention_ext.so
# Python 导入模块时不需要 lib 前缀。
set_target_properties(attention_ext PROPERTIES PREFIX "")

# 添加一个可执行文件
add_executable(test_matrix test_matrix.cpp)
target_compile_options(test_matrix PRIVATE -O3 -march=native -DNDEBUG)
