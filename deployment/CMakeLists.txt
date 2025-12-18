cmake_minimum_required(VERSION 3.15)
project(onnx_sentiment_cpp LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ONNXRUNTIME_ROOT /mnt/c/Users/liuhz/Desktop/files/projects/Transformer_From_Strach/deployment/onnxruntime-linux-x64-gpu-1.23.2)
set(ONNXRUNTIME_INCLUDE_DIR ${ONNXRUNTIME_ROOT}/include)
set(ONNXRUNTIME_LIB_DIR ${ONNXRUNTIME_ROOT}/lib)

add_executable(infer infer.cpp)
target_include_directories(infer PRIVATE ${ONNXRUNTIME_INCLUDE_DIR}) # 头文件
target_link_directories(infer PRIVATE ${ONNXRUNTIME_LIB_DIR}) # 链接库搜索路径
target_link_libraries(infer onnxruntime) # 链接 onnxruntime

set_target_properties(infer PROPERTIES BUILD_RPATH ${ONNXRUNTIME_LIB_DIR})
target_compile_options(infer PRIVATE
    -Wall
    -Wextra
)

message(STATUS "ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime lib: ${ONNXRUNTIME_LIB_DIR}")