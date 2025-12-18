# 用 Python 测试算子
import sys
import numpy as np

sys.path.append("./build")  # 把 build 目录加入 Python 搜索路径
import attention_ext

# 创建矩阵
A = attention_ext.Matrix(2, 3)
B = attention_ext.Matrix(3, 2)

# 设置值
A.set(0, 0, 1.0)
A.set(0, 1, 2.0)
A.set(0, 2, 3.0)
B.set(0, 0, 4.0)
B.set(1, 0, 5.0)
B.set(2, 0, 6.0)
B.set(0, 1, 7.0)
B.set(1, 1, 8.0)
B.set(2, 1, 9.0)

# 矩阵乘法
C = A.dot(B)
print(C.at(0, 0), C.at(0, 1))  # 输出矩阵元素

# 并行矩阵乘法
D = A.matmul_parallel(B)
print(D.at(0, 0), D.at(0, 1))

# 矩阵加法
E = A + A
print(E.at(0, 0), E.at(0, 1), E.at(0, 2))

# 转置
F = A.transpose()
print(F.rows(), F.cols())

