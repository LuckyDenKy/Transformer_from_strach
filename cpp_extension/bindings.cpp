// pybind11 包装
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "matrix.h"

namespace py = pybind11;

PYBIND11_MODULE(attention_ext,m){
    m.doc() = "C++ Attention extension";
    
    // 暴露 Matrix<double> 类
    py::class_<Matrix<double>>(m,"Matrix")
        .def(py::init<size_t,size_t>(),py::arg("rows"),py::arg("cols"))
        .def("rows",&Matrix<double>::rows)
        .def("cols",&Matrix<double>::cols)
        
        // 元素访问与修改
        .def("at",[](const Matrix<double>& mat,size_t i,size_t j) {return mat(i,j);})
        .def("set",[](Matrix<double>& mat,size_t i,size_t j,double val){mat(i,j) = val;})

        // 矩阵运算
        .def("__add__",&Matrix<double>::operator+)
        .def("dot",&Matrix<double>::dot)
        .def("transpose",&Matrix<double>::transpose)
        .def("matmul_naive",&Matrix<double>::matmul_naive)
        .def("matmul_ikj",&Matrix<double>::matmul_ikj)
        .def("matmul_parallel",&Matrix<double>::matmul_parallel,py::arg("other"),py::arg("num_threads") = std::thread::hardware_concurrency()
    );
}