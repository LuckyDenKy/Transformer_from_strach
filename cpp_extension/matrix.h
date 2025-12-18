#pragma once // 保证此头文件只会被编译器include一次，避免重复包含导致的重复定义的错误
#include<vector>
#include<stdexcept>
#include<thread>
#include<future>
#include<chrono>
#include<algorithm>

template<typename T>  // 定义一个模板，使后面的类或函数可以接收任意类型T
class Matrix{
private:
    size_t rows_,cols_;  // 无符号整数类型，大小取决于平台（32位系统4字节，64位系统8字节）
    std::vector<T> data_; // 下划线结尾命名的变量可以用来表示类的成员变量，与函数参数、局部变量区分开，易读性高
public:
    Matrix(size_t rows,size_t cols):rows_(rows),cols_(cols),data_(rows*cols){}

    size_t rows() const {return rows_;}  // const 放在成员函数后面表示：这个成员函数不会修改类的任何成员变量，也不会调用非 const 成员函数
    size_t cols() const {return cols_;}

    // 元素访问（读写）
    T& operator()(size_t r,size_t c){
        return data_[r * cols_ + c];
    }

    // 元素访问（只读），第一个 const 表示：返回一个 常量引用 表示调用者不能修改返回的值
    const T& operator()(size_t r,size_t c) const {
        return data_[r * cols_ + c];
    }

    // 加法
    Matrix<T> operator+(const Matrix<T>& other) const {
        if(rows_ != other.rows_ || cols_ != other.cols_){  // 同一个类的成员函数可以直接访问任何同类型对象的私有成员
            throw std::runtime_error("矩阵维度不相等，无法做加法");
        }

        Matrix<T> result(rows_,cols_);

        for(size_t i=0;i<rows_;++i){
            for(size_t j=0;j<cols_;++j){
                result(i,j) = (*this)(i,j) + other(i,j);
            }
        }

        return result;
    }

    // 矩阵乘法
    Matrix<T> dot(const Matrix<T>& other) const{
        if(cols_ != other.rows_){
            throw std::runtime_error("第一个矩阵的列数与第二个矩阵的行数不相等，无法做矩阵乘法");
        }

        Matrix<T> result(rows_,other.cols_);
        
        // 三重循环
        for(size_t i=0;i<rows_;++i){
            for(size_t j=0;j<other.cols_;++j){
                T sum = 0;
                for(int k=0;k<cols_;++k){
                    sum += (*this)(i,k) * other(k,j);
                }
                result(i,j) = sum;
            }
        }

        return result;
    }

    // 转置
    Matrix<T> transpose() const {
        Matrix<T> result(cols_,rows_);
        for(size_t i=0;i<rows_;++i){
            for(size_t j=0;j<cols_;++j){
                result(j,i) = (*this)(i,j);
            }
        }
        return result;
    }

    // 三种不同矩阵乘法实现
    /// 普通的
    Matrix<T> matmul_naive(const Matrix<T>& other) const {
        if(cols_ != other.rows_) throw std::runtime_error("维度不匹配");
        Matrix<T> result(rows_,other.cols_);

        for(size_t i=0;i<rows_;++i){
            for(size_t j=0;j<cols_;++j){
                T sum = 0;
                for(int k=0;k<cols_;++k){
                    sum += (*this)(i,k)*other(k,j);
                }
                result(i,j) = sum;
            }
        }

        return result;
    }

    // 内存友好的
    Matrix<T> matmul_ikj(const Matrix<T>& other) const{
        if(cols_ != other.rows_) throw std::runtime_error("维度不匹配");
        Matrix<T> result(rows_,other.cols_);

        for(size_t i=0;i<rows_;++i){
            for(size_t k=0;k<cols_;++k){
                T aik = (*this)(i,k);
                for(size_t j=0;j<other.cols_;++j){
                    result(i,j) += aik * other(k,j);
                    
                }
            }
        }

        return result;
    }

    Matrix<T> matmul_parallel(const Matrix<T>& other,size_t num_threads = std::thread::hardware_concurrency()) const {
        /*
        std::thread::hardware_concurrency() 返回当前机器上理论上支持并发的线程数量（通常取决于CPU核心数或线程数）
        */
        if(cols_ != other.rows_) throw std::runtime_error("维度不匹配");
        if(num_threads == 0) num_threads = 1;
        Matrix<T> result(rows_,other.cols_);

        // partion rows among threads
        /*
        auto worker = [&](size_t row_begin,size_t row_end) 定义了一个 lambda 表达式，并把它赋值给变量 worker。
        语法组成：[&]
        [&] 是捕获列表，表示按引用捕获外部作用域所有变量，即 lambda 内部可以直接用外面的变量，例如 this,result
        (size_t row_begin,size_t row_end) 是参数列表
        {...} 是函数体，这里表示按行来计算
        */
        auto worker = [&](size_t row_begin,size_t row_end){
            for(size_t i=row_begin;i<row_end;++i){
                for(size_t k = 0;k<cols_;++k){
                    T aik = (*this)(i,k);
                    for(size_t j=0;j<other.cols_;++j){
                        result(i,j) += aik * other(k,j);
                    }
                }
            }
        };

        std::vector<std::thread> threads;
        threads.reserve(num_threads); // 预先分配内存，提高效率（避免多次 realloc）
        size_t rows_per = (rows_ + num_threads - 1) / num_threads;
        size_t start = 0; // 当前分配到的起始行索引
        // 循环创建线程
        for(size_t t=0;t<num_threads && start < rows_;++t){
            size_t end = std::min(rows_,start + rows_per);
            threads.emplace_back(worker,start,end); // 创建并启动线程 → 立即并行执行
            start = end;
        }
        for(auto &th : threads) th.join(); // 等待线程完成 → 主线程按顺序阻塞等待每个线程，但线程本身是并行运行的
        return result;
    }

    /*测试结果：
    size_t N = 200; // 200 400 800 1200
    Matrix<double> A(N,N),B(N,N);

    std::cout<<"N="<<N<<" threads="<<std::thread::hardware_concurrency()<<"\n";

    auto t_naive = time_fn([&](){auto C = A.matmul_naive(B);},2);
    std::cout<<"naive (i-j-k): "<<t_naive<<" ms\n";

    auto t_ikj = time_fn([&](){auto C = A.matmul_ikj(B);},2);
    std::cout<<"ikj (cache-friendly): "<<t_ikj<<" ms\n";

    auto t_par = time_fn([&](){auto C = A.matmul_parallel(B,4);},2); // 指定4线程
    std::cout<<"parallel (4 threads): "<<t_par<<" ms\n";

    N = 200:
    naive (i-j-k): 5.87308 ms
    ikj (cache-friendly): 1.40231 ms
    parallel (4 threads): 0.68629 ms

    N = 400:
    naive (i-j-k): 52.7997 ms
    ikj (cache-friendly): 10.2529 ms
    parallel (4 threads): 3.37486 ms

    N = 800:
    naive (i-j-k): 454.276 ms
    ikj (cache-friendly): 78.358 ms
    parallel (4 threads): 25.9765 ms

    N = 1200:
    naive (i-j-k): 1656.11 ms
    ikj (cache-friendly): 285.985 ms
    parallel (4 threads): 102.706 ms

    */ 
};