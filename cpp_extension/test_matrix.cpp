#include <iostream>
#include <random>
#include "matrix.h"

template<typename T>
void fill_random(Matrix<T>& M){
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<T> dist(-1.0,1.0);
    for(size_t i=0;i<M.rows();++i){
        for(size_t j=0;j<M.cols();++j){
            M(i,j) = dist(rng);
        }
    }
}

template<typename F>
double time_fn(F&& f,int repeats=3){
    using namespace std::chrono;
    double best = 1e300;
    for(int r=0;r<repeats;++r){
        auto t0 = high_resolution_clock::now();
        f();
        auto t1 = high_resolution_clock::now();
        double ms = duration<double,std::milli>(t1-t0).count();
        if(ms<best) best = ms;
    }
    return best;
}

int main(){
    size_t N = 1200; // 200 400 800 1200
    Matrix<double> A(N,N),B(N,N);
    fill_random(A);
    fill_random(B);

    std::cout<<"N="<<N<<" threads="<<std::thread::hardware_concurrency()<<"\n";

    auto t_naive = time_fn([&](){auto C = A.matmul_naive(B);},2);
    std::cout<<"naive (i-j-k): "<<t_naive<<" ms\n";

    auto t_ikj = time_fn([&](){auto C = A.matmul_ikj(B);},2);
    std::cout<<"ikj (cache-friendly): "<<t_ikj<<" ms\n";

    auto t_par = time_fn([&](){auto C = A.matmul_parallel(B,4);},2); // 指定4线程
    std::cout<<"parallel (4 threads): "<<t_par<<" ms\n";

    return 0;
}