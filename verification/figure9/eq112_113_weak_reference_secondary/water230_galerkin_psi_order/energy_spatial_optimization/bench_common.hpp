#include <cuda_runtime.h>
#include <vector>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <iomanip>
inline void benchCheck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class F> double benchTime(F launch,int repeats=3){
 launch();benchCheck(cudaDeviceSynchronize());cudaEvent_t a,b;
 benchCheck(cudaEventCreate(&a));benchCheck(cudaEventCreate(&b));
 benchCheck(cudaEventRecord(a));for(int i=0;i<repeats;++i)launch();
 benchCheck(cudaEventRecord(b));benchCheck(cudaEventSynchronize(b));float ms;
 benchCheck(cudaEventElapsedTime(&ms,a,b));cudaEventDestroy(a);cudaEventDestroy(b);return ms/repeats;
}
inline double benchDiff(const double* a,const double* b,size_t count){
 std::vector<double>x(count),y(count);benchCheck(cudaMemcpy(x.data(),a,count*8,cudaMemcpyDeviceToHost));
 benchCheck(cudaMemcpy(y.data(),b,count*8,cudaMemcpyDeviceToHost));double err=0.,scale=0.;
 for(size_t i=0;i<count;++i){if(!std::isfinite(x[i])||!std::isfinite(y[i]))throw std::runtime_error("nonfinite comparison");
 err=std::max(err,std::abs(x[i]-y[i]));scale=std::max(scale,std::abs(x[i]));}
 if(err>2e-12*std::max(scale,1.))throw std::runtime_error("operator equivalence failed");return err/std::max(scale,1e-30);
}
