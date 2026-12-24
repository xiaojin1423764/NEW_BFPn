#pragma once
#include <cub/device/device_scan.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <cub/iterator/transform_input_iterator.cuh>

// Diagnostic only: sample the original joint-source parent distribution
// weighted by its backward + rejected-forward birth energy. No feedback to F.
namespace omitted_source_tap {
constexpr int replicas=2, strata=128, sample_count=replicas*strata;

struct Weight {
    const float* x;
    const double* rates;
    int lanes, na, ny, nz;
    double w;
    __device__ double operator()(int i) const {
        const int angle=i%na, sp=(i%lanes)/na, e=i/lanes;
        const int iy=sp%(ny+1), iz=sp/(ny+1);
        const double yz=(iy==0 || iy==ny ? .5:1.)*(iz==0 || iz==nz ? .5:1.);
        const double* r=rates+(static_cast<size_t>(e)*na+angle)*10;
        return x[i]*projectedQInv(angle)*w*yz*(r[5]+r[7]);
    }
};

__device__ unsigned long long mix(unsigned long long x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}

__global__ void pick(const double* cdf, int n, int call, int* out) {
    const int j=threadIdx.x;
    const double total=cdf[n-1];
    if (total<=0.) {out[j]=-1; return;}
    const auto rnd=mix((static_cast<unsigned long long>(call)*sample_count+j+1)*0x9e3779b97f4a7c15ULL);
    const double unit=static_cast<double>(rnd>>11)*0x1.0p-53;
    const double target=(j%strata+unit)/strata*total;
    int lo=0, hi=n-1;
    while (lo<hi) {
        const int mid=lo+(hi-lo)/2;
        if (cdf[mid]<=target) lo=mid+1; else hi=mid;
    }
    out[j]=lo;
}

class Tap {
    DeviceArray<double> cdf;
    DeviceArray<unsigned char> workspace;
    DeviceArray<int> ids;
    size_t bytes=0;
    int n;
    std::ofstream file;
public:
    explicit Tap(int size):n(size),file("omitted_source_parents.bin",std::ios::binary) {
        if (!file) throw std::runtime_error("Cannot open parent sample stream");
        const std::array<int32_t,4> header{814203, replicas, strata, size};
        file.write(reinterpret_cast<const char*>(header.data()),sizeof(header));
        cdf.allocate(n); ids.allocate(sample_count);
    }
    void record(Weight weight,double ds,double expected,int call,cudaStream_t stream) {
        using Input=cub::TransformInputIterator<double,Weight,cub::CountingInputIterator<int>>;
        Input input(cub::CountingInputIterator<int>(0),weight);
        if (bytes==0) {
            CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr,bytes,input,cdf.data(),n,stream));
            workspace.allocate(bytes);
        }
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(workspace.data(),bytes,input,cdf.data(),n,stream));
        pick<<<1,sample_count,0,stream>>>(cdf.data(),n,call,ids.data());
        CUDA_CHECK(cudaGetLastError());
        double total=0;
        std::array<int32_t,sample_count> selected{};
        CUDA_CHECK(cudaMemcpyAsync(&total,cdf.data()+n-1,sizeof(total),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaMemcpyAsync(selected.data(),ids.data(),sizeof(selected),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (std::abs(total-expected)>1e-12+5e-12*expected)
            throw std::runtime_error("Parent CDF energy disagrees with original omitted-source ledger");
        total*=ds;
        file.write(reinterpret_cast<const char*>(&total),sizeof(total));
        file.write(reinterpret_cast<const char*>(selected.data()),sizeof(selected));
        if (call%100==0) file.flush();
        if (!file) throw std::runtime_error("Could not write the parent sample stream");
    }
};
}
