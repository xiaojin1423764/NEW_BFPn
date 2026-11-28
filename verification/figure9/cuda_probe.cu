#include <cuda_runtime.h>
#include <cstdio>

int main() {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    std::printf("cudaGetDeviceCount: %s (%d); devices=%d\n",
                cudaGetErrorString(status), static_cast<int>(status), count);
    return status == cudaSuccess && count > 0 ? 0 : 1;
}
