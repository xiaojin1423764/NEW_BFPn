#pragma once
#include <cerrno>
#include <cstdlib>
#include <sys/mman.h>
#include <unistd.h>

namespace frozen_birth_window {
constexpr int old_n = 15;

// Transfer time-integrated source strength at the same physical node. The
// original trapezoidal edge weights become full weights at interior nodes.
__global__ void embed(const double* small, double* wide, size_t length,
                      int n, int na, int offset) {
    const size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= length) return;
    const int a=i%na, y=(i/na)%(n+1), z=(i/na/(n+1))%(n+1);
    if (y<offset || z<offset || y>offset+old_n || z>offset+old_n) {
        wide[i]=0.;
        return;
    }
    const size_t g=i/na/(n+1)/(n+1);
    const int iy=y-offset, iz=z-offset;
    double weight=1.;
    if (offset) {
        if (iy==0 || iy==old_n) weight*=.5;
        if (iz==0 || iz==old_n) weight*=.5;
    }
    wide[i]=weight*small[((g*(old_n+1)+iz)*(old_n+1)+iy)*na+a];
}

class Exchange {
    int peer;
    size_t count;
    double* host;
    DeviceArray<double> small;
    void send(char c) {
        ssize_t n;
        do { n=write(peer,&c,1); } while (n<0 && errno==EINTR);
        if (n!=1) throw std::runtime_error("Frozen source: could not signal peer");
    }
    void wait(char expected) {
        char c=0;
        ssize_t n;
        do { n=read(peer,&c,1); } while (n<0 && errno==EINTR);
        if (n!=1 || c!=expected) throw std::runtime_error("Frozen source: peer disconnected or out of sync");
    }
public:
    Exchange(int ng,int na,bool receiving)
        : peer(std::stoi(std::getenv("BFPN_WINDOW_SOCKET"))),
          count(size_t(ng)*na*(old_n+1)*(old_n+1)) {
        const int shared_fd=std::stoi(std::getenv("BFPN_WINDOW_SHM"));
        void* mapped=mmap(nullptr,count*sizeof(double),PROT_READ|PROT_WRITE,MAP_SHARED,shared_fd,0);
        if (mapped==MAP_FAILED) throw std::runtime_error("Frozen source: shared mapping failed");
        host=static_cast<double*>(mapped);
        if (receiving) small.allocate(count);
    }
    ~Exchange() { munmap(host,count*sizeof(double)); }
    void publish(const double* source,cudaStream_t stream) {
        CUDA_CHECK(cudaMemcpyAsync(host,source,count*sizeof(double),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        send('s');
        wait('a');
    }
    void receive(double* source,int n,int ng,int na,cudaStream_t stream) {
        wait('s');
        CUDA_CHECK(cudaMemcpyAsync(small.data(),host,count*sizeof(double),cudaMemcpyHostToDevice,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        send('a');
        const size_t total=size_t(ng)*na*(n+1)*(n+1);
        embed<<<(total+255)/256,256,0,stream>>>(small.data(),source,total,n,na,(n-old_n)/2);
        CUDA_CHECK(cudaGetLastError());
    }
};
}
