#pragma once

namespace secondary_reaction_tap {
// Physical scalar-fluence moment: (sqrt(q) * q^-3/2) times the projected
// unknown. Keep y for the AB remap; z has no component along the AB axis.
__global__ void moments(const double* f, const double* slope, double2* out,
                        int ny, int nz, int na, double measure) {
    const int y = blockIdx.x % (ny+1), g = blockIdx.x / (ny+1);
    const int t = threadIdx.x;
    double2 v = make_double2(0.,0.);
    for (int i=t; i<(nz+1)*na; i+=blockDim.x) {
        const int z=i/na, a=i%na;
        const size_t idx=((size_t(g)*(nz+1)+z)*(ny+1)+y)*na+a;
        const double w = projectedQInv(a)*(z==0 || z==nz ? .5 : 1.);
        v.x += w*f[idx]; v.y += w*slope[idx];
    }
    __shared__ double2 scratch[128];
    scratch[t]=v;
    __syncthreads();
    for (int stride=64; stride; stride>>=1) {
        if (t<stride) {
            scratch[t].x+=scratch[t+stride].x;
            scratch[t].y+=scratch[t+stride].y;
        }
        __syncthreads();
    }
    if (t==0) {
        const double w = measure*(y==0 || y==ny ? .5 : 1.);
        out[blockIdx.x]=make_double2(w*scratch[0].x,w*scratch[0].y);
    }
}

class Tap {
    DeviceArray<double2> buf;
    std::vector<double2> host;
    std::ofstream file;
public:
    Tap(int ng,int ny) : host(ng*(ny+1)), file("secondary_reaction_moments.bin",std::ios::binary) {
        const int32_t header[]={912101,1,ng,ny+1};
        file.write(reinterpret_cast<const char*>(header),sizeof(header));
        if (!file) throw std::runtime_error("Cannot open secondary reaction moment output");
        buf.allocate(host.size());
    }
    void save(const double* f,const double* slope,int ng,int ny,int nz,int na,double measure,double s) {
        moments<<<ng*(ny+1),128>>>(f,slope,buf.data(),ny,nz,na,measure);
        CUDA_CHECK(cudaGetLastError());
        buf.copyToHost(host.data(),host.size());
        file.write(reinterpret_cast<const char*>(&s),sizeof(s));
        file.write(reinterpret_cast<const char*>(host.data()),host.size()*sizeof(double2));
        if (!file) throw std::runtime_error("Cannot write secondary reaction moments");
    }
};
}
