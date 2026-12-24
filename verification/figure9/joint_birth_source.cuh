#pragma once

// Water230 verification only. The sampled joint law is piecewise constant in
// each incoming energy group and is a sum over relative-angle annuli. The Q2
// input moment integrates to zero within each group. All angle Jacobians are
// already accounted for by the preprojected angular matrices.
namespace joint_birth {

__global__ void center(const double* f, const double* old, float* x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<n) x[i] = static_cast<float>(.5*(max(f[i],0.)+max(old[i],0.)));
}

__global__ void promote(const float* x, double* f, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<n) f[i] = x[i];
}

__global__ void audit(const float* x, const float* z, const double* rates,
                      double* result, int lanes, int na, int ny, int nz,
                      double emin, double h, double measure) {
    const int e=blockIdx.x, t=threadIdx.x;
    double in=0., out=0.;
    double a[12]={};
    for (int lane=t;lane<lanes;lane+=blockDim.x) {
        const int sp=lane/na, iy=sp%(ny+1), iz=sp/(ny+1), angle=lane%na;
        double w=measure*h;
        if (iy==0 || iy==ny) w*=.5;
        if (iz==0 || iz==nz) w*=.5;
        const size_t i=static_cast<size_t>(e)*lanes+lane;
        in=w*projectedQInv(angle)*x[i];
        out=w*projectedQMinusThreeHalves(angle)*z[i];
        const double* r=rates+(static_cast<size_t>(e)*na+angle)*10;
        #pragma unroll
        for (int j=0;j<10;++j) a[j]+=in*r[j];
        a[10]+=out;
        a[11]+=out*(emin+(e+.5)*h);
    }
    __shared__ double scratch[12][256];
    #pragma unroll
    for (int j=0;j<12;++j) scratch[j][t]=a[j];
    __syncthreads();
    for (int d=128;d;d/=2) {
        if (t<d) {
            #pragma unroll
            for (int j=0;j<12;++j) scratch[j][t]+=scratch[j][t+d];
        }
        __syncthreads();
    }
    if (t==0) for (int j=0;j<12;++j) result[e*12+j]=scratch[j][0];
}

class Operator {
    int ng, na, ny, nz, lanes, bands=0, calls=0;
    size_t kk, aa, nn;
    DeviceArray<float> k,A,x,y,z;
    DeviceArray<double> rates,check;
    cublasHandle_t handle=nullptr;
    std::ofstream log;

    void multiply(int nlanes) {
        const float one=1.f, zero=0.f;
        // Column-major views: X[lane,inE]*K[inE,outE], then
        // A[outAngle,inAngle]*Y[inAngle,space+outE*spaces].
        for (int b=0;b<bands;++b) {
            CUBLAS_CHECK(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,
                nlanes,ng,ng,&one,x.data(),CUDA_R_32F,nlanes,
                k.data()+b*kk,CUDA_R_32F,ng,&zero,y.data(),CUDA_R_32F,nlanes,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            CUBLAS_CHECK(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,
                na,ng*(nlanes/na),na,&one,A.data()+b*aa,CUDA_R_32F,na,
                y.data(),CUDA_R_32F,na,b?&one:&zero,z.data(),CUDA_R_32F,na,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        }
    }

    void pulse_check(const std::vector<float>& hK,const std::vector<float>& hA,
                     cudaStream_t stream) {
        const int test_lanes=2*na;
        const std::array<int,4> eg{442,400,250,33};
        const std::array<int,4> al{na/2,0,na-1,na/2+3};
        const std::array<float,4> m{1.f,.125f,.875f,.25f};
        std::vector<float> input(ng*test_lanes), output(input.size());
        std::vector<double> expect(input.size());
        for (int s=0;s<4;++s) {
            const int sp=s/2;
            input[eg[s]*test_lanes+sp*na+al[s]]=m[s];
            for (int b=0;b<bands;++b) for (int e=0;e<ng;++e) for (int a=0;a<na;++a)
                expect[e*test_lanes+sp*na+a]+=static_cast<double>(m[s])*
                    hK[b*kk+e*ng+eg[s]]*hA[b*aa+al[s]*na+a];
        }
        x.copyFromHost(input.data(),input.size());
        multiply(test_lanes);
        CUDA_CHECK(cudaMemcpyAsync(output.data(),z.data(),output.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double l1=0., norm=0., maxerr=0.;
        for (size_t i=0;i<output.size();++i) {
            const double err=std::abs(output[i]-expect[i]);
            l1+=err; norm+=expect[i]; maxerr=std::max(maxerr,err);
        }
        if (!(norm>0 && l1/norm<1.e-6 && maxerr<1.e-8))
            throw std::runtime_error("Joint source GPU pulse disagrees with direct double sum");
        std::cout << "JOINT_SOURCE_PULSE relative_l1=" << l1/norm
                  << " max_absolute=" << maxerr << '\n';
    }

public:
    Operator(const char* path,int ng_,int angle_order,int ny_,int nz_,cudaStream_t stream):
        ng(ng_),na(angle_order*angle_order),ny(ny_),nz(nz_),lanes(na*(ny+1)*(nz+1)),
        kk(static_cast<size_t>(ng)*ng),aa(static_cast<size_t>(na)*na),
        nn(static_cast<size_t>(ng)*lanes),log("joint_birth_ledger.csv") {
        std::ifstream in(path,std::ios::binary);
        const auto read=[&](auto* p,size_t n){
            if (!in.read(reinterpret_cast<char*>(p),n*sizeof(*p)))
                throw std::runtime_error("Truncated joint source table");
        };
        std::array<int32_t,6> h{};
        read(h.data(),h.size());
        bands=h[4];
        if (h[0]!=812303 || h[1]!=ng || h[2]!=angle_order || h[3]!=angle_order ||
            bands<1 || bands>15 || h[5]!=5 || !log)
            throw std::runtime_error("Invalid Water230 joint source format");
        std::vector<float> hK(bands*kk),hA(bands*aa);
        std::vector<double> hRates(static_cast<size_t>(ng)*na*10);
        read(hK.data(),hK.size());read(hA.data(),hA.size());read(hRates.data(),hRates.size());
        const auto bad=[](auto v){return !std::isfinite(v) || v<0;};
        if (in.peek()!=std::char_traits<char>::eof() || std::any_of(hK.begin(),hK.end(),bad) ||
            std::any_of(hA.begin(),hA.end(),bad) || std::any_of(hRates.begin(),hRates.end(),bad))
            throw std::runtime_error("Invalid joint source coefficients");
        k.allocate(hK.size());k.copyFromHost(hK.data());
        A.allocate(hA.size());A.copyFromHost(hA.data());
        rates.allocate(hRates.size());rates.copyFromHost(hRates.data());
        x.allocate(nn);y.allocate(nn);z.allocate(nn);check.allocate(ng*12);
        CUBLAS_CHECK(cublasCreate(&handle));
        CUBLAS_CHECK(cublasSetStream(handle,stream));
        pulse_check(hK,hA,stream);
        log<<"call,dx_cm,all_N,all_E,cutoff_N,cutoff_E,backward_N,backward_E,"
              "outside_chart_N,outside_chart_E,transported_N,transported_E,gpu_N,gpu_E\n";
    }

    ~Operator() { if (handle) cublasDestroy(handle); }

    void apply(const double* f,const double* old,double* rhs,double dx,
               double emin,double dg,double measure,cudaStream_t stream) {
        const int blocks=(nn+255)/256;
        center<<<blocks,256,0,stream>>>(f,old,x.data(),nn);
        CUDA_CHECK(cudaGetLastError());
        multiply(lanes);
        promote<<<blocks,256,0,stream>>>(z.data(),rhs,nn);
        CUDA_CHECK(cudaGetLastError());
        audit<<<ng,256,0,stream>>>(x.data(),z.data(),rates.data(),check.data(),lanes,na,ny,nz,emin,dg,measure);
        CUDA_CHECK(cudaGetLastError());
        std::vector<double> host(ng*12);
        CUDA_CHECK(cudaMemcpyAsync(host.data(),check.data(),host.size()*sizeof(double),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::array<double,12> tally{};
        for (int e=0;e<ng;++e) for (int j=0;j<12;++j) tally[j]+=host[e*12+j];
        for (int j=0;j<2;++j) {
            if (std::abs(tally[j]-tally[j+2]-tally[j+4]-tally[j+6]-tally[j+8])>1.e-11 ||
                !(std::abs(tally[j+8]-tally[j+10])<1.e-10+1.e-6*tally[j+8]))
                throw std::runtime_error("Joint source number or energy ledger failed");
        }
        log<<std::setprecision(17)<<calls++<<','<<dx;
        for (double v:tally) log<<','<<v;
        log<<'\n';
    }
};
}
