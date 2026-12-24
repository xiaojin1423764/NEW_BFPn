// Isolated reproducer for the PCG shared-scratch reuse hazard.
// Compile with -DPCG_SOURCE='"/absolute/path/to/angle_diffusion.cu"'.
#include PCG_SOURCE
#include <iostream>
#include <iomanip>

int main() {
    const int n = 11, m = n * n, planes = 32;
    const auto geo = assembleFullMetricAngularGeometry(n, n, 2. / 12, 2. / 12);
    std::vector<double> state(planes*m), soa(9*m), sigma(1, .01);
    for (int p=0;p<planes;++p)
        for (int a=0;a<m;++a)
            state[p*m+a] = std::sin(.17*(a+1)) + .2*std::cos(.1*(p+1)*(a+1));
    for (int a=0;a<m;++a) for(int s=0;s<9;++s)
        soa[s*m+a] = geo.dg_stencil[a*9+s];
    double *d_state,*d_soa,*d_sigma,*d_sqrtq,*d_weight;
    int* failure;
    unsigned int *relative,*iterations,*counts;
    auto upload=[](double** dst,const std::vector<double>& src) {
        FM_CUDA_CHECK(cudaMalloc(dst,src.size()*sizeof(double)));
        FM_CUDA_CHECK(cudaMemcpy(*dst,src.data(),src.size()*sizeof(double),cudaMemcpyHostToDevice));
    };
    upload(&d_state,state);upload(&d_soa,soa);upload(&d_sigma,sigma);
    upload(&d_sqrtq,geo.sqrt_q);upload(&d_weight,geo.weight);
    FM_CUDA_CHECK(cudaMalloc(&failure,sizeof(int)));
    FM_CUDA_CHECK(cudaMalloc(&relative,planes*sizeof(unsigned int)));
    FM_CUDA_CHECK(cudaMalloc(&iterations,planes*sizeof(unsigned int)));
    FM_CUDA_CHECK(cudaMalloc(&counts,6*planes*sizeof(unsigned int)));
    FM_CUDA_CHECK(cudaMemset(failure,0,sizeof(int)));
    FM_CUDA_CHECK(cudaMemset(relative,0,planes*sizeof(unsigned int)));
    FM_CUDA_CHECK(cudaMemset(iterations,0,planes*sizeof(unsigned int)));
    FM_CUDA_CHECK(cudaMemset(counts,0,6*planes*sizeof(unsigned int)));
    optimizedPcgKernel<<<planes,128,2*m*sizeof(double)>>>(
        d_state,d_sigma,d_soa,d_sqrtq,d_weight,n,n,planes,planes,.02,1.,200,1e-10,
        failure,relative,iterations,counts);
    FM_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> result(state.size());
    FM_CUDA_CHECK(cudaMemcpy(result.data(),d_state,result.size()*sizeof(double),cudaMemcpyDeviceToHost));
    double worst=0, max_output=0;
    size_t nonfinite=0;
    for(double value:result) {
        if(!std::isfinite(value)) ++nonfinite;
        else max_output=std::max(max_output,std::abs(value));
    }
    for(int p=0;p<planes;++p) {
        double b2=0,r2=0;
        for(int a=0;a<m;++a) {
            const int i=a%n,j=a/n;
            double old_dg=0,new_dg=0;
            for(int dj=-1;dj<=1;++dj)for(int di=-1;di<=1;++di) {
                if(i+di<0||i+di>=n||j+dj<0||j+dj>=n)continue;
                int other=(j+dj)*n+i+di;
                double v=geo.dg_stencil[a*9+(dj+1)*3+di+1];
                old_dg+=v*geo.sqrt_q[other]*state[p*m+other];
                new_dg+=v*geo.sqrt_q[other]*result[p*m+other];
            }
            double rhs=geo.weight[a]*geo.sqrt_q[a]*state[p*m+a]+.00005*old_dg;
            double residual=rhs-(geo.weight[a]*geo.sqrt_q[a]*result[p*m+a]-.00005*new_dg);
            b2+=rhs*rhs;r2+=residual*residual;
        }
        worst=std::max(worst,std::sqrt(r2/b2));
    }
    std::cout<<std::setprecision(17)<<"max_true_relative_residual="<<worst
             <<" max_abs_output="<<max_output<<" nonfinite="<<nonfinite<<"\n";
    cudaFree(d_state);cudaFree(d_soa);cudaFree(d_sigma);cudaFree(d_sqrtq);cudaFree(d_weight);
    cudaFree(failure);cudaFree(relative);cudaFree(iterations);cudaFree(counts);
    return nonfinite==0 && worst<1e-9?0:1;
}
