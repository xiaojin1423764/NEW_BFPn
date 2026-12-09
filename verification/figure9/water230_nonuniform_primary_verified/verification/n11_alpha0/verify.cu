
#include "/home/xiaojin/projects/github/new-bfpn/verification/figure9/water230_nonuniform_primary_verified/source/src/angle_diffusion.cu"
#include <fstream>
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void save(const char* name,const std::vector<double>& v){std::ofstream f(name,std::ios::binary);f.write((char*)v.data(),v.size()*sizeof(double));}

__global__ void probeGeometry(double* out,int m){
 int a=blockIdx.x*blockDim.x+threadIdx.x;if(a>=m)return;
 out[3*a]=projectedQ(a);out[3*a+1]=projectedSqrtQ(a);
 out[3*a+2]=projectedQMinusThreeHalves(a);
}

int main(){
 const int n=11,m=n*n,ng=5,nyz=3;double h=2./(n+1);
 auto geo=assembleFullMetricAngularGeometry(n,n,h,h);
 std::vector<double> sigma{.000069,.001,.02,.4,1.},input(ng*nyz*m),output(input.size());
 for(int g=0;g<ng;++g)for(int p=0;p<nyz;++p)for(int a=0;a<m;++a){
  double u=angleMeshNode(a%n+1,n,h),v=angleMeshNode(a/n+1,n,h);
  input[(g*nyz+p)*m+a]=p==0?(a==m/2?1./(h*h):0.):(p==1?exp(-100.*(u*u+v*v)):sin(.13*a));
 }
 double *state,*sig;ck(cudaMalloc(&state,input.size()*8));ck(cudaMalloc(&sig,ng*8));
 ck(cudaMemcpy(state,input.data(),input.size()*8,cudaMemcpyHostToDevice));ck(cudaMemcpy(sig,sigma.data(),ng*8,cudaMemcpyHostToDevice));
 AngleDiffusionSolver solver(n,n,nullptr);solver.setPcgParameters(1000,1e-11);
 solver.initializeDiffusionFactor(sig,h,h,.02,1.);solver.solveEq19(state,sig,nyz,ng,.02,1.);ck(cudaDeviceSynchronize());
 ck(cudaMemcpy(output.data(),state,output.size()*8,cudaMemcpyDeviceToHost));
 save("input.bin",input);save("output.bin",output);save("stencil.bin",geo.dg_stencil);save("sqrtq.bin",geo.sqrt_q);save("weight.bin",geo.weight);save("sigma.bin",sigma);

 double* geom;ck(cudaMalloc(&geom,3*m*sizeof(double)));
 probeGeometry<<<(m+255)/256,256>>>(geom,m);ck(cudaDeviceSynchronize());
 std::vector<double> geometry(3*m);ck(cudaMemcpy(geometry.data(),geom,3*m*8,cudaMemcpyDeviceToHost));
 save("device_geometry.bin",geometry);ck(cudaFree(geom));
 ck(cudaFree(state));ck(cudaFree(sig));
}
