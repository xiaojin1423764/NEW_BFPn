
#include "../source/src/angle_diffusion.cu"
#define AngleDiffusionSolver PredecessorAngleDiffusionSolver
#include "/home/xiaojin/projects/github/BFPn_GPU/src/angle_diffusion.cu"
#undef AngleDiffusionSolver
#include <fstream>
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void save(const std::string& s,const std::vector<double>& v){std::ofstream f(s,std::ios::binary);f.write((char*)v.data(),v.size()*sizeof(double));if(!f)throw std::runtime_error("write failed");}
int main(int argc,char** argv){
 if(argc!=2)return 2;int n=std::atoi(argv[1]),m=n*n,ng=5,nyz=3;
 double du=1.6/(n+1),dv=2.0/(n+1),dt=.02,rho=1.757;
 std::vector<double> sigma{.000069,.001,.02,.4,1.},input(ng*nyz*m),actual(input.size()),old(input.size());
 for(int g=0;g<ng;++g)for(int p=0;p<nyz;++p)for(int a=0;a<m;++a){
  double u=-.8+(a%n+1)*du,v=-1.+(a/n+1)*dv;
  input[(g*nyz+p)*m+a]=p==0?(a==m/2?1./(du*dv):0.):(p==1?exp(-70*(u*u+v*v)):sin(.13*a+.17*g)-.2*cos(.05*a));
 }
 double *state,*sig;ck(cudaMalloc(&state,input.size()*8));ck(cudaMalloc(&sig,ng*8));
 ck(cudaMemcpy(sig,sigma.data(),ng*8,cudaMemcpyHostToDevice));
 AngleDiffusionSolver pcg(n,n,nullptr);pcg.setPcgParameters(1000,1e-12);
 pcg.initializeDiffusionFactor(sig,du,dv,dt,rho);
 PredecessorAngleDiffusionSolver dst(n,n,nullptr);dst.initializeDiffusionFactor(sig,du,dv,dt,rho);
 for(int steps: {1,25}){
  ck(cudaMemcpy(state,input.data(),input.size()*8,cudaMemcpyHostToDevice));
  for(int i=0;i<steps;++i)pcg.solveEq19(state,sig,nyz,ng,dt,rho);
  ck(cudaDeviceSynchronize());ck(cudaMemcpy(actual.data(),state,actual.size()*8,cudaMemcpyDeviceToHost));
  save("pcg_"+std::to_string(steps)+".bin",actual);
  ck(cudaMemcpy(state,input.data(),input.size()*8,cudaMemcpyHostToDevice));
  for(int i=0;i<steps;++i)dst.solveEq19(state,sig,nyz,ng,dt,rho);
  ck(cudaDeviceSynchronize());ck(cudaMemcpy(old.data(),state,old.size()*8,cudaMemcpyDeviceToHost));
  save("dst_"+std::to_string(steps)+".bin",old);
 }
 save("input.bin",input);save("sigma.bin",sigma);ck(cudaFree(state));ck(cudaFree(sig));
}
