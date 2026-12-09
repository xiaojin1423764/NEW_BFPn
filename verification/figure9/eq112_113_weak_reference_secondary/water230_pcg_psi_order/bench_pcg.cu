#include "source/src/angle_diffusion.cu"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <chrono>
#include <cstdlib>
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void save(const std::string& path,const std::vector<double>& v){std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(double));}
int main(int argc,char** argv){try{
 if(argc!=3) return 2;
 std::cout<<std::setprecision(12);
 const std::string dir=argv[1];const int repeats=std::atoi(argv[2]);
 for(int n:{11,21,41}){
  const int ng=500,nyz=8,m=n*n;const size_t count=static_cast<size_t>(ng)*nyz*m;
  const auto geo=assembleFullMetricAngularGeometry(n,n,2./(n+1),2./(n+1));
  std::vector<double> input(count),sigma(ng),actual(count),reference(count),soa(m*9);
  std::ifstream sigfile(dir+"/sigma.bin",std::ios::binary);sigfile.read(reinterpret_cast<char*>(sigma.data()),ng*8);
  for(int g=0;g<ng;++g)for(int yz=0;yz<nyz;++yz)for(int a=0;a<m;++a){
   double value=std::sin(.017*(a+1))+.3*std::cos(.023*(a+1)*(yz+1));
   if(yz==1)value=0.;if(yz==2)value*=1e-12;if(yz==3)value*=1e-100;
   input[(g*nyz+yz)*m+a]=value;
  }
  double *state,*sig;check(cudaMalloc(&state,count*8));check(cudaMalloc(&sig,ng*8));
  check(cudaMemcpy(sig,sigma.data(),ng*8,cudaMemcpyHostToDevice));
  for(int mode=0;mode<(n<=21?2:1);++mode){
   const bool old=mode==1;
   if(old)setenv("BFPN_PCG_REFERENCE","1",1);else unsetenv("BFPN_PCG_REFERENCE");
   AngleDiffusionSolver solver(n,n,nullptr);solver.initializeDiffusionFactor(sig,2./(n+1),2./(n+1),.02,1.);
   check(cudaMemcpy(state,input.data(),count*8,cudaMemcpyHostToDevice));
   solver.solveEq19(state,sig,nyz,ng,.02,1.);check(cudaDeviceSynchronize());
   check(cudaMemcpy((old?reference:actual).data(),state,count*8,cudaMemcpyDeviceToHost));
   cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));double ms=0.;
   for(int r=0;r<repeats;++r){
    check(cudaMemcpy(state,input.data(),count*8,cudaMemcpyHostToDevice));
    check(cudaEventRecord(a));solver.solveEq19(state,sig,nyz,ng,.02,1.);check(cudaEventRecord(b));check(cudaEventSynchronize(b));
    float elapsed;check(cudaEventElapsedTime(&elapsed,a,b));ms+=elapsed;
   }
   std::cout<<"PCG n="<<n<<" reference="<<old<<" ms="<<ms/repeats<<std::endl;
   cudaEventDestroy(a);cudaEventDestroy(b);
  }
  if(n<=21){double error=0.,scale=0.;for(size_t i=0;i<count;++i){error=std::max(error,std::abs(actual[i]-reference[i]));scale=std::max(scale,std::abs(reference[i]));}
   std::cout<<"EQUIVALENCE n="<<n<<" max_abs="<<error<<" scaled="<<error/scale<<std::endl;
   if(error>2e-9*scale)throw std::runtime_error("PCG equivalence failure");}
  save(dir+"/input"+std::to_string(n)+".bin",input);save(dir+"/output"+std::to_string(n)+".bin",actual);
  save(dir+"/stencil"+std::to_string(n)+".bin",geo.dg_stencil);save(dir+"/sqrtq"+std::to_string(n)+".bin",geo.sqrt_q);save(dir+"/weight"+std::to_string(n)+".bin",geo.weight);
  cudaFree(state);cudaFree(sig);
 }
 unsetenv("BFPN_PCG_REFERENCE");return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
