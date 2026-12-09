#include "bench_common.hpp"
#include "source/src/spatial_transport.cu"
void testSpatial(){
for(int n:{11,21,41}){
 const int ny=14,nz=14,ng=8,m=n*n,nyz=225;const size_t count=static_cast<size_t>(ng)*nyz*m;
 DeviceArray<double> input(count),original(count),candidate(count),pred(count),flux(count),fluxpred(count),omega(2*m);
 std::vector<double> h(count),om(2*m);
 for(size_t i=0;i<count;++i)h[i]=std::sin(.034*(i/m))+.3*std::cos(.0023*i);
 input.copyFromHost(h.data(),count);
 for(int j=0;j<n;++j)for(int i=0;i<n;++i){om[2*(j*n+i)]=-1.+2.*(i+1)/(n+1);om[2*(j*n+i)+1]=-1.+2.*(j+1)/(n+1);}
 omega.copyFromHost(om.data(),om.size());
 double worst=0.,oldtotal=0.,newtotal=0.;
 for(int limiter=0;limiter<=6;++limiter)for(bool preserve:{false,true})for(bool zero:{false,true}){
 auto oldrun=[&]{
 benchCheck(cudaMemcpy(original.data(),input.data(),count*8,cudaMemcpyDeviceToDevice));
 spatialFluxDivergencePlaneKernel<<<ng*m,256>>>(original.data(),flux.data(),omega.data(),ny,nz,ng,m,8./14,8./14,zero,limiter,1.5);
 spatialPredictorKernel<<<(count+255)/256,256>>>(original.data(),flux.data(),pred.data(),.01,preserve,count);
 spatialFluxDivergencePlaneKernel<<<ng*m,256>>>(pred.data(),fluxpred.data(),omega.data(),ny,nz,ng,m,8./14,8./14,zero,limiter,1.5);
 spatialCorrectorKernel<<<(count+255)/256,256>>>(original.data(),flux.data(),fluxpred.data(),original.data(),.01,preserve,count);
 };
 auto newrun=[&]{
 benchCheck(cudaMemcpy(candidate.data(),input.data(),count*8,cudaMemcpyDeviceToDevice));
 coalescedSpatialPredictKernel<<<(count+255)/256,256>>>(candidate.data(),flux.data(),pred.data(),omega.data(),ny,nz,m,8./14,8./14,.01,zero,limiter,1.5,preserve,count);
 coalescedSpatialCorrectKernel<<<(count+255)/256,256>>>(candidate.data(),flux.data(),pred.data(),omega.data(),ny,nz,m,8./14,8./14,.01,zero,limiter,1.5,preserve,count);
 };
 oldtotal+=benchTime(oldrun);newtotal+=benchTime(newrun);
 worst=std::max(worst,benchDiff(original.data(),candidate.data(),count));
 }
 std::cout<<"SPATIAL n="<<n<<" cases=28 reference_ms="<<oldtotal/28<<" candidate_ms="<<newtotal/28<<" max_scaled_error="<<worst<<std::endl;
}
}
