#include "bench_common.hpp"
#include "source/src/bfpm_solver.cu"
void testSpatial();

void testSource(){
for(int n:{11,21,41}){
 const int ng=500,m=n*n,lanes=8*m;const size_t count=static_cast<size_t>(ng)*lanes;
 uploadProjectedAngularGeometry(n,n,2./(n+1),2./(n+1));
 DeviceArray<double> a(count),b(count),c(count),d(count),af(count),bf(count),old(count),opt(count);
 std::vector<double> h(count);for(size_t i=0;i<count;++i)h[i]=sin(.0001*i)+.3;
 a.copyFromHost(h.data(),count);for(auto&v:h)v*=.8;b.copyFromHost(h.data(),count);
 for(size_t i=0;i<count;++i)h[i]=.3*cos(.0023*i);c.copyFromHost(h.data(),count);
 for(auto&v:h)v*=.7;d.copyFromHost(h.data(),count);
 std::vector<int>vp(ng*(m+1)),vi,ep(ng+1),ei,tp(9),ti;
 std::vector<double>vv,k1(ng*ng),k2(ng*ng);
 for(int g=0;g<ng;++g){
  for(int j=0;j<m;++j){vp[g*(m+1)+j]=vi.size();for(int t=-1;t<=1;++t){vi.push_back((j+t+m)%m);vv.push_back(t==0?.6:.2);}}
  vp[g*(m+1)+m]=vi.size();
  ep[g]=ei.size();for(int in=g;in<ng;++in){ei.push_back(in);k1[g*ng+in]=.002*exp(-.01*(in-g));k2[g*ng+in]=.0003*sin(.23*in)*exp(-.01*(in-g));}
 }
 ep[ng]=ei.size();
 for(int tile=0;tile<8;++tile){tp[tile]=ti.size();for(int g=64*tile;g<ng;++g)ti.push_back(g);}tp[8]=ti.size();
 DeviceArray<int>vptr(vp.size()),vind(vi.size()),eptr(ep.size()),eind(ei.size()),tptr(tp.size()),tind(ti.size());
 DeviceArray<double>val(vv.size()),ke1(k1.size()),ke2(k2.size());
 vptr.copyFromHost(vp.data(),vp.size());vind.copyFromHost(vi.data(),vi.size());val.copyFromHost(vv.data(),vv.size());
 eptr.copyFromHost(ep.data(),ep.size());eind.copyFromHost(ei.data(),ei.size());tptr.copyFromHost(tp.data(),tp.size());tind.copyFromHost(ti.data(),ti.size());
 ke1.copyFromHost(k1.data(),k1.size());ke2.copyFromHost(k2.data(),k2.size());
 for(bool legacy:{false,true}){
 auto reference=[&]{projectedSecondarySourceCenteredQ1Kernel<64><<<dim3((lanes+255)/256,8),256>>>(a.data(),b.data(),c.data(),d.data(),old.data(),ke1.data(),ke2.data(),vptr.data(),vind.data(),val.data(),tptr.data(),tind.data(),ng,ng,lanes,0,m,.518,legacy);};
 auto candidate=[&]{
 separatedSourceAngularKernel<<<(count+255)/256,256>>>(a.data(),b.data(),c.data(),d.data(),af.data(),bf.data(),vptr.data(),vind.data(),val.data(),ng,lanes,m);
 separatedSourceEnergyKernel<<<(count+255)/256,256>>>(af.data(),bf.data(),opt.data(),ke1.data(),ke2.data(),eptr.data(),eind.data(),ng,lanes,.518,legacy);
 };
 double oldms=benchTime(reference),newms=benchTime(candidate),err=benchDiff(old.data(),opt.data(),count);
 std::cout<<"SOURCE n="<<n<<" legacy="<<legacy<<" reference_ms="<<oldms<<" candidate_ms="<<newms<<" max_scaled_error="<<err<<std::endl;
 }
}
}
int main(){try{
std::cout<<std::setprecision(12);
for(int n:{11,21,41}) {
 const int ng=500,m=n*n,lanes=8*m;const size_t count=static_cast<size_t>(ng)*lanes;
 uploadProjectedAngularGeometry(n,n,2./(n+1),2./(n+1));
 DeviceArray<double> input(count),slope(count),oldx(count),oldy(count),newx(count),newy(count),source(count);
 DeviceArray<double> oldfac(20*ng*m),newfac(20*ng*m),stop(ng+1),sig(ng),diff(2*ng+1);
 std::vector<double>h(count);
 for(size_t i=0;i<count;++i)h[i]=.2+std::sin(.001*i)+.1*std::cos(.13*(i%lanes));input.copyFromHost(h.data(),count);
 for(size_t i=0;i<count;++i)h[i]=.1*std::sin(.023*i);slope.copyFromHost(h.data(),count);
 for(size_t i=0;i<count;++i)h[i]=.02*(1.+std::cos(.034*i));source.copyFromHost(h.data(),count);
 std::vector<double>ss(ng+1),sc(ng),tt(2*ng+1);
 for(int g=0;g<=ng;++g)ss[g]=1.+80./(g+4.);
 for(int g=0;g<ng;++g)sc[g]=.02+.01*std::sin(.02*g);
 for(int g=0;g<=2*ng;++g)tt[g]=.0002+.00001*g;
 stop.copyFromHost(ss.data(),ss.size());sig.copyFromHost(sc.data(),sc.size());diff.copyFromHost(tt.data(),tt.size());
 double worst=0.;
 for(int mode=0;mode<4;++mode){
 double dt=mode&1?.02:.01;bool penalty=mode&1,noflux=mode&2,secondary=mode&2;
 factorStrictStreamingEnergyKernel<<<m,1>>>(oldfac.data(),stop.data(),sig.data(),diff.data(),ng,dt,.518,1.,penalty,noflux,m);
 factorCoalescedEnergyKernel<<<(m+127)/128,128>>>(newfac.data(),stop.data(),sig.data(),diff.data(),ng,dt,.518,1.,penalty,noflux,m);
 auto original=[&]{strictStreamingEnergyDgCnKernel<<<(lanes+255)/256,256>>>(input.data(),slope.data(),oldx.data(),oldy.data(),source.data(),secondary?source.data():nullptr,oldfac.data(),ng,lanes,dt,secondary,m);};
 auto candidate=[&]{coalescedEnergyDgCnKernel<<<(lanes+255)/256,256>>>(input.data(),slope.data(),newx.data(),newy.data(),source.data(),secondary?source.data():nullptr,newfac.data(),ng,lanes,dt,secondary,m);};
 double oldms=benchTime(original),newms=benchTime(candidate);
 worst=std::max({worst,benchDiff(oldx.data(),newx.data(),count),benchDiff(oldy.data(),newy.data(),count)});
 std::cout<<"ENERGY n="<<n<<" mode="<<mode<<" reference_ms="<<oldms<<" candidate_ms="<<newms<<" max_scaled_error="<<worst<<std::endl;
 }
}
testSpatial();testSource();return 0;}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
