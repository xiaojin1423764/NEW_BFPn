import json, subprocess, sys
from pathlib import Path
sys.path.insert(0,str(Path('verification/figure9').resolve()))
from verify_stopping_derivative import function
root=Path('verification/figure9/water230_S_inv_mu_test')
text=(root/'source/src/bfpm_solver.cu').read_text()
op=function(text,'__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(').replace('__device__ __forceinline__','inline')
harness=r'''
#include <algorithm>
#include <cmath>
#include <iostream>
using std::max;
namespace Numerics {constexpr double EPSILON=1e-30;}
struct EnergyVec2 {double x,y;};
OPERATOR
int main(){
 double worst=0; int count=0;
 for(double scale:{1.,1.05,1.3,1.7})for(bool incT:{false,true})for(bool loss:{false,true}){
  constexpr int ng=7;double s[ng+1],ss[ng+1],t[2*ng+1],sig[ng];
  for(int g=0;g<=ng;g++){s[g]=2.+.3*g;ss[g]=scale*s[g];}
  for(int g=0;g<2*ng+1;g++)t[g]=.02+.005*g;
  for(int g=0;g<ng;g++)sig[g]=.01*g;
  for(int g=0;g<ng;g++){
   EnergyVec2 lo{.4,-.02},cur{.8,.13},hi{.9,-.1};
   auto actual=applyStrictEnergyOperator(g,ng,lo,cur,hi,s,sig,t,.518,1.3,false,incT,loss,false,scale,scale);
   auto ref=applyStrictEnergyOperator(g,ng,lo,cur,hi,ss,sig,t,.518,1.3,false,incT,loss,false,scale);
   worst=std::max(worst,std::abs(actual.x-ref.x));worst=std::max(worst,std::abs(actual.y-ref.y));++count;
  }
 }
 std::cout<<"{\"cases\":"<<count<<",\"max_absolute_error\":"<<worst<<"}\n";
 return worst>1e-12;
}
'''.replace('OPERATOR',op)
p=root/'validation/extracted_extra_S_operator.cpp';p.write_text(harness)
subprocess.run(['g++','-O2','-std=c++17',str(p),'-o',str(p.with_suffix(''))],check=True)
r=subprocess.run([str(p.with_suffix(''))],check=True,capture_output=True,text=True)
(root/'validation/extracted_extra_S_operator.json').write_text(r.stdout)
print(r.stdout)
