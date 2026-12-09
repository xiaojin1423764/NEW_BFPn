
#include "conditional_angle_probability.hpp"
#include <iostream>
#include <iomanip>
int main(int argc,char**argv){
 int n=std::atoi(argv[1]),g=std::atoi(argv[2]),naz=std::atoi(argv[3]);
 double u=std::atof(argv[4]),v=std::atof(argv[5]);
 auto rays=conditional_angle::load(argv[6],500);
 std::vector<double> x(n+2);
 for(int i=0;i<n+2;++i)x[i]=std::sinh(3*(-1.+2.*i/(n+1.)))/std::sinh(3.);
 auto row=conditional_angle::project(x,x,u,v,rays[g],naz);
 std::cout<<std::setprecision(17)<<row.retained<<' '<<row.dropped_mass<<' '
 <<row.dropped_m2<<' '<<row.dropped_m4<<' '<<row.m2<<' '<<row.m4<<'\n';
 for(double p:row.p)std::cout<<p<<'\n';
}
