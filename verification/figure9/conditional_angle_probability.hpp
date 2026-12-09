#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>

// A radial Gamma(theta) law and uniform azimuth, rotated about incoming
// direction. Project probability (not a coordinate density) onto Q1 nodes.
// Boundary-node probabilities are excluded; normalize on represented interior
// exactly as a conditional-domain kernel. Retained probability is audited.
namespace conditional_angle {
struct Ray { double c, s, weight; };
struct Row {
    std::vector<double> p;
    double retained=0, dropped_mass=0, dropped_m2=0, dropped_m4=0;
    double m2=0, m4=0;
};
inline std::vector<std::vector<Ray>> load(const char* path, int ng) {
    std::ifstream f(path);
    int groups=0, count=0;
    if (!(f>>groups>>count) || groups!=ng || count<1)
        throw std::runtime_error("Bad radial Gamma quadrature header");
    std::vector<std::vector<Ray>> result(ng);
    for(int g=0;g<ng;++g) for(int r=0;r<count;++r) {
        double angle,w;
        if(!(f>>angle>>w) || w<0 || angle<0 || angle>3.141592653589793)
            throw std::runtime_error("Bad radial Gamma quadrature record");
        if(w>0)result[g].push_back({std::cos(angle),std::sin(angle),w});
    }
    return result;
}
inline Row project(const std::vector<double>& un, const std::vector<double>& vn,
                   double u, double v,const std::vector<Ray>& rays,
                   int naz=128,double tolerance=1e-7) {
    if(naz<8 || tolerance<0 || tolerance>=1)throw std::runtime_error("Invalid angular projection controls");
    const int nu=un.size()-2,nv=vn.size()-2, na=nu*nv;
    Row out;out.p.assign(na,0.);
    const double inv=1/std::sqrt(1+u*u+v*v);
    const std::array<double,3> d{u*inv,v*inv,inv};
    const double invx=1/std::sqrt(1+u*u);
    const std::array<double,3> e{invx,0,-u*invx};
    const std::array<double,3> t{d[1]*e[2],d[2]*e[0]-d[0]*e[2],-d[1]*e[0]};
    for(int j=0;j<naz;++j) {
        const double phi=2*3.141592653589793*(j+.5)/naz;
        const double cp=std::cos(phi),sp=std::sin(phi);
        const std::array<double,3> tangent{cp*e[0]+sp*t[0],cp*e[1]+sp*t[1],cp*e[2]+sp*t[2]};
        for(const auto& r:rays) {
            const double z=r.c*d[2]+r.s*tangent[2];
            if(z<=0)continue;
            const double x=(r.c*d[0]+r.s*tangent[0])/z;
            const double y=(r.c*d[1]+r.s*tangent[1])/z;
            if(x<=un.front()||x>=un.back()||y<=vn.front()||y>=vn.back())continue;
            const int ix=std::upper_bound(un.begin(),un.end(),x)-un.begin()-1;
            const int iy=std::upper_bound(vn.begin(),vn.end(),y)-vn.begin()-1;
            const double a=(x-un[ix])/(un[ix+1]-un[ix]),b=(y-vn[iy])/(vn[iy+1]-vn[iy]);
            for(int ky=0;ky<2;++ky)for(int kx=0;kx<2;++kx) {
                int i=ix+kx-1,k=iy+ky-1;
                if(i>=0&&i<nu&&k>=0&&k<nv)
                    out.p[k*nu+i]+=r.weight/naz*(kx?a:1-a)*(ky?b:1-b);
            }
        }
    }
    for(double p:out.p)out.retained+=p;
    if(out.retained<=1e-30)throw std::runtime_error("Angular quadrature has no represented probability");
    std::vector<double> angle2(na);
    std::vector<int> active;
    for(int k=0;k<nv;++k)for(int i=0;i<nu;++i) {
        const int a=k*nu+i;
        const double x=un[i+1],y=vn[k+1];
        double cosine=(d[0]*x+d[1]*y+d[2])/std::sqrt(1+x*x+y*y);
        const double theta=std::acos(std::max(-1.,std::min(1.,cosine)))*180/3.141592653589793;
        angle2[a]=theta*theta;out.p[a]/=out.retained;
        out.m2+=out.p[a]*angle2[a];out.m4+=out.p[a]*angle2[a]*angle2[a];
        if(out.p[a]>0)active.push_back(a);
    }
    std::sort(active.begin(),active.end(),[&](int a,int b){return out.p[a]<out.p[b];});
    for(int a:active) {
        const double p=out.p[a],m2=p*angle2[a],m4=m2*angle2[a];
        if(out.dropped_mass+p>tolerance ||
           out.dropped_m2+m2>tolerance*out.m2 ||
           out.dropped_m4+m4>tolerance*out.m4)continue;
        out.dropped_mass+=p;out.dropped_m2+=m2;out.dropped_m4+=m4;out.p[a]=0;
    }
    for(double& p:out.p)p/=1-out.dropped_mass;
    return out;
}
}
