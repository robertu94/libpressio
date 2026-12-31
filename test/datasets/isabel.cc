// Adapted from tiny.cpp; see ../../docs/dataset-approximation-integration.md.
#include "generators.h"
#include <cmath>

namespace pressio_test_datasets {
float isabel_cloud(float x,float y,float z){
const float p[][8]={
{5.88,0.309,0.345,0.068,0.056,0.0406,0.0204,3.95},
{4.48,0.258,0.289,0.206,0.0817,0.0485,0.0829,1.79},
{50.4,-0.0452,0.921,0.478,0.00806,0.299,0.137,3.2},
{0.843,0.427,0.117,0.514,0.0995,0.0163,0.0547,4.14},
{0.456,0.376,0.56,0.0867,0.325,0.224,0.032,2.76},
{4.39,0.284,0.997,0.55,0.00301,0.222,0.0735,7.84},
{1.21,0.141,0.234,0.521,0.0764,0.128,0.0533,3.65},
{5.2,0.00227,0.706,0.539,0.16,0.00406,0.0671,-1.6},
{2.49,0.104,0.311,0.187,0.139,0.0557,0.0688,1.71}};
x/=500;y/=500;z/=100;float s=0;
for(auto &q:p){float a=x-q[1],b=y-q[2],c=cos(q[7]),d=sin(q[7]);
float u=(c*a+d*b)/q[4],v=(c*b-d*a)/q[5],w=(z-q[3])/q[6];
s+=q[0]*exp(-.5f*(u*u+v*v+w*w));}return s*1e-4f;}

} // namespace pressio_test_datasets
