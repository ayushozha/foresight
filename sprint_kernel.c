#include <math.h>
#include <stddef.h>

// Input: current xy, two consecutive stabilized displacements, camera displacement.
// Each row holds one horizon's 11 pairs of learned weights followed by camera gain.
void project(const double *w,const double *in,double *out,size_t horizons) {
    const double ux=in[4], uy=in[5], vx=.5*(in[2]+ux), vy=.5*(in[3]+uy);
    const double norm=sqrt(vx*vx+vy*vy);
    const double speed=fmin(norm/12,2);
    const double dx=ux-vx,dy=uy-vy;
    const double turn=fmin(sqrt(dx*dx+dy*dy)/(1+norm),1);
    const double features[]={1,vx,vy,ux,uy,vx*speed,vy*speed,vx*turn,vy*turn,speed,turn};
    for(size_t h=0;h<horizons;++h,w+=23) {
        double x=in[0]+w[22]*in[6], y=in[1]+w[22]*in[7];
        for(int i=0;i<11;++i){
            x+=w[2*i]*features[i];
            y+=w[2*i+1]*features[i];
        }
        out[2*h]=x;out[2*h+1]=y;
    }
}
