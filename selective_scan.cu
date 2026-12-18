
#define R 16
extern "C" __global__ void forward_scan(
 const float* u, const float* dt, const float* a, const float* b, const float* c,
 float* states, float* y, int T, int I) {
 const int batch=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=I) return;
 float h[R]={0}, A[R];
 #pragma unroll
 for(int r=0;r<R;r++) A[r]=a[r*I+i];
 for(int t=0;t<T;t++){
   const int q=batch*T+t, j=q*I+i;
   const float d=dt[j], x=u[j];
   float z=0;
   #pragma unroll
   for(int r=0;r<R;r++){
     h[r]=expf(d*A[r])*h[r]+d*x*b[q*R+r];
     states[(q*R+r)*I+i]=h[r];
     z+=h[r]*c[q*R+r];
   }
   y[j]=z;
 }
}
extern "C" __global__ void backward_scan(
 const float* u, const float* dt, const float* a, const float* b, const float* c,
 const float* states, const float* grad, float* du, float* ddt, float* da,
 float* db, float* dc, int T, int I) {
 const int batch=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=I) return;
 float carry[R]={0}, dA[R]={0}, A[R];
 #pragma unroll
 for(int r=0;r<R;r++) A[r]=a[r*I+i];
 for(int t=T-1;t>=0;t--){
   const int q=batch*T+t,j=q*I+i;
   const float d=dt[j],x=u[j],g=grad[j];
   float dx=0,dd=0;
   #pragma unroll
   for(int r=0;r<R;r++){
     const int k=(q*R+r)*I+i;
     const float B=b[q*R+r], decay=expf(d*A[r]);
     const float previous=t>0?states[k-R*I]:0;
     const float dh=carry[r]+g*c[q*R+r], dp=dh*decay*previous;
     db[k]=dh*d*x;
     dc[k]=g*states[k];
     dx+=dh*d*B;
     dd+=dp*A[r]+dh*x*B;
     dA[r]+=dp*d;
     carry[r]=dh*decay;
   }
   du[j]=dx; ddt[j]=dd;
 }
 #pragma unroll
 for(int r=0;r<R;r++) da[(batch*R+r)*I+i]=dA[r];
}

