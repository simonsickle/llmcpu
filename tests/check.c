#include "kernel.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static uint32_t state=123;
static float sample(void) {
    state=state*1664525u+1013904223u;
    return (state>>8)/8388608.f-1;
}

static void check_batch(Matrix *m,size_t n,size_t rows,float *y,uint8_t *scratch) {
    if (has_vnni()) {
        float *batch=malloc(4*n*sizeof(float)), *result=malloc(4*rows*sizeof(float));
        uint8_t *tmp=malloc(4*m->stride);
        for(size_t i=0;i<4*n;i++) batch[i]=sample()*(1+i/n);
        project_four(m,batch,result,tmp);
        for (int i=0;i<4;i++) {
            project(m,batch+i*n,y+1,scratch);
            if (memcmp(y+1,result+i*rows,rows*sizeof(float))) {
                fprintf(stderr,"Four-token mismatch\n"); exit(1);
            }
        }
        free(batch); free(result); free(tmp);
    }
}

// Reference operates directly on row-major floats, never on packed bytes.
static void check4(const float *w,const float *x,float *y,size_t rows,size_t n,
                   float sx,uint8_t *scratch) {
    Matrix m=pack(w,rows,n,Q4);
    project(&m,x,y+1,scratch);
    for(size_t r=0;r<rows;r++) {
        float total=0;
        for (size_t j=0;j<n;j+=32) {
            size_t end=n<j+32?n:j+32;
            float extreme=0;
            for(size_t i=j;i<end;i++)
                if (fabsf(w[r*n+i])>fabsf(extreme)) extreme=w[r*n+i];
            if (!extreme) continue;
            float scale=-extreme/8, xy=0, xx=0;
            for(size_t i=j;i<end;i++) {
                int q=lrintf(w[r*n+i]/scale);
                if(q>7) q=7;
                xy=fmaf(q,w[r*n+i],xy);
                xx+=q*q;
            }
            scale=xy/xx;
            int dot=0;
            for(size_t i=j;i<end;i++) {
                int q=lrintf(w[r*n+i]/scale);
                q=q>7?7:q< -8?-8:q;
                dot+=q*lrintf(x[i]/sx);
            }
            total=fmaf(dot,(float)(_Float16)scale,total);
        }
        if (y[r+1]!=total*sx || y[0]!=999 || y[rows+1]!=999) {
            fprintf(stderr,"Q4 mismatch %zux%zu row %zu: %g vs %g\n",rows,n,r,y[r+1],total*sx);
            exit(1);
        }
    }
    check_batch(&m,n,rows,y,scratch);
    release(&m);
}

static void check(size_t rows, size_t n, int pattern) {
    float *w=malloc(rows*n*4), *x=malloc(n*4), *y=malloc((rows+2)*4);
    uint8_t *scratch=malloc((n+7)&~(size_t)7);
    for (size_t i=0;i<rows*n;i++) w[i]=pattern==1?127:pattern==2?-127:sample();
    for (size_t i=0;i<n;i++) x[i]=pattern==1?127:pattern==2?-127:pattern==3?0:sample();
    memset(w,0,n*4);
    Matrix m=pack(w,rows,n,AUTO);
    y[0]=y[rows+1]=999;
    float maximum=0;
    for (size_t i=0;i<n;i++) maximum=fmaxf(maximum,fabsf(x[i]));
    float sx=maximum?maximum/127:1;
    Backend modes[]={PORTABLE,AVX2,VNNI};
    for (size_t i=0;i<sizeof modes/sizeof modes[0];i++) {
        Backend b=modes[i];
        if ((b==AVX2 && !has_avx2()) || (b==VNNI && !has_vnni())) continue;
        Matrix test=m; test.mode=b;
        project(&test,x,y+1,scratch);
        for (size_t r=0;r<rows;r++) {
            float peak=0;
            for (size_t i=0;i<n;i++) peak=fmaxf(peak,fabsf(w[r*n+i]));
            float sw=peak?peak/127:1;
            int64_t sum=0;
            for (size_t i=0;i<n;i++)
                sum+=lrintf(w[r*n+i]/sw)*lrintf(x[i]/sx);
            if (y[r+1]!=(float)sum*(sw*sx) || y[0]!=999 || y[rows+1]!=999) {
                fprintf(stderr,"Mismatch backend %d %zux%zu row %zu\n",b,rows,n,r);
                exit(1);
            }
        }
    }
    check_batch(&m,n,rows,y,scratch);
    if(has_vnni()) check4(w,x,y,rows,n,sx,scratch);
    release(&m); free(x); free(w); free(y); free(scratch);
}

int main(void) {
    size_t shapes[][2]={{1,1},{3,7},{63,8},{64,9},{65,255},{128,256},
                        {289,769},{1025,1023},{3,65536}};
    for (int threads=1;threads<=4;threads*=2) {
        omp_set_num_threads(threads);
        for (size_t i=0;i<sizeof shapes/sizeof shapes[0];i++)
            for(int p=0;p<4;p++) check(shapes[i][0],shapes[i][1],p);
    }
    printf("108 cases passed against independent references (%s)\n",
           has_vnni()?"portable, AVX2, VNNI and Q4":has_avx2()?"portable and AVX2":"portable only");
}
