// Single-thread microbenchmark. All paths include input quantization if needed.
// FP32 is an OpenMP SIMD dot. The portable C backend uses the same INT8 layout.
#include "kernel.h"
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static int compare(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}

static void measure(size_t rows,size_t cols) {
    float *x=malloc(cols*4), *w=malloc(rows*cols*4), *y=malloc(rows*4);
    uint8_t *scratch=malloc(cols+7);
    for(size_t i=0;i<rows*cols;i++) w[i]=(float)rand()/RAND_MAX-0.5f;
    for(size_t i=0;i<cols;i++) x[i]=(float)rand()/RAND_MAX-0.5f;
    Backend modes[]={FP32,PORTABLE,VNNI,Q4};
    const char *names[]={"fp32","portable8","vnni8","q4"};
    for(int b=0;b<(has_vnni()?4:2);b++) {
        Matrix m=pack(w,rows,cols,modes[b]);
        double samples[7];
        size_t count=1;
        double elapsed;
        do {
            double start=omp_get_wtime();
            for (size_t i=0;i<count;i++) project(&m,x,y,scratch);
            elapsed=omp_get_wtime()-start;
            if (elapsed>=0.01) break;
            count*=2;
        } while(1);
        for(int s=0;s<7;s++) {
            double start=omp_get_wtime();
            for (size_t i=0;i<count;i++) project(&m,x,y,scratch);
            samples[s]=(omp_get_wtime()-start)/count;
        }
        qsort(samples,7,sizeof(double),compare);
        printf("%zux%zu,%s,%.3f,%.3f,%.6g\n",rows,cols,names[b],samples[3]*1e6,
               rows*cols*1e-9/samples[3],y[0]);
        release(&m);
    }
    free(scratch); free(w); free(y); free(x);
}

int main(void) {
    omp_set_num_threads(1);
    puts("shape,backend,median_us,GMAC_per_s,first_value");
    measure(768,768);
    measure(5632,2048);
    measure(32000,2048);
}
