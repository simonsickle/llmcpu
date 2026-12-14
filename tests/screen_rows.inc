#include "screen_rows.hpp"

static void check_screen_lists(bool bench) {
    using llmcpu::ScreenRows;
    std::mt19937 rng(61037);
    int runs = 0;
    for (int n : {8,24,136,1024,248320}) {
        std::vector<float> coarse(n+2), radii(4*n+2), out(n+2), ref(n+2);
        std::vector<int32_t> list(ScreenRows::offset+n+2,-411);
        auto * y=coarse.data()+1, *r=radii.data()+1;
        const float meta[] = {1,2.5741f,3.37419f,1.1234f,.19301f};
        const float threshold = 3.145f;
        for (int i=0; i<4*n; ++i) r[i]=float(rng()%2000)*.00102f;
        for (int trial=0; trial<(n==8 ? 256 : n==248320 ? 8 : 47); ++trial) {
            int kept=0;
            for (int i=0; i<n; ++i) {
                float a=r[4*i]*meta[1], b=r[4*i+1]*meta[2];
                volatile float c=r[4*i+2]*meta[3], d=r[4*i+3]*meta[4];
                const float bound=std::min(std::min(a,b),c+d);
                y[i]=float(int(rng()%1800)-300)*.003f;
                if (n==8) y[i]=trial&(1<<i) ? 100.f : -100.f;
                else if (trial==0 || trial==1) y[i]=trial ? -100.f : 100.f;
                else if (trial==2) y[i]=i==n-1 ? 100.f : -100.f;
                else if (trial==3) y[i]=i<n/8 ? 100.f : -100.f;
                else if (trial==4) y[i]=threshold-bound;
                else if (trial==5 && i<3) y[i]=i==0 ? NAN : i==1 ? -INFINITY : INFINITY;
                const float upper=y[i]+bound;
                const bool keep=!(upper<threshold && std::isfinite(upper));
                kept += int(keep);
                ref[1+i]=keep ? float(i+7) : -INFINITY;
            }
            for (int producers : {1,3,8,24}) {
                const int consumers=producers==1 ? 11 : producers==8 ? 8 : 3;
                std::fill(out.begin(),out.end(),0.f);
                for (int j=producers-1; j>=0; --j)
                    ScreenRows::select(list.data()+1,n,y,r,meta,threshold,j,producers);
                int seen=0;
                for (int j=consumers-1; j>=0; --j) {
                    int calls=0;
                    ScreenRows::refine(list.data()+1,n,out.data()+1,j,consumers,[&](int i) {
                        if (i<0 || i>=n || out[i+1]!=-INFINITY) std::exit(2);
                        ++calls;
                        return float(i+7);
                    });
                    if (calls!=(j+1)*kept/consumers-j*kept/consumers) std::exit(2);
                    seen+=calls;
                }
                if (list.front()!=-411 || list.back()!=-411 || seen!=kept || out!=ref) {
                    std::fprintf(stderr,"Compaction mismatch n=%d trial=%d producers=%d kept=%d/%d\n",
                                 n,trial,producers,seen,kept);
                    std::exit(2);
                }
                ++runs;
            }
        }
        ScreenRows::select(list.data(),n,y,r,meta,-INFINITY,0,1);
        if (list[0]) std::exit(2);
        if (!bench || n<200000) continue;
        // Compare the mask, scatter and balanced work partition only.
        // Real inference includes a dot product per survivor.
        auto scalar=[&] {
            for (int i=0; i<n; ++i) {
                const float bound=std::min(std::min(r[i*4]*meta[1],r[i*4+1]*meta[2]),
                                           r[i*4+2]*meta[3]+r[i*4+3]*meta[4]);
                const float upper=y[i]+bound;
                ref[1+i]=(upper<threshold && std::isfinite(upper)) ? -INFINITY : float(i+7);
            }
        };
        auto packed=[&] {
            ScreenRows::select(list.data(),n,y,r,meta,threshold,0,1);
            ScreenRows::refine(list.data(),n,out.data()+1,0,1,[](int i) {return float(i+7);});
        };
        const int reps=128;
        const double a=time_it(scalar,reps), b=time_it(packed,reps);
        if (ref!=out) std::exit(2);
        std::printf("Vocabulary filter %d rows, %.3f -> %.3f us, %.2fx\n",
                    n,a*1000/reps,b*1000/reps,a/b);
    }
    std::printf("Vocabulary compaction matched %d masks and worker partitions.\n",runs);
}
