// One-time optimizer for the two- and three-bit vocabulary estimates.
// The estimate has no authority to select a token. The Python packer bounds
// the error of the actual stored codes and FP16 scales independently.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
constexpr int rank = 8, group = 32;
constexpr double lambda = 15;
struct column {
    float v[rank], d, inv;
};
static_assert(sizeof(column)==40);
using vec = std::array<double,rank>;

extern "C" {
bool llmcpu_use_f32();
void llmcpu_fit_blocks(int groups, float * codes, const float * w, const float * importance, float * s);
void llmcpu_fit_codes(int groups, float * codes, const float * wd, const column * cols,
                      const float * s, const float * p);
void llmcpu_fit_lattice_codes(int groups, float * codes, const float * wd, const column * cols,
                              const float * s, const float * p);
void llmcpu_fit_affine_codes(int groups, float * codes, const float * wd, const column * cols,
                      const float * s, const float * p);
}

// Cholesky solve for I/lambda + A A'. A has one column per block.
// Even a zero row or eight coincident directions give a positive system.
vec solve(const std::vector<vec> & a, vec p) {
    vec l[rank]{};
    for (const vec & v : a)
        for (int i=0; i<rank; ++i)
            for (int j=0; j<=i; ++j) l[i][j] += v[i]*v[j];
    for (int i=0; i<rank; ++i) {
        l[i][i] += 1/lambda;
        for (int j=0; j<=i; ++j) {
            double z = l[i][j];
            for (int k=0; k<j; ++k) z -= l[i][k]*l[j][k];
            if (i==j) l[i][i] = std::sqrt(z);
            else l[i][j] = z/l[j][j];
        }
        for (int j=0; j<i; ++j) p[i] -= l[i][j]*p[j];
        p[i] /= l[i][i];
    }
    for (int i=rank-1; i>=0; --i) {
        for (int j=i+1; j<rank; ++j) p[i] -= l[j][i]*p[j];
        p[i] /= l[i][i];
    }
    return p;
}

// Fit an affine four-level lattice. Fix the integer labels while
// solving the weighted straight line. Then round the implied zero to
// one of sixteen positions and refit the scale without a free offset.
// Ties stay on the earlier start. Final intervals are computed from
// the values encoded in the file, including the scale's low nibble.
static void affine_blocks(int count, float * q, const float * w, const float * d2, float * scales) {
    for (int g=0; g<count; ++g, q+=group, w+=group, d2+=group) {
        double sum=0, mean=0;
        float peak=0;
        for (int i=0; i<group; ++i) {
            sum+=d2[i];
            mean+=double(w[i])*d2[i];
            if (std::abs(w[i])>std::abs(peak)) peak=-w[i];
        }
        mean/=sum;
        double best=-1;
        for (double start : {.30,.39,.47,.57,.69}) {
            float code[group]{};
            double a=peak*start, b=1.5;
            for (int pass=0; pass<4; ++pass) {
                double x=0, xx=0, xy=0;
                const double inv=a ? 1/a : 0;
                for (int i=0; i<group; ++i) {
                    const double c=std::clamp(std::nearbyint(w[i]*inv+b),0.,3.);
                    code[i]=float(c);
                    const double u=d2[i]*c;
                    x+=u;
                    xx+=u*c;
                    xy+=u*w[i];
                }
                const double var=xx-x*x/sum;
                // A collapsed code has no unique slope or intercept.
                // Give it a nonzero basis column so the next solve can
                // still represent its mean, including constant rows.
                if (var<=1e-10) {
                    std::fill_n(code,group,0.f);
                    b=1.;
                    break;
                }
                a=(xy-x*mean)/var;
                b=a ? std::clamp(std::nearbyint(16*(x/sum-mean/a)),16.,31.)/16 : 1.;
            }
            double dot=0, norm=0;
            for (int i=0; i<group; ++i) {
                code[i]=16*(code[i]-float(b));
                const double v=double(code[i])*d2[i];
                dot+=v*w[i];
                norm+=v*code[i];
            }
            const double scale=norm ? dot/norm : 0;
            if (scale*dot>best) {
                best=scale*dot;
                scales[g]=float(scale);
                std::copy_n(code,group,q);
            }
        }
    }
}

// A union of two grids per octet. Try both parities at the current
// scale, choose by weighted squared error, then update one slope for the
// whole 32-value block. Every coefficient has magnitude at least four,
// including on a zero row, so the least-squares denominator is positive.
static void lattice_blocks(int count, float * q, const float * w, const float * d2, float * scales) {
    for (int g=0; g<count; ++g, q+=group, w+=group, d2+=group) {
        float peak=0;
        for (int i=0;i<group;++i) peak=std::max(peak,std::abs(w[i]));
        double best=-1;
        for (double start : {.55,.72,.87,1.,1.17}) {
            double slope=peak*start/28.;
            float code[group];
            for (int pass=0;pass<5;++pass) {
                const double inv=slope ? 1./slope : 0.;
                double dot=0,norm=0;
                for (int base=0;base<group;base+=8) {
                    float either[2][8];
                    double score[2]{};
                    for (int j=0;j<8;++j) {
                        const int i=base+j;
                        const double v=w[i]*inv;
                        for (int t=0;t<2;++t) {
                            const int b=28-8*t;
                            const double c=16*std::clamp(std::nearbyint((v+b)/16),0.,3.)-b;
                            either[t][j]=float(c);
                            const double e=w[i]-slope*c;
                            score[t]+=d2[i]*e*e;
                        }
                    }
                    const auto * selected=either[score[1]<score[0]];
                    for (int j=0;j<8;++j) {
                        const int i=base+j;
                        code[i]=selected[j];
                        const double v=double(code[i])*d2[i];
                        dot+=v*w[i];
                        norm+=v*code[i];
                    }
                }
                slope=dot/norm;
                if (slope*dot>best) {
                    best=slope*dot;
                    scales[g]=float(slope);
                    std::copy_n(code,group,q);
                }
            }
        }
    }
}

struct optimizer {
    int k, count;
    std::vector<float> q, wd;
    std::vector<vec> a;
    std::vector<double> norm, dot;

    explicit optimizer(int width) : k(width), count(k/group), q(k), wd(k), a(count), norm(count), dot(count) {}

    bool fit(const float * w, const column * cols, const float * importance, int8_t * out, float * s, bool affine, bool lattice) {
        vec vw{};
        for (int i=0; i<k; ++i) {
            if (!(std::abs(w[i])<=0x1p32f)) return false;
            wd[i]=w[i]*cols[i].d;
            for (int j=0; j<rank; ++j) vw[j]+=double(wd[i])*cols[i].v[j];
        }
        (lattice ? lattice_blocks : affine ? affine_blocks : llmcpu_fit_blocks)(count,q.data(),w,importance,s);
        float p[rank];
        for (int pass=0; pass<=3; ++pass) {
            if (pass) (lattice ? llmcpu_fit_lattice_codes : affine ? llmcpu_fit_affine_codes : llmcpu_fit_codes)(count,q.data(),wd.data(),cols,s,p);
            // Minimize ||e||^2 + lambda ||V e||^2, e = D (w - s q).
            // The disjoint group columns B = D q / ||D q|| are orthonormal
            // wherever nonzero. First solve ordinary least squares. For
            // A=V B, the remaining change in normalized scales is
            // A' (I/lambda + A A')^-1 V e. No width-by-width matrix.
            vec residual=vw;
            for (int g=0; g<count; ++g) {
                double num=0, den=0;
                vec v{};
                for (int i=g*group; i<(g+1)*group; ++i) {
                    const double b=double(q[i])*cols[i].d;
                    num+=wd[i]*b;
                    den+=b*b;
                    for (int j=0; j<rank; ++j) v[j]+=cols[i].v[j]*b;
                }
                norm[g]=den ? std::sqrt(den) : 1.;
                dot[g]=num/norm[g];
                for (int j=0; j<rank; ++j) {
                    a[g][j]=v[j]/norm[g];
                    residual[j]-=a[g][j]*dot[g];
                }
            }
            const vec h=solve(a,residual);
            residual=vw;
            for (int g=0; g<count; ++g) {
                double y=dot[g];
                for (int j=0; j<rank; ++j) y+=a[g][j]*h[j];
                s[g]=float(y/norm[g]);
                for (int j=0; j<rank; ++j) residual[j]-=a[g][j]*s[g]*norm[g];
            }
            for (int j=0; j<rank; ++j) p[j]=float(residual[j]);
        }
        for (int i=0; i<k; ++i) {
            if (!(q[i]>= (affine ? -31 : -4) && q[i]<= (affine ? 32 : 3) && q[i]==std::trunc(q[i])))
                return false;
            if (affine && int(q[i]-q[i-i%(lattice ? 8 : group)])%16) return false;
            if (lattice && (int(q[i])+28)%8) return false;
            out[i]=int8_t(q[i]);
        }
        return std::all_of(s,s+count,[](float x){return std::isfinite(x);});
    }
};

template<class T> void read(T * p, size_t n) {
    if (std::fread(p,sizeof(T),n,stdin)!=n) throw std::runtime_error("Truncated fit input");
}

template<class T> void write(const std::vector<T> & v) {
    if (std::fwrite(v.data(),sizeof(T),v.size(),stdout)!=v.size()) throw std::runtime_error("Fit output failed");
}

void run() {
    if (!llmcpu_use_f32()) throw std::runtime_error("The offline fit requires the desktop AVX2/FMA backend");
    uint32_t header[2];
    read(header,2);
    const bool lattice=header[0]==0x33544653;
    const bool affine=lattice || header[0]==0x32544653;
    if ((!affine && header[0]!=0x31544653) || header[1]<32 || header[1]>8192 || header[1]%group)
        throw std::runtime_error("Invalid fit header");
    const int k=int(header[1]);
    std::vector<float> basis((rank+1)*k), importance(k);
    std::vector<column> cols(k);
    read(basis.data(),basis.size());
    double energy=0;
    for (int i=0; i<k; ++i) {
        auto & c=cols[i];
        c.d=basis[i];
        if (!(c.d>=.25f && c.d<=4.f)) throw std::runtime_error("Invalid diagonal");
        importance[i]=c.d*c.d;
        double vv=0;
        for (int j=0; j<rank; ++j) {
            c.v[j]=basis[(j+1)*k+i];
            vv+=double(c.v[j])*c.v[j];
        }
        energy+=vv;
        c.inv=float(1/(1/lambda+vv));
    }
    if (!(energy<=9)) throw std::runtime_error("Invalid directions");
    for (;;) {
        uint32_t n;
        read(&n,1);
        if (!n) return;
        if (n>4096 || n%8) throw std::runtime_error("Invalid fit batch");
        std::vector<float> w(size_t(n)*k), s(w.size()/group);
        std::vector<int8_t> codes(w.size());
        read(w.data(),w.size());
        const unsigned workers=std::clamp(std::thread::hardware_concurrency(),1u,8u);
        std::vector<std::thread> pool;
        std::array<bool,8> ok{};
        auto work=[&](unsigned id) {
            optimizer fit(k);
            for (unsigned i=n*id/workers; i<n*(id+1)/workers; ++i)
                if (!fit.fit(w.data()+i*k,cols.data(),importance.data(),codes.data()+i*k,s.data()+i*(k/group),affine,lattice)) return;
            ok[id]=true;
        };
        try {
            for (unsigned i=1; i<workers; ++i) pool.emplace_back(work,i);
            work(0);
        } catch (...) {
            for (auto & t : pool) t.join();
            throw;
        }
        for (auto & t : pool) t.join();
        if (std::find(ok.begin(),ok.begin()+workers,false)!=ok.begin()+workers)
            throw std::runtime_error("Invalid fit weights or result");
        write(codes);
        write(s);
        if (std::fflush(stdout)) throw std::runtime_error("Fit flush failed");
    }
}
} // namespace

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    try {
        run();
    } catch (const std::exception & e) {
        std::fprintf(stderr,"fit-screen: %s\n",e.what());
        return 1;
    }
    return 0;
}
