#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace llmcpu {
// A tile owns a complete dot product for each output, so changing the
// work order cannot move round-off between reductions. All interior token
// cuts are multiples of four, matching ggml's group quantizer. Every worker
// reconstructs the same schedule locally after the existing ggml barrier.
struct MatrixPlan {
    struct Rect {
        int row, col, rows, cols;
    };
    int m, n, row_group, row_tile, cols;
    int large, small, big_jobs, jobs;

    MatrixPlan(int rows, int tokens, int group, int row_limit, int token_limit, int workers, int tail)
        : m(rows), n(tokens), row_group(group), row_tile(row_limit) {
        const int panels=(n+token_limit-1)/token_limit;
        // Balance a partial panel, e.g. 257 tokens become 132 + 125.
        cols=((n+panels-1)/panels+3)/4*4;
        // Reserve several short jobs per worker for the end of the queue.
        // In a hybrid CPU pool, the last jobs can land on slower cores.
        const int reserve=std::min(m,group*((tail*workers+panels-1)/panels));
        large=tail ? (m-reserve)/row_tile : (m+row_tile-1)/row_tile;
        small=(std::max(0,m-large*row_tile)+group-1)/group;
        big_jobs=large*panels;
        jobs=big_jobs+small*panels;
    }

    Rect operator[](int job) const {
        const bool big=job < big_jobs;
        const int step=big ? row_tile : row_group;
        const int task=big ? job : job-big_jobs;
        const int per_panel=big ? large : small;
        const int row=(big ? 0 : large*row_tile)+(task%per_panel)*step;
        const int col=(task/per_panel)*cols;
        return {row,col,std::min(step,m-row),std::min(cols,n-col)};
    }
};
// Q8_0 GEMV. Start with the original four-row split. For large
// projections choose a whole number of rounds so the nominally equal
// workers have equal numbers of tickets. Only the last ticket can
// have a four-row remainder when the kernel consumes eight at once.
struct Q8RowPlan {
    struct Strip { int first, rows; };
    int rows, jobs, unit;

    static int parse_grain(const char * text) {
        if (!text) return 128;
        char * end;
        const long value=std::strtol(text,&end,10);
        return !*end && value>=32 && value<=4096 && value%8==0 ? int(value) : 0;
    }

    // Caller supplies at least four rows per worker, in multiples of four.
    Q8RowPlan(int m, int workers, int step, int grain) : rows(m), jobs(workers), unit(4) {
        if (workers<2 || grain<32 || grain>4096 || grain%8 || m<2LL*workers*grain) return;
        const int64_t rounds=1+(m-1)/(int64_t(workers)*grain);
        const int64_t count=rounds*workers;
        // Every worker also fetches one out-of-range ticket at completion.
        if (count>INT32_MAX-workers) return;
        jobs=int(count);
        unit=step;
    }

    Strip operator[](int job) const {
        const int64_t groups=(int64_t(rows)+unit-1)/unit;
        const int first=int(groups*job/jobs)*unit;
        const int end=job+1==jobs ? rows : int(groups*(job+1)/jobs)*unit;
        return {first,end-first};
    }
};

// Consecutive tickets refer to the same token panel until the last
// neuron. Each worker initially owns its thread index. A single fetch_add
// then reserves one or more tickets without changing the reduction order.
struct InputPlan {
    int tokens, unit, groups, jobs;
    InputPlan(int m, int n, int step) : tokens(n), unit(step), groups(m/step),
                                       jobs(groups*((n+31)/32)) {}
    template<class Run>
    void visit(int begin, int span, Run run) const {
        const int end=std::min(begin+span,jobs);
        while (begin<end) {
            const int r=begin%groups, col=begin/groups*32;
            const int part=std::min(end-begin,groups-r);
            run(r*unit,part*unit,col,std::min(tokens,col+32));
            begin+=part;
        }
    }
};

enum class WorkerCore { unknown, performance, efficiency };
enum class PanelLayout { original, diagonal, inputs };
WorkerCore worker_core();

// The input panel for eight tokens fits in 36 KiB at width 2,048.
// On E-cores, amortizing the alternative weight packing takes more
// tokens. Don't split a partial group or apply this to padded rows.
inline PanelLayout panel_layout(WorkerCore core, int mode, int width, int rows, int count, bool contiguous) {
    if (!mode || core==WorkerCore::unknown || width<1024 || width>8192 || width%32 ||
            count<8 || count>64 || rows<8 || rows%8) return PanelLayout::original;
    const bool p=core==WorkerCore::performance;
    const bool inputs=p ? count==8 && width<=2304 : count<=(mode==2 ? 32 : 16);
    if (inputs && contiguous && rows>=16 && count%8==0) return PanelLayout::inputs;
    return p ? PanelLayout::diagonal : PanelLayout::original;
}

struct Schedule {
    int rows, tokens, tail;
};
// Select the strip size without splitting any dot product. For short
// output matrices a broad strip can leave most workers with no job.
// The last four rows then use the ordinary paired kernel.
inline const Schedule * q8_by_shape(int width, int rows, int tokens) {
    static constexpr Schedule narrow{32,32,0};
    static constexpr Schedule short_panel{64,16,1};
    static constexpr Schedule broad{128,64,2};
    if (width >= 4096 && rows <= 512 && tokens >= 32)
        return tokens <= 128 ? &narrow : &short_panel;
    if (width == 512 && tokens >= 32) return &short_panel;
    if (width >= 1024 && width <= 4096 && rows >= 2048 && tokens >= 128) return &broad;
    return nullptr;
}
const Schedule * q4_schedule(int width, int rows, int tokens);
const Schedule * q8_schedule(int width, int rows, int tokens);
} // namespace llmcpu
