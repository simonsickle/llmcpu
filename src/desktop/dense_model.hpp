#pragma once
#include "dense_layout.hpp"
#include "ggml.h"
#include "ggml-backend.h"
#include "llama-mmap.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llmcpu {
// One read-only mapping per type. Matrix records are attached to the
// exact tensors that own the original weights, and only for plain CPU
// buffers. Their lifetime follows the model, including load failures.
class DenseBank {
    struct Mapping {
        llama_file file;
        llama_mmap map;
        std::deque<DenseData> records;
        explicit Mapping(const char * path) : file(path, "rb"), map(&file, 0) {}

        void bind(const std::unordered_map<std::string,ggml_tensor *> & tensors, ggml_type type, bool diagonal=false) {
            auto base = static_cast<const uint8_t *>(map.addr());
            size_t offset = 0;
            auto consume = [&](size_t n) {
                if (n > map.size()-offset) throw std::runtime_error("Truncated dense layout");
                const auto * p = base+offset;
                offset += n;
                return p;
            };
            DenseHeader h{};
            std::memcpy(&h,consume(sizeof h),sizeof h);
            const bool bf = type == GGML_TYPE_BF16;
            if (std::memcmp(h.tag,diagonal ? "LMCPUDP" : "LMCPUD1",8) || h.type != uint32_t(type) || !h.count || h.count > 1024 ||
                    h.tables > dense_tables || (h.tables > 0) != bf)
                throw std::runtime_error("Invalid dense layout header");
            const auto * tables = bf ? consume(32*(dense_tables+1)) : nullptr;
            for (uint32_t i=0;i<h.count;++i) {
                DenseMatrixHeader v{};
                std::memcpy(&v,consume(sizeof v),sizeof v);
                if (!v.name[0] || v.name[sizeof v.name-1] || !v.width || v.width > 8192 || v.width%64 ||
                        !v.rows || v.rows > 1048576 || v.rows%(bf ? 4 : 8) ||
                        v.bytes != uint64_t(v.width/64)*v.rows*(bf ? 98 : 68))
                    throw std::runtime_error("Invalid dense layout matrix");
                const auto it = tensors.find(v.name);
                if (it == tensors.end()) throw std::runtime_error("Missing dense tensor");
                auto * w = it->second;
                if (!w || !w->buffer || !w->data || w->extra || w->view_src || w->op != GGML_OP_NONE ||
                        w->type != type || w->ne[0] != v.width || w->ne[1] != v.rows ||
                        !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
                        !ggml_backend_buffer_is_host(w->buffer))
                    throw std::runtime_error("Incompatible dense tensor");
                const auto * data = consume(size_t(v.bytes));
                // The BF16 kernel reads variable-alignment records with
                // vmovdqu. The Q8_0 stripes use aligned ymm loads.
                if (!bf && reinterpret_cast<uintptr_t>(data)%32)
                    throw std::runtime_error("Unaligned dense tensor");
                records.push_back({w,w->data,data,tables,diagonal});
                w->extra = &records.back();
            }
            if (offset != map.size()) throw std::runtime_error("Excess dense layout bytes");
            if (std::getenv("LLMCPU_TRACE"))
                std::fprintf(stderr,"llmcpu mapped dense %s %u matrices, %zu bytes\n",
                             bf ? "BF16" : diagonal ? "Q8D" : "Q8_0", h.count, offset);
        }
    };
    std::deque<Mapping> owners;
public:
    void prepare(const std::vector<std::pair<std::string,ggml_tensor *>> & weights,const char * source) {
        auto name = std::getenv("LLMCPU_DENSE_MODEL");
        if (!name || !source || std::getenv("LLMCPU_PACK_CREATE")) return;
        if (!std::filesystem::equivalent(std::filesystem::u8path(name),std::filesystem::u8path(source))) return;
        const std::unordered_map<std::string,ggml_tensor *> tensors(weights.begin(),weights.end());
        if (const auto * p = std::getenv("LLMCPU_DENSE_BF16"))
            owners.emplace_back(p).bind(tensors,GGML_TYPE_BF16);
        if (const auto * p = std::getenv("LLMCPU_DENSE_Q8D"))
            owners.emplace_back(p).bind(tensors,GGML_TYPE_Q8_0,true);
        else if (const auto * p = std::getenv("LLMCPU_DENSE_Q8"))
            owners.emplace_back(p).bind(tensors,GGML_TYPE_Q8_0);
    }
};
} // namespace llmcpu
