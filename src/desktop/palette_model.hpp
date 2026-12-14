#pragma once
#include "palette.hpp"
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
#include <utility>
#include <vector>

namespace llmcpu {
// The mapped sidecars are private to the owner of these same GGUF
// tensors. No writes to the source mapping, global cache or draft model.
class PaletteBank {
    struct Matrix {
        llama_file file;
        llama_mmap map;
        PaletteData data{};
        std::vector<JointTable> joint;

        Matrix(ggml_tensor * w, const std::string & filename, unsigned layer) :
            file(filename.c_str(), "rb"), map(&file, 0) {
            PaletteHeader h{};
            if (map.size() < palette_start) throw std::runtime_error("Truncated palette");
            std::memcpy(&h, map.addr(), sizeof h);
            const bool five = w->type == GGML_TYPE_Q5_0;
            const bool paired = !std::memcmp(h.tag, five ? "LMCPUJ5" : "LMCPUJ8", 8);
            if ((!paired && std::memcmp(h.tag, five ? "LMCPU5P" : "LMCPUP1", 8)) || h.layer != layer ||
                !h.used || !h.width || h.width > 8192 || h.width%32 ||
                !h.rows || h.rows%4 || h.rows > 1048576 || h.experts < 2 || h.experts > 1024 ||
                w->ne[0] != h.width || w->ne[1] != h.rows || w->ne[2] != h.experts || w->ne[3] != 1)
                throw std::runtime_error("Incompatible expert palette");
            const auto * base = static_cast<const unsigned char *>(map.addr());
            const size_t blocks = size_t(h.width/32)*h.rows*h.experts;
            if (!paired) {
                if (h.used > palette_limit || map.size() != palette_start + blocks*sizeof(PaletteBlock))
                    throw std::runtime_error("Invalid palette size");
                data = {w, w->data, base+sizeof h, base+palette_start};
            } else {
                const size_t start = sizeof h + sizeof(uint32_t)*h.experts;
                const size_t entries = size_t(h.used)+palette_limit;
                const size_t records = blocks*sizeof(JointBlock);
                // Reserve a full local dictionary beyond both arrays so
                // even a damaged 16-bit offset cannot escape the mapping.
                if (h.used > h.experts*palette_limit || map.size() != start+records+entries*36)
                    throw std::runtime_error("Invalid joint palette size");
                const auto * tables = base+start+records;
                const auto * scales = tables+entries*32;
                uint32_t next = h.used;
                joint.resize(h.experts);
                for (uint32_t i=h.experts; i-- > 0;) {
                    uint32_t pos;
                    std::memcpy(&pos,base+sizeof h+4*i,4);
                    if (pos >= next || next-pos > palette_limit || (!i && pos))
                        throw std::runtime_error("Invalid joint expert directory");
                    joint[i] = {tables+32*pos,scales+4*pos};
                    next = pos;
                }
                data = {w, w->data, nullptr, base+start, joint.data()};
            }
            w->extra = &data;
        }
    };
    std::deque<Matrix> matrices;

    void bind(const std::vector<std::pair<std::string, ggml_tensor *>> & tensors, bool five) {
        const char * root = std::getenv(five ? "LLMCPU_PALETTE5_DIR" : "LLMCPU_PALETTE_DIR");
        const char * mask = std::getenv(five ? "LLMCPU_PALETTE5_MASK" : "LLMCPU_PALETTE_MASK");
        if (!root || !mask) return;
        const auto loaded = matrices.size();
        const auto type = five ? GGML_TYPE_Q5_0 : GGML_TYPE_Q8_0;
        uint64_t pending = std::strtoull(mask, nullptr, 16);
        const auto directory = std::filesystem::u8path(root);
        for (unsigned layer=0; pending && layer < 64; ++layer) {
            const auto bit = UINT64_C(1) << layer;
            if (!(pending & bit)) continue;
            const auto name = "blk."+std::to_string(layer)+".ffn_down_exps.weight";
            for (const auto & item : tensors) {
                if (item.first != name) continue;
                auto * w = item.second;
                if (!w || !w->buffer || !w->data || w->extra || w->view_src || w->op != GGML_OP_NONE ||
                    w->type != type || !ggml_is_contiguous(w) ||
                    !ggml_backend_buffer_is_host(w->buffer)) break;
                const auto path = directory/(std::to_string(layer)+".bin");
                matrices.emplace_back(w,path.u8string(),layer);
                pending &= ~bit;
                break;
            }
        }
        if (pending) throw std::runtime_error("Missing or incompatible expert tensors for palette");
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr, "llmcpu mapped %s palettes %zu matrices\n",
                         five ? "Q5_0" : "Q8_0", matrices.size()-loaded);
    }
public:
    void prepare(const std::vector<std::pair<std::string, ggml_tensor *>> & tensors, const char * source) {
        const char * model = std::getenv("LLMCPU_PALETTE_MODEL");
        if (!source || !model || std::getenv("LLMCPU_PACK_CREATE")) return;
        if (!std::filesystem::equivalent(std::filesystem::u8path(model), std::filesystem::u8path(source))) return;
        bind(tensors,false);
        bind(tensors,true);
    }
};
} // namespace llmcpu
