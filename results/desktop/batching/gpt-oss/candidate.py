"""Reconstruct the four measured edits against their pinned preimages."""
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path

from inputs import HERE, META, require


def changes(root: Path):
    pending = {}

    def edit(name, *steps):
        file = "src/desktop/" + name
        before = (root / file).read_bytes()
        info = META["native_sha256"][file]
        require(sha256(before).hexdigest() == info["before"], "Wrong base file " + file)
        old = new = before.decode("utf-8")
        for search, replacement in steps:
            require(new.count(search) == 1, "Missing edit site in " + file)
            new = new.replace(search, replacement)
        raw = new.encode("utf-8")
        require(sha256(raw).hexdigest() == info["after"], "Wrong result " + file)
        pending[file] = raw
        return "".join(unified_diff(old.splitlines(True), new.splitlines(True), "a/"+file, "b/"+file))

    def insert(src, text):
        return src, text+src

    runtime=edit("slot_context.inc",
        insert('namespace llmcpu_slots {', '#include "llama-kv-cache-iswa.h"\n#include "ggml-backend.h"\n'),
        insert('policy supported(const llama_context * ctx) {', (HERE/"gate.inc").read_text()+"\n"),
        insert('    const bool qwen=m.arch==',r'''    if (std::getenv("LLMCPU_SLOT_OSS")) {
        // The same 32-row FP32 router limit as Granite, including the
        // equal-worker constraint for one-row and grouped reductions.
        if (!worker_layout(p.n_threads,p.n_threads_batch,true,std::getenv("LLMCPU_NO_F32")!=nullptr) ||
            !mapped_gpt_oss(ctx)) return native;
        if (option("LLMCPU_TRACE","1")) {
            static const bool traced=std::fprintf(stderr,
                "llmcpu gpt-oss mapped slots %u workers %d policy %d F16 256 SWA 128\n",
                unsigned(p.n_seq_max),int(p.n_threads),int(requested))>0;
            (void)traced;
        }
        return requested;
    }
'''))
    graph=edit("attention.inc",
        insert('// Decode and prefill sum the same masked KV pairs in different orders.',r'''// Score-only evidence. The original CPU operator still computes all values.
if (ith==0 && neq3>=2 && llmcpu_stable(neq3,1) && std::getenv("LLMCPU_SLOT_OSS_PROBE")) {
    const auto * mask=dst->src[3];
    const auto * sinks=dst->src[4];
    float cap=0;
    std::memcpy(&cap,static_cast<const char *>(static_cast<const void *>(dst->op_params))+8,sizeof cap);
    const bool ok=neq1==1 && neq2==64 && DK==64 && DV==64 && nek2==8 && nev2==8 &&
        nek1==256 && nev1==256 && nek3==neq3 && nev3==neq3 && !use_ref && !use_split_kv_path &&
        q->type==GGML_TYPE_F32 && k->type==GGML_TYPE_F16 && v->type==GGML_TYPE_F16 &&
        mask && mask->type==GGML_TYPE_F16 && mask->ne[0]==256 && mask->ne[3]==neq3 &&
        sinks && sinks->type==GGML_TYPE_F32 && sinks->ne[0]==64 &&
        !kv_rows && !dst->src[6] && !dst->src[7] && cap==0;
    std::fprintf(stderr,"llmcpu oss probe attn %d %d %d %d\n",int(neq3),int(nek1),nth,int(ok));
}

'''))
    graph+=edit("matrix.cpp",
        insert('            const int64_t first = m*params->ith/params->nth;\n            const int64_t end = m*(params->ith+1)/params->nth;\n            for (int64_t j = 0; j < n;)',r'''            if (params->ith==0 && std::getenv("LLMCPU_SLOT_OSS_PROBE"))
                std::fprintf(stderr,"llmcpu oss probe gate %d %d %d %d\n",int(n),int(m),int(k),params->nth);
'''),
        insert('    const bool q8_one = n==1 && type==GGML_TYPE_Q8_0',r'''    if (params->ith==0 && type==GGML_TYPE_Q8_0 && !packed && llmcpu_stable(n,1) &&
            std::getenv("LLMCPU_SLOT_OSS_PROBE"))
        std::fprintf(stderr,"llmcpu oss probe q8 %d %d %d %d\n",int(n),int(m),int(k*block),params->nth);
'''))
    graph+=edit("raw_tasks.inc",
        insert('#ifdef __linux__',r'''if (!ith && type==GGML_TYPE_MXFP4 && n_as==32 && ne00==2880 && ne01==2880 &&
        !params->use_ref && llmcpu_stable(ne12,1) && getenv("LLMCPU_SLOT_OSS_PROBE")) {
    int active=0, total=0;
    for (int e=0; e<n_as; ++e) {
        active+=matrix_row_counts[e]>0;
        total+=(int)matrix_row_counts[e];
    }
    fprintf(stderr,"llmcpu oss probe mx %d %d %d %d\n",(int)ne12,(int)ne11,active,total);
}
'''))


    patch = (runtime + graph).encode("utf-8")
    require(sha256(patch).hexdigest() == META["candidate_patch_sha256"], "Candidate patch differs")
    require(pending.keys() == META["native_sha256"].keys(), "Incomplete edits")
    return pending, patch
