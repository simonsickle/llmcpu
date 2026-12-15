"""Compose a CPU-only metadata check from the selected overlay and pinned b13171 sources."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent

def need(ok, cause):
    if not ok:
        raise ValueError(cause)

def digest(data):
    return sha256(data).hexdigest()

def between(text, start, stop, inclusive=False):
    need(text.count(start) == 1, f"Missing or ambiguous start {start!r}")
    first = text.index(start)
    last = text.index(stop, first + len(start))
    return text[first:last+len(stop) if inclusive else last]

def function(source, start, indent=""):
    return between(source, indent + start, "\n" + indent + "}", True)

def compose(candidate, root, upstream):
    hashes = {}

    def read(folder, path, prefix=""):
        data = (folder / path).read_bytes()
        hashes[prefix+path] = digest(data)
        return data.decode().replace("\r\n", "\n")

    def model(path):
        return read(upstream, path, "llama.cpp/")

    hp = model("src/llama-hparams.h")
    cache = model("src/llama-kv-cache.cpp")
    iswa = model("src/llama-kv-cache-iswa.cpp")
    kvh = model("src/llama-kv-cache.h")
    cells = model("src/llama-kv-cells.h")
    cparams = model("src/llama-cparams.h")
    api = model("include/llama.h")
    sched = model("tools/server/server-slot-sched.cpp")
    server = model("tools/server/server-context.cpp")
    batch = model("src/llama-batch.cpp")
    server_common = model("tools/server/server-common.cpp")
    flags = read(candidate, "src/desktop/slots.hpp")
    integration = read(candidate, "src/desktop/prefix_blocks.cmake")
    check = read(candidate, "src/desktop/prefix_oss.inc")
    header = "src/desktop/prefix_blocks.hpp"
    blocks = read(candidate if (candidate/header).exists() else root, header)
    template = read(HERE, "state.cpp.in", "test/") + "\n" + read(HERE, "exercise.inc", "test/")
    # The harness has one plain sequence with no media, cache snapshots or
    # draft. Pin the production branch chosen for this reduced fixture.
    for source, marker in (
        (iswa, "balloc.split_equal(n_ubatch, !unified, 0)"),
        (batch, "if  ((idxs_per_seq[0].size() + 1)*n_seqs > n_ubatch)"),
        (server_common, "const size_t min_idx = get_common_prefix_lower(b.get_prefix_hashes());"),
        (server, "auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);"),
        (server, "slot.stats.n_prompt_cached    = n_past;"),
        (server, "slot.prompt.tokens.keep_first(n_past);"),
        (server, "const llama_pos p0 = slot.prompt.tokens.pos_next();"),
        (server, "bool do_checkpoint = params_base.n_ctx_checkpoints > 0;"),
        (server, "slot.stats.n_gen += 1;"),
        (server, "batch.add(id, sampled, prompt.tokens.pos_next(), true, false)"),
        (server, "prompt.tokens.push_back(tok_track);"),
        (server, "slot.prompt_clear();"),
        (check, "bool prefix_oss_rewind(const llama_context * ctx, int cut, int total)"),
    ):
        need(marker in source, "Expected pinned path " + marker)

    replacements = dict(re.findall(r'replace_once\(SERVER_TEXT "([^"]+)" \[=\[(.*?)\]=\]\)', integration, re.S))
    def patch(anchor):
        matches = [(a, b) for a, b in replacements.items() if a.strip() == anchor]
        need(len(matches) == 1, "Missing or ambiguous replacement " + anchor)
        original, body = matches[0]
        need(server.count(original) == 1, "Invalid b13171 replacement " + anchor)
        return body

    slot_header = patch("struct server_slot {")
    lifecycle = patch("callback_on_reset(*this);")
    cleanup = patch("slot.mem.seq_rm(slot.id, p0, -1);")
    choose = patch("n_past = slot.prompt.tokens.get_common_prefix(input_tokens);")
    clear = function(server, "void prompt_clear() {", "    ")
    clear = clear.replace("    void prompt_clear() {", patch("void prompt_clear() {"), 1)
    retry = patch("if (n_batch == 1 && ret == 1) {")
    retry = retry[:retry.rindex("if (n_batch == 1")]
    defs = []
    for source, pattern in (
        (api, r"^#define LLAMA_TOKEN_NULL -1$"),
        (cparams, r"^#define LLAMA_MAX_SEQ 256$"),
        (api, r"^    typedef int32_t llama_pos;$"),
        (api, r"^    typedef int32_t llama_token;$"),
        (api, r"^    typedef int32_t llama_seq_id;$"),
    ):
        found = re.findall(pattern, source, re.M)
        need(len(found) == 1, "Unexpected llama type " + pattern)
        defs += found
    methods = (
        "void llama_kv_cache::clear(",
        "bool llama_kv_cache::seq_rm(",
        "llama_pos llama_kv_cache::seq_pos_min(",
        "llama_pos llama_kv_cache::seq_pos_max(",
        "llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(",
        "llama_kv_cache::slot_info llama_kv_cache::find_slot(",
        "void llama_kv_cache::apply_ubatch(",
        "uint32_t llama_kv_cache::get_n_kv(",
        "uint32_t llama_kv_cache::get_n_kv_slices(",
        "static std::vector<llama_kv_rows_slice> get_kv_rows_slices(",
        "uint32_t llama_kv_cache::get_n_kv_rows(",
    )
    sections = {
        "DEFINITIONS": "\n".join(defs),
        "CELLS": cells[cells.index("#include <algorithm>"):],
        "SWA": between(hp, "enum llama_swa_type {", "\n};", True),
        "MASK": function(hp, "static bool is_masked_swa(", "    "),
        "SLOT": between(kvh, "    struct slot_info {", "    using slot_info_vec_t = std::vector<slot_info>;", True),
        "CACHE": "\n".join(function(cache, m) for m in methods),
        "ISWA": "\n".join(function(iswa, typ+" llama_kv_cache_iswa::"+m+"(")
                            for typ, m in (("void","clear"),("bool","seq_rm"),("llama_pos","seq_pos_min"))),
        "REUSE": function(sched, "server_prompt_reuse server_prompt::get_reuse("),
        "RULE": blocks.replace("#pragma once", "", 1),
        "OPTIONS": function(flags, "inline bool option(") + "\n" + function(flags, "inline bool worker_layout("),
        "CANDIDATE": check.replace('#include "llama-kv-cache-iswa.h"', "", 1),
        "SLOT_HEADER": slot_header,
        "LIFECYCLE": lifecycle,
        "PROMPT_CLEAR": clear,
        "CLEANUP": cleanup,
        "CHOOSE": choose,
        "RETRY": retry,
    }
    for key, value in sections.items():
        tag = "@@" + key + "@@"
        need(template.count(tag) == 1, "Template mismatch " + key)
        template = template.replace(tag, value)
    need("@@" not in template, "Missing template replacement")
    return template.encode(), {
        "inputs": hashes,
        "sections": {k: digest(v.encode()) for k, v in sections.items()},
        "cpp_sha256": digest(template.encode()),
    }

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--upstream", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    cpp, manifest = compose(args.candidate, args.root, args.upstream or args.root/".deps/llama.cpp")
    if args.reference:
        reference = json.loads(args.reference.read_bytes())
        need(reference["sections"] == manifest["sections"], "Changed C++ fragments")
        need(reference["cpp_sha256"] == manifest["cpp_sha256"], "Changed generated source")
        original = {p: h for p, h in reference["inputs"].items() if p.startswith("llama.cpp/")}
        need(original == {p: h for p, h in manifest["inputs"].items() if p.startswith("llama.cpp/")},
             "Changed upstream source")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"state.cpp").write_bytes(cpp)
    (args.out/"source.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("generated", manifest["cpp_sha256"], len(manifest["sections"]), "source fragments")

if __name__ == "__main__":
    main()
