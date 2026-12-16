"""Emit the Linux all-visible score experiment against a joint prompt source export."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path("src/desktop")


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError("Unexpected generated-source marker "+old)
    return text.replace(old,new)


def cmake(text):
    text = once(text,"    const bool use_fa512_mask = use_fa512 && fa512::masking();",
"""    const bool use_fa512_mask = use_fa512 && fa512::masking();
    const bool use_fa512_scores = use_fa512_mask && fa512::scores_enabled();""")
    text = once(text,"[=[ggml_vec_scale_f32(processed_rows * KV_TILE_SZ, KQ, scale);]=])",
                     "[=[if (!scores_ready) ggml_vec_scale_f32(processed_rows * KV_TILE_SZ, KQ, scale);]=])")
    text = once(text,"[=[            if (kind == fa512::mask_kind::visible) {",
                     "[=[            if (!scores_ready && kind == fa512::mask_kind::visible) {")
    text = once(text,"""            } else if (mask) {
                ggml_vec_add_f32(tile_rows * KV_TILE_SZ, KQ, KQ, mask32);]=])""",
"""            } else if (!scores_ready && mask) {
                ggml_vec_add_f32(tile_rows * KV_TILE_SZ, KQ, KQ, mask32);]=])""")
    return once(text,"""replace_once(OPS_TEXT [=[            simd_gemm(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);]=]
[=[            if (use_fa512) {
                fa512::gemm<128,64>(KQ, (const float *)Q_q, K_f32, tile_rows);
            } else {
                simd_gemm(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);
            }]=])""",
"""# Only direct, unpadded, fully visible score tiles can finish in registers.
# Rejected scores return to the zero fill, GEMM, scale and mask addition.
replace_once(OPS_TEXT [=[            memset(KQ, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));
            simd_gemm(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);]=]
[=[            const bool scores_ready = use_fa512_scores && kind == fa512::mask_kind::visible &&
                fa512::scores(KQ, (const float *)Q_q, K_f32, tile_rows, scale);
            if (!scores_ready) {
                memset(KQ, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));
                if (use_fa512) {
                    fa512::gemm<128,64>(KQ, (const float *)Q_q, K_f32, tile_rows);
                } else {
                    simd_gemm(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);
                }
            }]=])""")


def header(text):
    stub = """bool scores_enabled() { return false; }
bool scores(float *, const float *, const float *, int, float) { return false; }
"""
    for marker in ("#if defined(LLMCPU_FA512_EXTERNAL)\n", "bool masking() { return false; }\n"):
        text = once(text, marker, marker+stub)
    return once(text,'#include "fa512_softmax.inc"', '#include "fa512_scores.inc"\n#include "fa512_softmax.inc"')


def generate(source):
    changes = []
    for name,edit in (("CMakeLists.txt",cmake),("fa512.inc",header),("fa512_scores.inc",None)):
        key = ROOT/name
        path = source/key
        if edit is None:
            if path.exists() or path.is_symlink():
                raise ValueError("Expected original source without "+name)
            before,after = "",(HERE/name).read_text()
        else:
            before = path.read_text()
            after = edit(before)
        if not after.endswith("\n"):
            raise ValueError("Missing newline "+name)
        changes.append(f"diff --git a/{key} b/{key}\n")
        if edit is None:
            changes.append("new file mode 100644\n")
        changes.extend(unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),
                                    "/dev/null" if edit is None else "a/"+str(key),"b/"+str(key)))
    return "".join(changes).encode()


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("patch",type=Path)
    args = parser.parse_args()
    data = generate(args.source)
    with args.patch.open("xb") as f:
        f.write(data)
